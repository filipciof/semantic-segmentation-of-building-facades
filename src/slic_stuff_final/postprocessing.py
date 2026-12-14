"""Strojenie grafu i mnożników po uśrednieniu predykcji drugiego etapu."""

import numpy as np
import optuna
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from tqdm.auto import tqdm

from .cache import load_json, save_json
from .config import model_plan
from .data import read_counts, read_image, read_segments, sample_path
from .evaluation import class_iou, pixel_confusion
from .graph import build_graph, smooth
from .training import current, read_probabilities


STAGE = 'postprocessing'
RESULTS = 'results/confusion_matrices/postprocessing_val.npz'


def _validation_image(root, cache, sample, classes):
    p = read_probabilities(cache, 'val', sample, classes=classes, stage='catboost_2')
    image = read_image(root, sample)
    segments = read_segments(cache, 'val', sample)
    counts = read_counts(cache, 'val', sample)
    if counts.shape != p.shape:
        raise ValueError(f"Niezgodne regiony lub klasy dla {sample['image_key']}.")
    return build_graph(image, segments, p), counts


def _class_weights(cache, config):
    """Wagi z całego train służą wyłącznie do wyboru punktu startowego Optuny."""
    weights = []
    for spec in model_plan(config):
        if spec['stage'] == 'catboost_2':
            path = f"results/training_history/catboost_2/{spec['name']}.json"
            weights.append(load_json(cache.read('catboost_2', path))['class_weights'])
    if not np.allclose(weights, weights[0]):
        raise ValueError('Modele drugiego etapu mają różne wagi klas.')
    return np.asarray(weights[0])


def _scorer(counts):
    """Przyspiesza próby Optuny, zliczając tylko niezerowe pary region–klasa GT."""
    n = counts.shape[1]
    regions, truth = np.nonzero(counts)
    pixels = counts[regions, truth]
    start = n * truth

    def miou(labels):
        pairs = start + labels[regions]
        cm = np.bincount(pairs, weights=pixels, minlength=n * n).reshape(n, n)
        return float(np.nanmean(class_iou(cm)))

    return miou


def _search(objective, starts, trials, seed, title):
    level = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))
        for params in starts:
            study.enqueue_trial(params, skip_if_exists=True)
        with tqdm(total=trials, desc=title, unit='prób', leave=False) as bar:
            study.optimize(objective, n_trials=trials, callbacks=[lambda study, trial: bar.update()])
        return study.best_params
    finally:
        optuna.logging.set_verbosity(level)


def _tune_graph(graphs, score, settings, title):
    def objective(trial):
        params = dict(
            alpha=trial.suggest_float('alpha', *settings['alpha']),
            color_sigma=trial.suggest_float('color_sigma', *settings['color_sigma'], log=True),
            edge_sigma=trial.suggest_float('edge_sigma', *settings['edge_sigma'], log=True),
            passes=trial.suggest_int('passes', *settings['passes']),
            adaptive=True,
        )
        labels = [smooth(data, **params).argmax(axis=1) for data in graphs]
        return score(np.concatenate(labels))

    first = {k: settings['default'][k] for k in ('alpha', 'color_sigma', 'edge_sigma', 'passes')}
    starts = [first, {**first, 'alpha': 0.}]
    best = _search(objective, starts, settings['graph_trials'], settings['seed'], f'{title} · graf')
    return dict(**best, adaptive=True)


def _tune_factors(graphs, graph, score, settings, classes, weights, title):
    """Wygładzanie wykonujemy tylko raz, bo podczas tego etapu graf jest już ustalony."""
    scores = np.vstack([smooth(data, **graph) for data in graphs])
    anchor = settings['anchor']
    low, high = settings['limits']

    def evaluate(factors):
        return score((scores * factors).argmax(axis=1))

    def objective(trial):
        factors = [1. if c == anchor else trial.suggest_float(c, low, high, log=True) for c in classes]
        return evaluate(factors)

    relative = weights / weights[classes.index(anchor)]
    simple = max((relative ** (-power) for power in settings['powers']), key=evaluate)
    starts = []
    for values in (np.ones(len(classes)), simple):
        if np.all((low <= values) & (values <= high)):
            starts.append({c: float(v) for c, v in zip(classes, values) if c != anchor})
    best = _search(objective, starts, settings['factor_trials'], settings['seed'], f'{title} · mnożniki')
    return {c: best.get(c, 1.) for c in classes}


def load_correction(cache, classes, folder=STAGE):
    """Odtwarza mnożniki w kolejności klas modelu. Domyślnie czyta ustawienia z całego val."""
    graph = load_json(cache.read(STAGE, f'{folder}/graph.json'))
    factors = load_json(cache.read(STAGE, f'{folder}/class_multipliers.json'))
    return {'graph': graph, 'factors': [factors[c] for c in classes]}


def _ready(cache, folder, source_time):
    graph = f'{folder}/graph.json'
    if not current(cache, graph, source_time, STAGE):
        return False
    return current(cache, f'{folder}/class_multipliers.json', (cache.folder / graph).stat().st_mtime_ns, STAGE)


def _fit(cache, subset, settings, classes, weights, folder, title, source_time):
    if not _ready(cache, folder, source_time):
        graphs, counts = zip(*subset)
        score = _scorer(np.vstack(counts))
        graph_path = f'{folder}/graph.json'
        if not current(cache, graph_path, source_time, STAGE):
            graph = _tune_graph(graphs, score, settings, title)
            with cache.output(STAGE, graph_path) as tmp:
                save_json(tmp, graph)
        graph = load_json(cache.read(STAGE, graph_path))
        factors = _tune_factors(graphs, graph, score, settings, classes, weights, title)
        with cache.output(STAGE, f'{folder}/class_multipliers.json') as tmp:
            save_json(tmp, factors)
    return load_correction(cache, classes, folder)


def _evaluate(data, counts, default, correction):
    """Każdy wariant oceniamy na dokładnie tych samych pikselach."""
    adaptive = smooth(data, **correction['graph'])
    scores = {
        'raw': data['raw'],
        'standard': smooth(data, **default),
        'adaptive': adaptive,
        'corrected': adaptive * correction['factors'],
    }
    return {key: pixel_confusion(p.argmax(axis=1) + 1, counts) for key, p in scores.items()}


def tune_postprocessing(root, cache, splits, config, n_jobs=1):
    """Ocenia korektę na odłożonych zdjęciach, potem dopasowuje wersję do użycia na nowych."""
    samples = splits['val']
    classes = config['data']['classes']
    settings = config['postprocessing']
    n_folds = settings['folds']
    folders = [f'{STAGE}/folds/fold_{i:02d}' for i in range(1, n_folds + 1)]
    latest = max(cache.read('catboost_2', sample_path('probabilities/catboost_2', 'val', s)).stat().st_mtime_ns
                 for s in samples)
    if (current(cache, RESULTS, latest, STAGE)
            and all(_ready(cache, folder, latest) for folder in folders + [STAGE])):
        with np.load(cache.read(STAGE, RESULTS)) as saved:
            return dict(saved), load_correction(cache, classes)

    weights = _class_weights(cache, config)
    jobs = (delayed(_validation_image)(root, cache, sample, classes) for sample in samples)
    results = Parallel(n_jobs=n_jobs, prefer='threads', return_as='generator')(jobs)
    images = list(tqdm(results, total=len(samples), desc='Grafy · val', unit='zdj.'))
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=settings['seed'])
    fold_id = np.zeros(len(samples), dtype=int)
    evaluated = [None] * len(samples)

    for number, (fit, held) in enumerate(kfold.split(samples), 1):
        title = f'Fold {number}/{n_folds}'
        correction = _fit(cache, [images[i] for i in fit], settings, classes, weights,
                          folders[number - 1], title, latest)
        fold_id[held] = number
        for i in held:
            evaluated[i] = _evaluate(*images[i], settings['default'], correction)
        print(f'{title} · strojenie na {len(fit)} zdjęciach · ocena na {len(held)}')

    matrices = {key: np.stack([row[key] for row in evaluated]) for key in evaluated[0]}
    matrices.update(fold_id=fold_id, image_keys=np.array([s['image_key'] for s in samples]),
                    class_names=np.array(classes))
    with cache.output(STAGE, RESULTS) as tmp:
        np.savez_compressed(tmp, **matrices)

    print(f'Końcowe ustawienia · strojenie na {len(samples)} zdjęciach walidacyjnych')
    final = _fit(cache, images, settings, classes, weights, STAGE, 'Całe val', latest)
    return matrices, final
