"""Adaptacyjny graf i mnożniki klas z wariantu D w notebooku 21."""

import numpy as np
import optuna
from tqdm.auto import tqdm

from . import feature_cache as fc, graph_tuning as gt
from .auto_context import pixel_confusion
from .evaluation import class_iou
from .oof import digest


def miou(cm):
    return 100 * np.nanmean(class_iou(cm))


def region_counts(image):
    """Liczby pikseli poszczególnych klas GT w superpikselach."""
    counts = np.zeros_like(image['raw'], dtype=np.int64)
    counts[image['regions'], image['truth']] = image['pixels']
    return counts


def predict(image, config):
    """Klasy 1–8 po grafie i mnożnikach. GT nie uczestniczy w decyzji."""
    scores = gt.smooth(image, **config['graph'])
    return (scores * config['factors']).argmax(axis=1) + 1


def evaluate(images, indices, config):
    """Jedna macierz pomyłek dla każdego zdjęcia w podanej kolejności."""
    return np.stack([pixel_confusion(predict(images[i], config), region_counts(images[i]))
                     for i in indices])


def read_config(folder, fit):
    """Wczytuje parę graf i mnożniki dopasowaną do konkretnego podzbioru."""
    path = folder / digest(fit.tolist())
    graph = fc.load_json(path / 'adaptive.json')
    factors = fc.load_json(path / f'factors_{digest(graph)}.json')
    return dict(graph=graph, factors=factors)


def _search(objective, starts, trials, seed, title):
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))
    for params in starts:
        study.enqueue_trial(params, skip_if_exists=True)
    with tqdm(total=trials, desc=title, unit='prób', leave=False) as bar:
        study.optimize(objective, n_trials=trials, callbacks=[lambda study, trial: bar.update()])
    return study.best_params


def _tune_graph(images, settings, title):
    """Najpierw optymalizujemy sam graf, tak jak w B z 21."""
    def objective(trial):
        params = dict(
            alpha=trial.suggest_float('alpha', *settings['alpha']),
            color_sigma=trial.suggest_float('color_sigma', *settings['color_sigma'], log=True),
            edge_sigma=trial.suggest_float('edge_sigma', *settings['edge_sigma'], log=True),
            passes=trial.suggest_int('passes', *settings['passes']),
            adaptive=True,
        )
        return miou(sum(gt.confusion(image, params) for image in images))

    default = settings['default']
    starts = [{k: default[k] for k in ('alpha', 'color_sigma', 'edge_sigma', 'passes')}]
    starts.append({**starts[0], 'alpha': 0.})
    best = _search(objective, starts, settings['graph_trials'], settings['seed'], title)
    return dict(**best, adaptive=True)


def _tune_factors(images, graph, settings, classes, weights, title):
    """Graf pozostaje stały w czasie wyboru siedmiu mnożników."""
    scores = np.vstack([gt.smooth(image, **graph) for image in images])
    counts = np.asfortranarray(np.vstack([region_counts(image) for image in images]), dtype=np.float64)
    anchor = settings['anchor']
    low, high = settings['limits']

    def score(factors):
        labels = (scores * factors).argmax(axis=1) + 1
        return miou(pixel_confusion(labels, counts))

    def objective(trial):
        return score([1. if name == anchor else trial.suggest_float(name, low, high, log=True)
                      for name in classes])

    relative = weights / weights[classes.index(anchor)]
    simple = max((relative ** (-power) for power in settings['powers']), key=score)
    starts = []
    for factors in (np.ones(len(classes)), simple):
        if np.all((low <= factors) & (factors <= high)):
            starts.append({name: float(w) for name, w in zip(classes, factors) if name != anchor})
    best = _search(objective, starts, settings['factor_trials'], settings['seed'], title)
    return [best.get(name, 1.) for name in classes]


def fit_decision(images, fit, settings, classes, weights, folder, title):
    """Przekazuje do Optuny tylko zdjęcia z fit. Wznawia pracę po każdym etapie."""
    path = folder / digest(fit.tolist())
    subset = [images[i] for i in fit]
    graph_path = path / 'adaptive.json'
    if not graph_path.is_file():
        graph = _tune_graph(subset, settings, f'{title} · graf')
        fc.save_json(graph_path, graph)
    graph = fc.load_json(graph_path)
    factors_path = path / f'factors_{digest(graph)}.json'
    if not factors_path.is_file():
        factors = _tune_factors(subset, graph, settings, classes, weights, f'{title} · mnożniki')
        fc.save_json(factors_path, factors)
    return read_config(folder, fit)
