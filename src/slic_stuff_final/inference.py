"""Predykcje zapisanych modeli i maski wynikowe w rozdzielczości oryginału."""

import numpy as np
from catboost import CatBoostClassifier, Pool
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from . import auto_context as ac, postprocessing as pp, training as tr
from .cache import load_json
from .config import model_plan
from .data import read_image, read_segments, sample_path
from .graph import build_graph, predict


def _test_ensemble(cache, samples, config, stage):
    """Uśrednia prawdopodobieństwa w tej samej kolejności klas i regionów co na val."""
    classes = config['data']['classes']
    specs = [s for s in model_plan(config) if s['stage'] == stage]
    names = [s['name'] for s in specs]
    paths = [cache.read(stage, f'models/{stage}/{name}.cbm') for name in names]
    model_time = max(path.stat().st_mtime_ns for path in paths)
    if stage == 'catboost_1':
        reader = tr.base_features
        source_stage, folder = 'features', 'features/base'
        sources = {'folds': [s['held_fold'] for s in specs]}
    else:
        reader = ac.model_features
        source_stage, folder = 'auto_context', ac.TABLES
        sources = {'models': names}

    pending = []
    for sample in samples:
        table = cache.read(source_stage, sample_path(folder, 'test', sample, '.joblib'))
        latest = max(model_time, table.stat().st_mtime_ns)
        path = sample_path(f'probabilities/{stage}', 'test', sample)
        if not tr.current(cache, path, latest, stage):
            pending.append(sample)
    if not pending:
        return 0

    models = [CatBoostClassifier().load_model(str(path)) for path in paths]
    for sample in tqdm(pending, desc=f'{stage} · test', unit='zdj.'):
        features = reader(cache, 'test', sample)
        if any(model.feature_names_ != features.columns.tolist() for model in models):
            raise ValueError(f"Niezgodne cechy {stage} dla {sample['image_key']}.")
        pool = Pool(features)
        total = np.zeros((len(features), len(classes)), dtype=np.float64)
        for model in models:
            total += tr.predict_probabilities(model, pool, len(classes))
        mean = (total / len(models)).astype(np.float32)
        tr.save_image_probabilities(cache, stage, 'test', sample, mean, classes, **sources)
    return len(pending)


def prepare_test(root, cache, samples, folds, config, n_jobs=1):
    """Wyznacza oba etapy na teście bez dostępu do etykiet i wag przykładów."""
    ranges = load_json(cache.read('auto_context', f'{ac.TABLES}/window_ranges.json'))
    first = _test_ensemble(cache, samples, config, 'catboost_1')
    context = ac.prepare_context(root, cache, 'test', samples, folds, ranges, config, n_jobs=n_jobs)
    second = _test_ensemble(cache, samples, config, 'catboost_2')
    return {'CatBoost 1': first, 'Auto-context': context, 'CatBoost 2': second}


def _predict_image(root, cache, split, sample, classes, correction, fold):
    raw = tr.read_probabilities(cache, split, sample, classes=classes, stage='catboost_2')
    image = read_image(root, sample)
    segments = read_segments(cache, split, sample)
    labels = predict(build_graph(image, segments, raw), correction).astype(np.uint8)
    return sample, fold, labels, labels[segments]


def prepare_masks(root, cache, split, samples, config, n_jobs=1):
    """Na val odtwarza korektę z odłożonych foldów. Na train i test stosuje korektę z całego val."""
    classes = config['data']['classes']
    fold_ids = np.zeros(len(samples), dtype=int)
    if split == 'val':
        with np.load(cache.read(pp.STAGE, pp.RESULTS)) as saved:
            if saved['image_keys'].tolist() != [s['image_key'] for s in samples]:
                raise ValueError('Kolejność zdjęć walidacyjnych różni się od sekcji 8.')
            fold_ids = saved['fold_id']
        if len(fold_ids) != len(samples) or np.any(fold_ids < 1):
            raise ValueError('Brak przypisania zdjęcia walidacyjnego do foldu korekty.')

    corrections = {}
    jobs = []
    for sample, fold in zip(samples, fold_ids):
        if fold not in corrections:
            folder = f'postprocessing/folds/fold_{fold:02d}' if fold else 'postprocessing'
            correction = pp.load_correction(cache, classes, folder)
            modified = max(cache.read(pp.STAGE, f'{folder}/{name}.json').stat().st_mtime_ns
                           for name in ('graph', 'class_multipliers'))
            corrections[fold] = correction, modified
        correction, modified = corrections[fold]
        source = cache.read('catboost_2', sample_path('probabilities/catboost_2', split, sample))
        latest = max(modified, source.stat().st_mtime_ns)
        if not tr.current(cache, sample_path('predictions', split, sample), latest, 'predictions'):
            jobs.append(delayed(_predict_image)(root, cache, split, sample, classes, correction, fold))

    if not jobs:
        return 0
    results = Parallel(n_jobs=n_jobs, prefer='threads', return_as='generator_unordered')(jobs)
    for sample, fold, labels, mask in tqdm(results, total=len(jobs), desc=f'Maski · {split}', unit='zdj.'):
        with cache.output('predictions', sample_path('predictions', split, sample)) as path:
            np.savez_compressed(path, image_key=sample['image_key'], class_names=classes,
                                correction_fold=fold, labels=labels, mask=mask)
    return len(jobs)
