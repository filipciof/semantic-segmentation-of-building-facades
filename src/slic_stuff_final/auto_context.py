"""Auto-context do drugiego CatBoosta, po jednej tabeli na zdjęcie."""

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from .cache import load_json, save_json
from .data import read_features, read_image, read_mask, read_segments, sample_path
from .spatial_context import local_probabilities, neighbor_probabilities, region_geometry, structure_features
from .training import PROBS, read_probabilities
from .window_layout import row_features, window_ratios


STAGE = 'auto_context'
TABLES = 'features/auto_context'
COLUMNS = 'features/auto_context_columns.json'


def window_ranges(root, cache, train, folds, config):
    """Wyznacza percentyle 2 i 98 proporcji okien osobno dla każdego zbioru uczącego."""
    if folds['image_key'].tolist() != [s['image_key'] for s in train]:
        raise ValueError('Kolejność zdjęć w tabeli foldów różni się od train.')
    path = f'{TABLES}/window_ranges.json'
    if cache.ready(STAGE, path):
        return load_json(cache.read(STAGE, path))

    window_id = config['data']['classes'].index('window') + 1
    n_segments = config['slic']['n_segments']
    ratios = []
    for sample in tqdm(train, desc='Proporcje okien · train', unit='zdj.'):
        mask = read_mask(root, sample)
        ratios.append(window_ratios(mask, window_id, n_segments))

    def limits(indices):
        values = np.concatenate([ratios[i] for i in indices])
        if not len(values):
            raise ValueError('Brak całych okien w części uczącej foldu.')
        return np.quantile(values, [.02, .98]).tolist()

    ranges = {'all_train': limits(range(len(train)))}
    for fold in range(1, config['catboost_1']['folds'] + 1):
        fit = np.flatnonzero(folds['fold'].to_numpy() != fold)
        ranges[f'fold_{fold:02d}'] = limits(fit)
    with cache.output(STAGE, path) as tmp:
        save_json(tmp, ranges)
    return ranges


def extract_context(image, segments, probabilities, aspect_range, config):
    """Tworzy cechy jednego zdjęcia z RGB, mapy SLIC i wyników pierwszego modelu."""
    classes = config['data']['classes']
    settings = config['auto_context']
    if image.shape[:2] != segments.shape or probabilities.shape != (len(probabilities), len(classes)):
        raise ValueError('Sprawdź rozmiar obrazu, mapy SLIC i liczbę klas.')
    if (not np.isfinite(probabilities).all() or probabilities.min() < 0
            or probabilities.max() > 1 or not np.allclose(probabilities.sum(axis=1), 1)):
        raise ValueError('Niepoprawne prawdopodobieństwa pierwszego CatBoosta.')

    p = pd.DataFrame(probabilities, columns=[f'p_{name}' for name in classes], dtype=np.float32)
    centers, bounds = region_geometry(segments, len(p))
    window = p['p_window'].to_numpy()[segments]
    blocks = [
        p,
        row_features(image, window, centers, aspect_range, config),
        neighbor_probabilities(segments, p, centers, settings['neighbor_hops']),
        local_probabilities(segments, p, bounds, settings),
        structure_features(segments, p, centers, bounds, settings['structure']),
    ]
    table = pd.concat(blocks, axis=1, verify_integrity=True)
    table.insert(0, 'region_id', np.arange(len(p), dtype=np.int32))
    return table


def _part(split):
    return {'train': 'train_oof', 'val': 'val', 'test': 'test'}[split]


def _context_table(root, cache, split, sample, members, aspect_range, config):
    p = read_probabilities(cache, _part(split), sample, members, config['data']['classes'])
    image = read_image(root, sample)
    segments = read_segments(cache, split, sample)
    return sample, extract_context(image, segments, p, aspect_range, config)


def read_context(cache, split, sample):
    """Dla zdjęcia treningowego odczytuje wyłącznie cechy OOF."""
    path = sample_path(TABLES, _part(split), sample, '.joblib')
    return joblib.load(cache.read(STAGE, path))


def prepare_context(root, cache, split, samples, folds, ranges, config, n_jobs=1):
    """Dolicza brakujące tabele. Główny wątek zapisuje wyniki i aktualizuje indeks."""
    part = _part(split)
    members = list(range(1, config['catboost_1']['folds'] + 1))
    by_key = dict(zip(folds['image_key'], folds['fold']))
    jobs = []
    for sample in samples:
        source = cache.read('catboost_1', sample_path(PROBS, part, sample))
        path = sample_path(TABLES, part, sample, '.joblib')
        if cache.ready(STAGE, path) and (cache.folder / path).stat().st_mtime_ns >= source.stat().st_mtime_ns:
            continue
        if split == 'train':
            fold = by_key[sample['image_key']]
            expected, limits = [fold], ranges[f'fold_{fold:02d}']
        else:
            expected, limits = members, ranges['all_train']
        jobs.append(delayed(_context_table)(root, cache, split, sample, expected, limits, config))

    columns = load_json(cache.read(STAGE, COLUMNS)) if cache.ready(STAGE, COLUMNS) else None
    if not jobs:
        if samples and columns is None:
            columns = read_context(cache, split, samples[0]).columns.drop('region_id').tolist()
            with cache.output(STAGE, COLUMNS) as tmp:
                save_json(tmp, columns)
        return 0

    results = Parallel(n_jobs=n_jobs, prefer='threads', return_as='generator_unordered')(jobs)
    for sample, table in tqdm(results, total=len(jobs), desc=f'Auto-context · {part}', unit='zdj.'):
        names = table.columns.drop('region_id').tolist()
        if columns is None:
            columns = names
            with cache.output(STAGE, COLUMNS) as tmp:
                save_json(tmp, columns)
        if names != columns:
            raise ValueError(f"Niezgodne kolumny auto-contextu dla {sample['image_key']}.")
        with cache.output(STAGE, sample_path(TABLES, part, sample, '.joblib')) as tmp:
            joblib.dump(table, tmp, compress=1)
    return len(jobs)


def model_features(cache, split, sample):
    """Łączy cechy bazowe i auto-context w kolejności regionów bez metadanych i GT."""
    base = read_features(cache, split, sample)
    context = read_context(cache, split, sample)
    ids = np.arange(len(base))
    if not np.array_equal(base['region_id'], ids) or not np.array_equal(context['region_id'], ids):
        raise ValueError(f"Niezgodne identyfikatory regionów dla {sample['image_key']}.")
    return pd.concat([base.set_index('region_id'), context.set_index('region_id')],
                     axis=1, verify_integrity=True)
