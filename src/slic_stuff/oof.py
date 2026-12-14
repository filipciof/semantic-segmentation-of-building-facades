"""Predykcje out-of-fold i cechy rzędów okien dla drugiego CatBoosta."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import KFold
from tqdm.auto import tqdm

from . import window_geometry, window_layout
from .feature_cache import read_class_counts, read_image, read_mask, read_segments, read_table, temporary_output
from .probability_maps import cache_probabilities, pixel_rows, read_probabilities


def digest(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


def image_folds(samples, n_folds, seed):
    """Przypisuje całe zdjęcia do foldów. Identyczne pliki dostają ten sam fold."""
    groups, inverse = np.unique([s['image_sha256'] for s in samples], return_inverse=True)
    fold = np.empty(len(groups), dtype=int)
    for number, (_, held) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(groups), 1):
        fold[held] = number
    return fold[inverse]


def training_pool(root, cache, run, indices, columns, folder):
    """Buduje Pool wyłącznie ze zdjęć uczących, z wagą purity jak w 03."""
    samples = run['splits']['train']
    n_classes = len(run['class_names'])
    size = sum(np.count_nonzero(read_class_counts(root, cache, samples[i], n_classes).any(axis=1))
               for i in indices)
    x = np.memmap(folder / 'features.bin', mode='w+', dtype=np.float32,
                  shape=(size, len(columns)), order='F')
    y = np.empty(size, dtype=np.int32)
    weights = np.empty(size, dtype=np.float32)
    start = 0
    for i in tqdm(indices, desc='Cechy uczące', unit='zdj.', leave=False):
        table = read_table(cache, run, 'train', i, [*columns, 'label', 'purity'])
        end = start + len(table)
        x[start:end] = table[columns].to_numpy(dtype=np.float32)
        y[start:end] = table['label']
        weights[start:end] = table['purity']
        start = end
    if start != size or not np.array_equal(np.unique(y), np.arange(1, n_classes + 1)):
        raise ValueError('Sprawdź liczbę regionów i obecność każdej klasy w części uczącej foldu.')
    return Pool(x, y, weight=weights, feature_names=columns)


def fit_fold(root, cache, run, indices, columns, params, model_path):
    """Wznawia od zapisanego modelu albo trenuje od zera przez ustaloną liczbę iteracji."""
    if model_path.is_file():
        return CatBoostClassifier().load_model(str(model_path))
    model = CatBoostClassifier(**params)
    with TemporaryDirectory(dir=cache) as folder:
        pool = training_pool(root, cache, run, indices, columns, Path(folder))
        try:
            model.fit(pool)
        finally:
            del pool
    with temporary_output(model_path) as temp:
        model.save_model(str(temp), format='cbm')
    return model


def window_aspect_range(root, run, indices):
    """Liczy P2 i P98 proporcji okien z masek zdjęć uczących, według reguły z 06."""
    ratios = []
    window_id = run['class_names'].index('window') + 1
    for i in indices:
        mask = read_mask(root, run['splits']['train'][i])
        h, w = mask.shape
        x, y, bw, bh, area = window_geometry.components(mask == window_id).T
        keep = ((x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
                & (area >= 2 * mask.size / run['slic']['n_segments']))
        ratios.extend(bw[keep] / bh[keep])
    if not ratios:
        raise ValueError('W części uczącej foldu brakuje okien do oszacowania proporcji.')
    return np.quantile(ratios, [.02, .98]).tolist()


def image_context(rgb, segments, data, classes, n_segments, aspect_range, box_settings, row_settings):
    """Zamienia surowe prawdopodobieństwa regionów na osiem kolumn i cztery cechy układu."""
    ids = data['region_id']
    order = np.argsort(data['class_ids'])
    if (not np.array_equal(data['class_ids'][order], np.arange(1, len(classes) + 1))
            or list(data['class_names'][order]) != list(classes)):
        raise ValueError('Klasy predykcji nie odpowiadają klasom w manifeście.')
    p = data['probabilities'][:, order]
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            and np.allclose(p.sum(axis=1), 1)):
        raise ValueError('Niepoprawne prawdopodobieństwa regionów.')
    rows = pixel_rows(segments, ids)
    p_window = p[:, classes.index('window')][rows]
    unit = np.sqrt(segments.size / n_segments)
    boxes = window_geometry.window_boxes(rgb, p_window, unit, aspect_range, **box_settings)
    layout = window_layout.layout_features(segments, window_layout.detect_window_rows(boxes, **row_settings))
    if not np.array_equal(layout['region_id'].to_numpy(), np.sort(ids)):
        raise ValueError('Mapa SLIC i predykcje mają różne identyfikatory regionów.')
    table = pd.DataFrame(p.astype(np.float32), columns=[f'p_{name}' for name in classes])
    table.insert(0, 'region_id', ids)
    return table.merge(layout, on='region_id', validate='one_to_one', sort=False)


def prepare_fold(root, cache, run, assignments, number, columns, params, fold_dir, table_path,
                 box_settings, row_settings):
    """Zapisuje model, predykcje kolejnych zdjęć oraz gotową tabelę całego foldu."""
    if table_path.is_file():
        return
    fit = np.flatnonzero(assignments != number)
    held = np.flatnonzero(assignments == number)
    model = fit_fold(root, cache, run, fit, columns, params, fold_dir / 'model.cbm')
    if not np.array_equal(np.sort(model.classes_), np.arange(1, len(run['class_names']) + 1)):
        raise ValueError('Model foldu nie przewiduje wszystkich klas.')
    guid = model.get_metadata()['model_guid']
    prob_dir = fold_dir / 'probabilities' / guid
    for i in tqdm(held, desc=f'Predykcje OOF · fold {number}', unit='zdj.'):
        cache_probabilities(prob_dir, cache, run, 'train', i, model)
    del model

    aspect_range = window_aspect_range(root, run, fit)
    tables = []
    for i in tqdm(held, desc=f'Układ okien · fold {number}', unit='zdj.'):
        sample = run['splits']['train'][i]
        table = image_context(read_image(root, sample), read_segments(cache, sample),
                              read_probabilities(prob_dir, sample), run['class_names'],
                              run['slic']['n_segments'], aspect_range, box_settings, row_settings)
        table.insert(0, 'fold', number)
        table.insert(0, 'image_key', sample['image_key'])
        tables.append(table)
    frame = pd.concat(tables, ignore_index=True)
    frame.attrs.update(model_guid=guid, aspect_range=aspect_range)
    with temporary_output(table_path) as temp:
        joblib.dump(frame, temp, compress=3)


def load_oof_table(manifest_path):
    """Wczytuje komplet foldów z manifestu i sprawdza przypisanie każdego zdjęcia."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding='utf8'))
    tables = []
    for number, filename in enumerate(manifest['tables'], 1):
        frame = joblib.load(path.parent / filename)
        expected = {key for key, fold in manifest['fold_by_image'].items() if fold == number}
        if set(frame['image_key']) != expected or not frame['fold'].eq(number).all():
            raise ValueError(f'Niepoprawne przypisanie zdjęć w foldzie {number}.')
        tables.append(frame)
    result = pd.concat(tables, ignore_index=True)
    if result.duplicated(['image_key', 'region_id']).any():
        raise ValueError('Superpiksel występuje więcej niż raz w tabeli OOF.')
    return result
