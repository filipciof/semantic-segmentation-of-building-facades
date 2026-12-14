"""Kierunkowe średnie prawdopodobieństw dla pierwszego i drugiego sąsiedztwa SLIC."""

import hashlib
import inspect

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm.auto import tqdm

from .feature_cache import read_segments, temporary_output
from .features import directional_edges
from .probability_maps import pixel_rows


def directional_probabilities(segments, probabilities):
    """Wiersze tabeli są indeksowane przez region_id. Brak sąsiada daje NaN."""
    ids = probabilities.index.to_numpy()
    rows = pixel_rows(segments, ids)
    n = len(ids)
    area = np.bincount(rows.ravel(), minlength=n)
    if not probabilities.index.is_unique or (area == 0).any():
        raise ValueError('Tabela musi zawierać po jednym wierszu dla każdego regionu SLIC.')

    y, x = np.divmod(np.arange(rows.size), rows.shape[1])
    cx = np.bincount(rows.ravel(), weights=x) / area
    cy = np.bincount(rows.ravel(), weights=y) / area
    contacts = []
    for a, b in ((rows[:, :-1], rows[:, 1:]), (rows[:-1], rows[1:])):
        border = a != b
        left, right = a[border], b[border]
        contacts.append(np.minimum(left, right) * n + np.maximum(left, right))

    pairs, lengths = np.unique(np.concatenate(contacts), return_counts=True)
    a, b = np.divmod(pairs, n)
    source, target = np.r_[a, b], np.r_[b, a]
    weights = np.tile(lengths, 2)
    features = {}
    for direction, keep in directional_edges(source, target, cx, cy):
        src, dst, weight = source[keep], target[keep], weights[keep]
        total = np.bincount(src, weights=weight, minlength=n)
        for name, p in probabilities.items():
            sums = np.bincount(src, weights=weight * p.to_numpy()[dst], minlength=n)
            features[f'neighbor_{direction}_{name}'] = np.divide(
                sums, total, out=np.full(n, np.nan, dtype=np.float32), where=total > 0
            )
    return pd.DataFrame(features, index=probabilities.index)


def add_directional_context(cache, samples, groups, probability_columns, split):
    """Dołącza 32 kolumny. Zapis osobno dla zdjęcia pozwala wznowić obliczenia."""
    code = ''.join(inspect.getsource(f) for f in (pixel_rows, directional_edges, directional_probabilities))
    for sample in tqdm(samples, desc=f'Sąsiedzi · {split}', unit='zdj.'):
        key = sample['image_key']
        frame = groups[key]
        p = frame[probability_columns].astype(np.float32)
        signature = hashlib.sha256(code.encode())
        signature.update(sample.get('segment_key', sample['cache_key']).encode())
        signature.update('|'.join(probability_columns).encode())
        signature.update(p.index.to_numpy(dtype=np.int64).tobytes())
        signature.update(p.to_numpy().tobytes())
        path = cache / 'directional_probabilities' / f'{signature.hexdigest()}.joblib'
        if path.is_file():
            neighbors = joblib.load(path)
        else:
            neighbors = directional_probabilities(read_segments(cache, sample), p)
            with temporary_output(path) as tmp:
                joblib.dump(neighbors, tmp, compress=1)
        # Kolejne uruchomienie tej samej komórki zastępuje obliczone kolumny.
        groups[key] = pd.concat([frame.drop(columns=neighbors.columns, errors='ignore'), neighbors], axis=1)


def second_hop_probabilities(segments, probabilities):
    """Średnia po różnych regionach w odległości dokładnie dwóch styków bokiem."""
    ids = probabilities.index.to_numpy()
    rows = pixel_rows(segments, ids)
    n = len(ids)
    area = np.bincount(rows.ravel(), minlength=n)
    if not probabilities.index.is_unique or (area == 0).any():
        raise ValueError('Tabela musi zawierać po jednym wierszu dla każdego regionu SLIC.')

    y, x = np.divmod(np.arange(rows.size), rows.shape[1])
    cx = np.bincount(rows.ravel(), weights=x) / area
    cy = np.bincount(rows.ravel(), weights=y) / area
    sources, targets = [], []
    for a, b in ((rows[:, :-1], rows[:, 1:]), (rows[:-1], rows[1:])):
        border = a != b
        sources.append(a[border])
        targets.append(b[border])
    src, dst = np.concatenate(sources), np.concatenate(targets)
    direct = csr_matrix((np.ones(src.size, dtype=bool), (src, dst)), shape=(n, n))
    direct = direct.maximum(direct.T)

    # Mnożenie macierzy bool łączy regiony osiągalne przez dowolnego pośrednika.
    second = (direct @ direct).astype(np.int8)
    second.setdiag(0)
    second = second - second.multiply(direct)
    src, dst = second.nonzero()

    features = {}
    for direction, keep in directional_edges(src, dst, cx, cy):
        source, target = src[keep], dst[keep]
        count = np.bincount(source, minlength=n)
        for name, p in probabilities.items():
            total = np.bincount(source, weights=p.to_numpy()[target], minlength=n)
            features[f'neighbor_2hop_{direction}_{name}'] = np.divide(
                total, count, out=np.full(n, np.nan, dtype=np.float32), where=count > 0
            )
    return pd.DataFrame(features, index=probabilities.index)


def add_second_hop_context(cache, samples, groups, probability_columns, split):
    """Dołącza drugi stopień do tabeli każdego zdjęcia i zachowuje go w cache."""
    code = ''.join(inspect.getsource(f) for f in (pixel_rows, directional_edges, second_hop_probabilities))
    for sample in tqdm(samples, desc=f'Sąsiedzi 2. stopnia · {split}', unit='zdj.'):
        key = sample['image_key']
        frame = groups[key]
        p = frame[probability_columns].astype(np.float32)
        signature = hashlib.sha256(code.encode())
        signature.update(sample.get('segment_key', sample['cache_key']).encode())
        signature.update('|'.join(probability_columns).encode())
        signature.update(p.index.to_numpy(dtype=np.int64).tobytes())
        signature.update(p.to_numpy().tobytes())
        path = cache / 'second_hop_probabilities' / f'{signature.hexdigest()}.joblib'
        if path.is_file():
            neighbors = joblib.load(path)
        else:
            neighbors = second_hop_probabilities(read_segments(cache, sample), p)
            with temporary_output(path) as tmp:
                joblib.dump(neighbors, tmp, compress=1)
        groups[key] = pd.concat([frame.drop(columns=neighbors.columns, errors='ignore'), neighbors], axis=1)
