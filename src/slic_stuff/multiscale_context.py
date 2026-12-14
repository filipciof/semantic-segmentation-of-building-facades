"""Kierunkowe średnie prawdopodobieństw klas w kilku skalach."""

import inspect

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects
from tqdm.auto import tqdm

from .feature_cache import read_segments, temporary_output
from .features import context_strip_means
from .probability_maps import pixel_rows


def context_windows(rows, n_regions, scales):
    """Wyznacza kwadraty przylegające do czterech boków ramki każdego regionu."""
    if not scales or len(set(scales)) != len(scales) or any(s <= 0 for s in scales):
        raise ValueError('Podaj różne dodatnie skale okien.')
    boxes = find_objects(rows + 1, max_label=n_regions)
    if any(box is None for box in boxes):
        raise ValueError('Tabela zawiera region spoza mapy SLIC.')

    left, top, right, bottom = np.array([
        (x.start, y.start, x.stop, y.stop) for y, x in boxes
    ]).T
    h, w = rows.shape
    unit = np.sqrt(rows.size / n_regions)
    windows = {}
    for scale in scales:
        side = max(1, round(scale * unit))
        x = (left + right - side) // 2
        y = (top + bottom - side) // 2
        corners = {
            'left': (left - side, y),
            'right': (right, y),
            'up': (x, top - side),
            'down': (x, bottom),
        }
        for direction, (x0, y0) in corners.items():
            windows[f'scale{scale}_{direction}'] = (
                x0.clip(0, w), y0.clip(0, h), (x0 + side).clip(0, w), (y0 + side).clip(0, h)
            )
    return windows


def multiscale_probabilities(segments, probabilities, scales):
    """Liczy wszystkie okna z jednego obrazu całkowego na klasę."""
    if not probabilities.index.is_unique:
        raise ValueError('Każdy region_id musi mieć jeden wiersz prawdopodobieństw.')
    rows = pixel_rows(segments, probabilities.index.to_numpy())
    windows = context_windows(rows, len(probabilities), scales)
    features = {}
    for name, values in probabilities.items():
        response = values.to_numpy(dtype=np.float32)[rows]
        features.update(context_strip_means(response, windows, name))
    return pd.DataFrame(features, index=probabilities.index, dtype=np.float32)


def add_multiscale_context(cache, samples, groups, probability_columns, scales, split):
    """Dołącza cechy do tabel zdjęć i zachowuje je w cache."""
    code = ''.join(inspect.getsource(f) for f in (
        pixel_rows, context_windows, context_strip_means, multiscale_probabilities
    ))
    for sample in tqdm(samples, desc=f'Kontekst wieloskalowy · {split}', unit='zdj.'):
        key = sample['image_key']
        frame = groups[key]
        p = frame[probability_columns].astype(np.float32)
        signature = joblib.hash((code, sample.get('segment_key', sample['cache_key']), scales,
                                 probability_columns, p.index.to_numpy(dtype=np.int64),
                                 np.ascontiguousarray(p.to_numpy())))
        path = cache / 'multiscale_probabilities' / f'{signature}.joblib'
        if path.is_file():
            block = joblib.load(path)
        else:
            block = multiscale_probabilities(read_segments(cache, sample), p, scales)
            with temporary_output(path) as tmp:
                joblib.dump(block, tmp, compress=1)
        previous = [col for col in frame if col.startswith('context_scale')]
        groups[key] = pd.concat([frame.drop(columns=previous), block], axis=1)
