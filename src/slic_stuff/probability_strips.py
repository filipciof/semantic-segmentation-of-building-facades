"""Średnie prawdopodobieństwa klas w pasach obok regionu i nad nim."""

import inspect

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects
from tqdm.auto import tqdm

from .feature_cache import read_segments, temporary_output
from .features import context_strip_means
from .probability_maps import pixel_rows


def strip_windows(rows, n_regions, length, thickness):
    """Prostokąty (x0, y0, x1, y1) w kolejności wierszy tabeli regionów."""
    if not (np.isfinite(length) and length > 0 and np.isfinite(thickness) and thickness > 0):
        raise ValueError('Długość i grubość pasa muszą być dodatnie.')
    boxes = find_objects(rows + 1, max_label=n_regions)
    if any(box is None for box in boxes):
        raise ValueError('Tabela zawiera identyfikator regionu spoza mapy SLIC.')
    left, top, right, bottom = np.array([
        (x.start, y.start, x.stop, y.stop) for y, x in boxes
    ]).T
    h, w = rows.shape
    unit = np.sqrt(rows.size / n_regions)
    reach = max(1, round(length * unit))
    depth = max(1, round(thickness * unit))
    y0 = (top + bottom - depth) // 2
    x0 = (left + right - reach) // 2
    windows = {
        'left': (left - reach, y0, left, y0 + depth),
        'right': (right, y0, right + reach, y0 + depth),
        'up': (x0, top - depth, x0 + reach, top),
    }
    return {name: (x0.clip(0, w), y0.clip(0, h), x1.clip(0, w), y1.clip(0, h))
            for name, (x0, y0, x1, y1) in windows.items()}


def strip_probabilities(segments, probabilities, length, thickness):
    """Rozkłada wyniki regionów na piksele i liczy średnią w każdym pasie."""
    if not probabilities.index.is_unique:
        raise ValueError('Każdy region_id musi mieć jeden wiersz prawdopodobieństw.')
    rows = pixel_rows(segments, probabilities.index.to_numpy())
    windows = strip_windows(rows, len(probabilities), length, thickness)
    features = {}
    for name, values in probabilities.items():
        response = values.to_numpy(dtype=np.float32)[rows]
        features.update(context_strip_means(response, windows, name))
    return pd.DataFrame(features, index=probabilities.index, dtype=np.float32)


def add_strip_context(cache, samples, groups, probability_columns, length, thickness, split):
    """Dołącza pasy do kontekstu i zapisuje tabelę każdego zdjęcia osobno."""
    code = ''.join(inspect.getsource(f) for f in (pixel_rows, strip_windows, context_strip_means,
                                                   strip_probabilities))
    for sample in tqdm(samples, desc=f'Pasy · {split}', unit='zdj.'):
        key = sample['image_key']
        frame = groups[key]
        p = frame[probability_columns].astype(np.float32)
        signature = joblib.hash((code, sample.get('segment_key', sample['cache_key']), length, thickness,
                                 probability_columns, p.index.to_numpy(dtype=np.int64),
                                 np.ascontiguousarray(p.to_numpy())))
        path = cache / 'probability_strips' / f'{signature}.joblib'
        if path.is_file():
            strips = joblib.load(path)
        else:
            strips = strip_probabilities(read_segments(cache, sample), p, length, thickness)
            with temporary_output(path) as tmp:
                joblib.dump(strips, tmp, compress=1)
        groups[key] = pd.concat([frame.drop(columns=strips.columns, errors='ignore'), strips], axis=1)
