"""Profile klas i powtarzalność elementów w skali całej fasady."""

from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, gaussian_filter1d
from scipy.signal import find_peaks
from tqdm.auto import tqdm

from .feature_cache import read_segments, temporary_output
from .probability_maps import pixel_rows


def feature_columns(probs):
    columns = [f'axis_{name}_{stat}' for name in ('row', 'column')
               for stat in ('count', 'spacing', 'offset', 'prominence')]
    columns += ['top_row_offset', 'bottom_row_offset', 'repeat_row_count', 'repeat_column_count']
    return columns + [f'{group}_{p}_mean' for group in
                      ('band_horizontal', 'band_vertical', 'repeat_row', 'repeat_column') for p in probs]


def _axis(profile, centers, unit, settings):
    """Szuka osi w profilu P(window) i najbliższej osi dla każdego regionu."""
    smooth = gaussian_filter1d(profile, sigma=unit * settings['sigma'])
    peaks, info = find_peaks(smooth, height=settings['min_height'],
                             prominence=settings['prominence'],
                             distance=max(1, unit * settings['min_distance']))
    offset = np.full(len(centers), np.nan)
    strength = np.full(len(centers), np.nan)
    if len(peaks):
        nearest = np.abs(centers[:, None] - peaks).argmin(axis=1)
        offset = centers - peaks[nearest]
        strength = info['prominences'][nearest]
    return dict(profile=smooth, peaks=peaks, offset=offset, strength=strength)


def _copies(axis, low, high, radius):
    """Przenosi środek regionu względem kolejnych osi, zachowując przesunięcie."""
    peaks = axis['peaks']
    if len(peaks) < 2:
        return np.array([], dtype=int), np.array([], dtype=int)
    target = axis['offset'][:, None] + peaks
    valid = (target >= 0) & (target < len(axis['profile']))
    # Pomijamy własną oś i okna nachodzące na ramkę analizowanego regionu.
    valid &= (target + radius < low[:, None]) | (target - radius >= high[:, None])
    region, j = np.nonzero(valid)
    return region, target[region, j]


def facade_layout(segments, probabilities, settings):
    """Zwraca osie, środki i położenie próbek do obliczeń oraz wizualizacji."""
    if not probabilities.index.is_unique:
        raise ValueError('Każdy region_id musi mieć dokładnie jeden wiersz.')
    rows = pixel_rows(segments, probabilities.index.to_numpy())
    n = len(probabilities)
    boxes = find_objects(rows + 1, max_label=n)
    if any(box is None for box in boxes):
        raise ValueError('Tabela zawiera region spoza mapy SLIC.')
    left, top, right, bottom = np.array([
        (x.start, y.start, x.stop, y.stop) for y, x in boxes
    ]).T
    h, w = rows.shape
    unit = np.sqrt(rows.size / n)
    radius = max(1, round(unit * settings['radius']))
    flat = rows.ravel()
    area = np.bincount(flat)
    y, x = np.divmod(np.arange(rows.size), w)
    cx = np.rint(np.bincount(flat, weights=x) / area).astype(int)
    cy = np.rint(np.bincount(flat, weights=y) / area).astype(int)
    window = probabilities['p_window'].to_numpy(dtype=np.float32)[rows]
    row = _axis(window.mean(axis=1, dtype=np.float64), cy, unit, settings)
    column = _axis(window.mean(axis=0, dtype=np.float64), cx, unit, settings)
    i, other_y = _copies(row, top, bottom, radius)
    j, other_x = _copies(column, left, right, radius)
    return dict(rows=rows, cx=cx, cy=cy, radius=radius, row=row, column=column,
                repeat_row=(i, cx[i], other_y), repeat_column=(j, other_x, cy[j]),
                own_horizontal=np.bincount(flat[np.abs(y - cy[flat]) <= radius], minlength=n),
                own_vertical=np.bincount(flat[np.abs(x - cx[flat]) <= radius], minlength=n))


def _mean(total, count):
    return np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)


def structure_features(segments, probabilities, settings):
    """Oblicza cechy wyłącznie z mapy SLIC i predykcji pierwszego modelu."""
    layout = facade_layout(segments, probabilities, settings)
    rows, radius = layout['rows'], layout['radius']
    h, w = rows.shape
    n = len(probabilities)
    features = {}
    for name in ('row', 'column'):
        axis = layout[name]
        peaks = axis['peaks']
        size = len(axis['profile'])
        features[f'axis_{name}_count'] = len(peaks)
        features[f'axis_{name}_spacing'] = np.median(np.diff(peaks)) / size if len(peaks) > 1 else np.nan
        features[f'axis_{name}_offset'] = axis['offset'] / size
        features[f'axis_{name}_prominence'] = axis['strength']

    cy, cx = layout['cy'], layout['cx']
    peaks = layout['row']['peaks']
    features['top_row_offset'] = (cy - peaks[0]) / h if len(peaks) else np.nan
    features['bottom_row_offset'] = (cy - peaks[-1]) / h if len(peaks) else np.nan
    for name in ('repeat_row', 'repeat_column'):
        features[f'{name}_count'] = np.bincount(layout[name][0], minlength=n)

    x0, x1 = np.maximum(0, cx - radius), np.minimum(w, cx + radius + 1)
    y0, y1 = np.maximum(0, cy - radius), np.minimum(h, cy + radius + 1)
    for p, values in probabilities.items():
        own = values.to_numpy(dtype=np.float32)
        integral = cv2.integral(own[rows], sdepth=cv2.CV_64F)

        # Z pasów przez cały kadr odejmujemy piksele samego regionu.
        horizontal = integral[y1, w] - integral[y0, w]
        vertical = integral[h, x1] - integral[h, x0]
        for direction, total, area in [('horizontal', horizontal, (y1 - y0) * w),
                                       ('vertical', vertical, (x1 - x0) * h)]:
            same = layout[f'own_{direction}']
            features[f'band_{direction}_{p}_mean'] = _mean(total - own * same, area - same)

        # Każda dostępna kopia ma jeden głos, również przy brzegu kadru.
        for name in ('repeat_row', 'repeat_column'):
            i, x, y = layout[name]
            l, r = np.maximum(0, x - radius), np.minimum(w, x + radius + 1)
            t, b = np.maximum(0, y - radius), np.minimum(h, y + radius + 1)
            total = integral[b, r] - integral[t, r] - integral[b, l] + integral[t, l]
            means = total / ((b - t) * (r - l))
            sums = np.bincount(i, weights=means, minlength=n)
            features[f'{name}_{p}_mean'] = _mean(sums, features[f'{name}_count'])

    return pd.DataFrame(features, index=probabilities.index, dtype=np.float32)[feature_columns(probabilities)]


def add_structure_context(cache, samples, groups, probs, settings, split):
    """Zapisuje wyniki dla każdego zdjęcia i wznawia przerwaną ekstrakcję."""
    code = Path(__file__).read_bytes()
    for sample in tqdm(samples, desc=f'Struktura fasady · {split}', unit='zdj.'):
        key = sample['image_key']
        frame = groups[key]
        p = frame[probs].astype(np.float32)
        signature = joblib.hash((code, sample['segment_key'], settings, probs,
                                 p.index.to_numpy(dtype=np.int64), np.ascontiguousarray(p.to_numpy())))
        path = cache / 'facade_structure' / f'{signature}.joblib'
        if path.is_file():
            block = joblib.load(path)
        else:
            block = structure_features(read_segments(cache, sample), p, settings)
            with temporary_output(path) as tmp:
                joblib.dump(block, tmp, compress=1)
        groups[key] = pd.concat([frame.drop(columns=block.columns, errors='ignore'), block], axis=1)
