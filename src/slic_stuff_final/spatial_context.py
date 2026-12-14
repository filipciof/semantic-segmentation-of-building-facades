"""Kontekst przestrzenny z map prawdopodobieństw pierwszego CatBoosta."""

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, gaussian_filter1d
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix

from .features import context_strip_means, directional_edges


def region_geometry(segments, n):
    """Jedna ramka i jeden środek dla każdego regionu SLIC w kolejności region_id."""
    flat = segments.ravel()
    area = np.bincount(flat)
    if len(area) != n or (area == 0).any():
        raise ValueError('Mapa SLIC i prawdopodobieństwa mają różne identyfikatory regionów.')
    y, x = np.divmod(np.arange(flat.size), segments.shape[1])
    centers = np.bincount(flat, weights=x) / area, np.bincount(flat, weights=y) / area
    boxes = find_objects(segments + 1, max_label=n)
    bounds = np.array([(x.start, y.start, x.stop, y.stop) for y, x in boxes]).T
    return centers, bounds


def neighbor_probabilities(segments, probabilities, centers, hops):
    """Pierwszy stopień waży długością styku. W drugim każdy unikalny sąsiad ma jeden głos."""
    n = len(probabilities)
    contacts = []
    for a, b in ((segments[:, :-1], segments[:, 1:]), (segments[:-1], segments[1:])):
        border = a != b
        left, right = a[border], b[border]
        contacts.append(np.minimum(left, right).astype(np.int64) * n + np.maximum(left, right))

    pairs, lengths = np.unique(np.concatenate(contacts), return_counts=True)
    a, b = np.divmod(pairs, n)
    source, target = np.r_[a, b], np.r_[b, a]
    features = {}

    def add_neighbors(src, dst, weights, prefix):
        for direction, keep in directional_edges(src, dst, *centers):
            i, j, weight = src[keep], dst[keep], weights[keep]
            total = np.bincount(i, weights=weight, minlength=n)
            for name, p in probabilities.items():
                sums = np.bincount(i, weights=weight * p.to_numpy()[j], minlength=n)
                features[f'{prefix}_{direction}_{name}'] = np.divide(
                    sums, total, out=np.full(n, np.nan, dtype=np.float32), where=total > 0
                )

    if 1 in hops:
        add_neighbors(source, target, np.tile(lengths, 2), 'neighbor')
    if 2 in hops:
        direct = csr_matrix((np.ones(len(source), dtype=bool), (source, target)), shape=(n, n))
        second = (direct @ direct).astype(np.int8)
        second.setdiag(0)
        second = second - second.multiply(direct)
        src, dst = second.nonzero()
        add_neighbors(src, dst, np.ones(len(src)), 'neighbor_2hop')
    return pd.DataFrame(features)


def local_probabilities(segments, probabilities, bounds, settings):
    """Uśrednia mapy w pasach oraz kwadratach o bokach mierzonych w jednostkach SLIC."""
    left, top, right, bottom = bounds
    h, w = segments.shape
    unit = np.sqrt(segments.size / len(probabilities))
    strips = settings['strips']
    reach = max(1, round(strips['length'] * unit))
    depth = max(1, round(strips['thickness'] * unit))

    def rect(x, y, width, height):
        return x.clip(0, w), y.clip(0, h), (x + width).clip(0, w), (y + height).clip(0, h)

    y = (top + bottom - depth) // 2
    x = (left + right - reach) // 2
    bands = {
        'left': rect(left - reach, y, reach, depth),
        'right': rect(right, y, reach, depth),
        'up': rect(x, top - depth, reach, depth),
    }
    squares = {}
    for scale in settings['scales']:
        side = max(1, round(scale * unit))
        x = (left + right - side) // 2
        y = (top + bottom - side) // 2
        squares[f'scale{scale}_left'] = rect(left - side, y, side, side)
        squares[f'scale{scale}_right'] = rect(right, y, side, side)
        squares[f'scale{scale}_up'] = rect(x, top - side, side, side)
        squares[f'scale{scale}_down'] = rect(x, bottom, side, side)

    features = {}
    strip_cols = [f'p_{name}' for name in strips['classes']]
    for name, p in probabilities.items():
        windows = {**bands, **squares} if name in strip_cols else squares
        features.update(context_strip_means(p.to_numpy()[segments], windows, name))

    # W eksperymencie 20 pasy były uporządkowane według kierunku, a kwadraty według klasy.
    cols = [f'context_{d}_{p}_mean' for d in bands for p in strip_cols]
    cols += [f'context_{d}_{p}_mean' for p in probabilities for d in squares]
    return pd.DataFrame(features, dtype=np.float32)[cols]


def structure_columns(probs):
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


def facade_layout(segments, probabilities, centers, bounds, settings):
    """Wykrywa osie okien i wyznacza odpowiadające sobie miejsca na różnych piętrach."""
    left, top, right, bottom = bounds
    n = len(probabilities)
    unit = np.sqrt(segments.size / n)
    radius = max(1, round(unit * settings['radius']))
    flat = segments.ravel()
    y, x = np.divmod(np.arange(flat.size), segments.shape[1])
    cx, cy = np.rint(centers).astype(int)
    window = probabilities['p_window'].to_numpy()[segments]
    row = _axis(window.mean(axis=1, dtype=np.float64), cy, unit, settings)
    column = _axis(window.mean(axis=0, dtype=np.float64), cx, unit, settings)
    i, other_y = _copies(row, top, bottom, radius)
    j, other_x = _copies(column, left, right, radius)
    return dict(cx=cx, cy=cy, radius=radius, row=row, column=column,
                repeat_row=(i, cx[i], other_y), repeat_column=(j, other_x, cy[j]),
                own_horizontal=np.bincount(flat[np.abs(y - cy[flat]) <= radius], minlength=n),
                own_vertical=np.bincount(flat[np.abs(x - cx[flat]) <= radius], minlength=n))


def _mean(total, count):
    return np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)


def structure_features(segments, probabilities, centers, bounds, settings):
    """Oblicza cechy wyłącznie z mapy SLIC i predykcji pierwszego modelu."""
    layout = facade_layout(segments, probabilities, centers, bounds, settings)
    radius = layout['radius']
    h, w = segments.shape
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
        integral = cv2.integral(own[segments], sdepth=cv2.CV_64F)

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

    return pd.DataFrame(features, index=probabilities.index, dtype=np.float32)[structure_columns(probabilities)]
