"""Rzędy wykrytych okien i ich położenie względem superpikseli."""

import numpy as np
import pandas as pd


FEATURE_COLUMNS = ['row_offset_y', 'row_window_distance_x', 'row_spacing_x', 'row_window_count']


def detect_window_rows(boxes, min_windows=3, tolerance_height=.30, max_slope=.12):
    """Grupuje środki okien w lekko nachylone rzędy. Każda ramka wspiera najwyżej jeden rząd."""
    if min_windows < 2 or tolerance_height <= 0 or max_slope < 0:
        raise ValueError('Rząd wymaga co najmniej dwóch okien, dodatniej tolerancji i nieujemnego nachylenia.')
    if len(boxes) < min_windows:
        return []
    x, y, w, h, score = np.array([[b[k] for k in ('cx', 'cy', 'w', 'h', 'score')]
                                  for b in boxes], dtype=float).T
    available = np.lexsort((x, y))
    tolerance = max(1., tolerance_height * np.median(h))
    slopes = np.unique(np.linspace(-max_slope, max_slope, 9))
    rows = []

    while len(available) >= min_windows:
        best_score = 0.
        best = None
        for slope in slopes:
            offsets = y[available] - slope * x[available]
            residuals = np.abs(offsets[:, None] - offsets)
            for distances in residuals:
                nearby = np.flatnonzero(distances <= tolerance)
                if len(nearby) < min_windows:
                    continue
                weights = score[available[nearby]] * (1 - .5 * (distances[nearby] / tolerance)**2)
                if weights.sum() <= best_score:
                    continue
                # Dwie ramki o niemal tym samym x nie są dwoma kolejnymi oknami rzędu.
                chosen, support = [], 0.
                for j in np.argsort(-weights, kind='stable'):
                    i = available[nearby[j]]
                    if all(abs(x[i] - x[k]) >= .5 * min(w[i], w[k]) for k in chosen):
                        chosen.append(i)
                        support += weights[j]
                if len(chosen) >= min_windows and support > best_score:
                    best, best_score = chosen, support
        if best is None:
            break
        members = np.array(sorted(best, key=lambda i: x[i]))
        xs, ys = x[members], y[members]
        # Dopasowanie do wszystkich środków wybranego rzędu ogranicza wpływ pojedynczej ramki.
        slope = np.clip(np.polyfit(xs, ys, 1, w=np.sqrt(score[members]))[0], -max_slope, max_slope)
        intercept = np.average(ys - slope * xs, weights=score[members])
        rows.append(dict(x=xs, y=ys, slope=slope, intercept=intercept))
        available = available[~np.isin(available, members)]
    return sorted(rows, key=lambda row: np.median(row['y']))


def layout_features(segments, rows):
    """Liczy cztery cechy dla każdego region_id z mapy SLIC."""
    height, width = segments.shape
    labels = segments.ravel()
    areas = np.bincount(labels)
    ids = np.flatnonzero(areas)
    result = pd.DataFrame(np.nan, index=pd.Index(ids, name='region_id'),
                          columns=FEATURE_COLUMNS, dtype=np.float32)
    result['row_window_count'] = np.int32(0)
    if not rows:
        return result.reset_index()

    # Środek piksela (0, 0) to (0.5, 0.5), w tym samym układzie co środki ramek z 06.
    cx = np.bincount(labels, weights=np.tile(np.arange(width) + .5, height))[ids] / areas[ids]
    cy = np.bincount(labels, weights=np.repeat(np.arange(height) + .5, width))[ids] / areas[ids]
    best_distance = np.full(len(ids), np.inf)
    for row in rows:
        xs = row['x']
        slope, intercept = row['slope'], row['intercept']
        # Odległość do odcinka między skrajnymi oknami ogranicza wpływ odległych części fasady.
        projection_x = np.clip((cx + slope * (cy - intercept)) / (1 + slope**2), xs[0], xs[-1])
        distance = (cx - projection_x)**2 + (cy - (slope * projection_x + intercept))**2
        closer = distance < best_distance
        if not closer.any():
            continue
        best_distance[closer] = distance[closer]
        px = cx[closer]
        row_y = slope * np.clip(px, xs[0], xs[-1]) + intercept
        result.loc[closer, 'row_offset_y'] = ((cy[closer] - row_y) / height).astype(np.float32)
        dx = np.min(np.abs(px[:, None] - xs), axis=1)
        result.loc[closer, 'row_window_distance_x'] = (dx / width).astype(np.float32)
        result.loc[closer, 'row_spacing_x'] = np.float32(np.median(np.diff(xs)) / width)
        result.loc[closer, 'row_window_count'] = len(xs)
    return result.reset_index()
