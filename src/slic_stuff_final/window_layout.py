"""Prostokątne propozycje okien z mapy P(window) i krawędzi obrazu RGB."""

import cv2
import numpy as np
import pandas as pd


def components(binary):
    """Zwraca (x, y, szerokość, wysokość, pole) dla każdej składowej 8-spójnej."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    return stats[1:]


def window_ratios(mask, window_id, n_segments):
    """Proporcje całych okien z maski treningowej. Pomija małe fragmenty i brzeg zdjęcia."""
    height, width = mask.shape
    x, y, w, h, area = components(mask == window_id).T
    keep = ((x > 0) & (y > 0) & (x + w < width) & (y + h < height)
            & (area >= 2 * mask.size / n_segments))
    return w[keep] / h[keep]


def _side_support(gx, gy, x, y, w, h, radius):
    """Udział długości krawędzi ze wsparciem RGB na każdym z czterech boków."""
    height, width = gx.shape
    supports = []
    for col in (x, x + w - 1):
        band = gx[y:y + h, max(0, col - radius):min(width, col + radius + 1)]
        supports.append(band.any(axis=1).mean())
    for row in (y, y + h - 1):
        band = gy[max(0, row - radius):min(height, row + radius + 1), x:x + w]
        supports.append(band.any(axis=0).mean())
    return np.asarray(supports)


def _overlap(box, others):
    """Pola przecięcia ramki z tablicą ramek w formacie x, y, w, h."""
    x, y, w, h = box
    widths = np.minimum(x + w, others[:, 0] + others[:, 2]) - np.maximum(x, others[:, 0])
    heights = np.minimum(y + h, others[:, 1] + others[:, 3]) - np.maximum(y, others[:, 1])
    return np.maximum(widths, 0) * np.maximum(heights, 0)


def window_boxes(rgb, p_window, unit, aspect_range, levels, min_contrast, min_side_support):
    """Szuka ramek z kontrastem prawdopodobieństwa i wsparciem co najmniej trzech boków."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1/8))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1/8))
    gx = gx > max(0.02, np.quantile(gx, 0.8))
    gy = gy > max(0.02, np.quantile(gy, 0.8))
    radius = max(1, round(0.3 * unit))
    height, width = p_window.shape
    candidates = []
    for level in levels:
        for x, y, w, h, area in components(p_window >= level).tolist():
            if area < 2 * unit**2 or not aspect_range[0] <= w / h <= aspect_range[1]:
                continue
            if x == 0 or y == 0 or x + w == width or y + h == height or area / (w*h) < 0.45:
                continue
            # Kontrast między wnętrzem ramki a pasem wokół niej, przyciętym do obrazu.
            pad = max(1, round(0.2 * min(w, h)))
            inside = p_window[y:y+h, x:x+w]
            outer = p_window[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
            inside_sum = inside.sum(dtype=np.float64)
            mean_in = inside_sum / inside.size
            ring_mean = (outer.sum(dtype=np.float64) - inside_sum) / (outer.size - inside.size)
            contrast = mean_in - ring_mean
            if contrast < min_contrast:
                continue
            sides = _side_support(gx, gy, x, y, w, h, radius)
            if np.count_nonzero(sides >= min_side_support) < 3:
                continue
            score = (mean_in + contrast + sides.mean()) / 3
            candidates.append(dict(x=x, y=y, w=w, h=h, cx=x+w/2, cy=y+h/2,
                                   level=level, contrast=contrast, edge_support=sides.mean(), score=score))

    kept, coords = [], []
    for box in sorted(candidates, key=lambda b: b['score'], reverse=True):
        xywh = tuple(box[k] for k in ('x', 'y', 'w', 'h'))
        if coords:
            others = np.asarray(coords)
            intersection = _overlap(xywh, others)
            area = xywh[2] * xywh[3]
            other_areas = others[:, 2] * others[:, 3]
            iou = intersection / (area + other_areas - intersection)
            containment = intersection / np.minimum(area, other_areas)
            if np.any((iou > 0.45) | (containment > 0.8)):
                continue
        kept.append(box)
        coords.append(xywh)
    return kept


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


def row_features(image, p_window, centers, aspect_range, config):
    """Opisuje położenie każdego regionu względem najbliższego wykrytego rzędu."""
    height, width = p_window.shape
    unit = np.sqrt(p_window.size / config['slic']['n_segments'])
    settings = config['auto_context']
    boxes = window_boxes(image, p_window, unit, aspect_range, **settings['box_settings'])
    rows = detect_window_rows(boxes, **settings['row_settings'])

    # Środek pierwszego piksela w układzie współrzędnych ramek to (0.5, 0.5).
    cx, cy = centers[0] + .5, centers[1] + .5
    result = pd.DataFrame(np.nan, index=np.arange(len(cx)), columns=FEATURE_COLUMNS, dtype=np.float32)
    result['row_window_count'] = np.float32(0)
    best_distance = np.full(len(cx), np.inf)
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
        result.loc[closer, 'row_window_count'] = np.float32(len(xs))
    return result
