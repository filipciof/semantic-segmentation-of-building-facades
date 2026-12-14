"""Prostokątne propozycje okien z mapy P(window) i krawędzi obrazu RGB."""

import cv2
import numpy as np


def components(binary):
    """Zwraca (x, y, szerokość, wysokość, pole) dla każdej składowej 8-spójnej."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    return stats[1:]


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


def region_support(rows, boxes, n_regions):
    """Średnia siła zaakceptowanych ramek na pikselach każdego superpiksela."""
    support = np.zeros(rows.shape, dtype=np.float32)
    for box in boxes:
        x, y, w, h = (box[k] for k in ('x', 'y', 'w', 'h'))
        patch = support[y:y+h, x:x+w]
        np.maximum(patch, box['score'], out=patch)
    area = np.bincount(rows.ravel(), minlength=n_regions)
    total = np.bincount(rows.ravel(), weights=support.ravel(), minlength=n_regions)
    return np.divide(total, area, out=np.zeros_like(total), where=area > 0)


def window_labels(data, support, window_column, strength, max_gap):
    """Podnosi wynik okna tam, gdzie wskazuje je ramka i decyzja modelu jest bliska."""
    if not 0 <= strength <= 1 or not 0 <= max_gap <= 1:
        raise ValueError('Siła korekty i maksymalna różnica wyników muszą należeć do [0, 1].')
    p = data['probabilities']
    gap = p.max(axis=1) - p[:, window_column]
    weight = strength * support * (gap <= max_gap)
    adjusted = p * (1 - weight[:, None])
    adjusted[:, window_column] += weight
    return data['class_ids'][adjusted.argmax(axis=1)]


def match_boxes(boxes, gt_boxes, min_iou=0.5):
    """Zachłanne dopasowanie 1:1, według jakości propozycji, do prostokątów składowych GT."""
    used = np.zeros(len(gt_boxes), dtype=bool)
    for box in boxes:
        if used.all():
            break
        xywh = tuple(box[k] for k in ('x', 'y', 'w', 'h'))
        intersection = _overlap(xywh, gt_boxes)
        iou = intersection / (xywh[2]*xywh[3] + gt_boxes[:, 2]*gt_boxes[:, 3] - intersection)
        iou[used] = -1
        best = iou.argmax()
        if iou[best] >= min_iou:
            used[best] = True
    return int(used.sum())
