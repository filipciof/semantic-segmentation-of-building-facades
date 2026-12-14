"""Geometria parapetu względem okna i miękka korekta wyników grafu."""

import cv2
import numpy as np

from .window_geometry import components


def paired_sill_sizes(mask, window_id, sill_id, n_segments):
    """Mierzy szerokość i wysokość parapetu względem okna nad nim w masce train."""
    height, width = mask.shape
    min_area = 2 * mask.size / n_segments
    windows = components(mask == window_id)
    wx, wy, ww, wh, _ = windows[windows[:, 4] >= min_area].T
    sizes = []
    eligible = 0
    for x, y, w, h, area in components(mask == sill_id):
        if area < min_area or x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        eligible += 1
        gap = y - (wy + wh)
        overlap = np.minimum(x + w, wx + ww) - np.maximum(x, wx)
        nearby = np.flatnonzero((gap >= -1) & (gap <= .02 * height) & (overlap >= .5 * w))
        if nearby.size:
            # Najbliższa dolna krawędź okna, przy remisie największe pokrycie poziome.
            best = nearby[np.lexsort((-overlap[nearby], np.abs(gap[nearby])))[0]]
            sizes.append((w / ww[best], h / wh[best]))
    return sizes, eligible


def sill_boxes(rgb, p_sill, windows, width_ratio, height_ratios, min_probability, min_edge_support):
    """Wybiera pod każdym oknem pas z sygnałem parapetu i poziomą dolną krawędzią."""
    if not windows:
        return []
    height, width = p_sill.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gradient = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1/8))
    edges = gradient > max(.02, np.quantile(gradient, .8))
    boxes = []
    for window in windows:
        w, h = window['w'], window['h']
        center = window['x'] + w / 2
        left = max(0, round(center - width_ratio * w / 2))
        right = min(width, round(center + width_ratio * w / 2))
        top = window['y'] + h
        best = None
        for ratio in height_ratios:
            depth = max(1, round(ratio * h))
            bottom = top + depth
            if bottom >= height or depth >= right - left:
                continue
            probability = p_sill[top:bottom, left:right].mean()
            if probability < min_probability:
                continue
            # Tolerancja wokół dolnej granicy pasa nie sięga krawędzi samego okna.
            radius = min(max(1, round(.1 * depth)), depth - 1)
            band = edges[bottom - radius:min(height, bottom + radius + 1), left:right]
            edge_support = band.any(axis=0).mean()
            if edge_support < min_edge_support:
                continue
            score = window['score'] * np.sqrt(probability * edge_support)
            if best is None or score > best['score']:
                best = dict(x=left, y=top, w=right-left, h=depth, score=score)
        if best is not None:
            boxes.append(best)
    return boxes


def geometry_probabilities(probabilities, corrections, max_gap):
    """Łączy wskazówki (kolumna klasy, wsparcie regionu, siła) z wynikami grafu."""
    if not 0 <= max_gap <= 1:
        raise ValueError('Maksymalna różnica prawdopodobieństw musi należeć do [0, 1].')
    top = probabilities.max(axis=1)
    bonus = np.zeros_like(probabilities)
    for column, support, strength in corrections:
        if not 0 <= strength <= 1:
            raise ValueError('Siła korekty musi należeć do [0, 1].')
        close = (top - probabilities[:, column]) <= max_gap
        bonus[:, column] += strength * support * close
    total = bonus.sum(axis=1, keepdims=True)
    remaining = np.maximum(0, 1 - total)
    return (remaining * probabilities + bonus) / (remaining + total)
