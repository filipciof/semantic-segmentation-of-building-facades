"""Jednoprzebiegowa korekta prawdopodobieństw na grafie superpikseli."""

import numpy as np
from scipy.sparse import csr_matrix
from skimage.color import rgb2lab
from skimage.filters import sobel

from .probability_maps import pixel_rows


def neighbor_probabilities(image, segments, region_ids, probabilities, color_sigma, edge_sigma):
    """Liczy ważoną średnią oryginalnych wyników bezpośrednich sąsiadów."""
    if color_sigma <= 0 or edge_sigma <= 0:
        raise ValueError('Skale koloru i krawędzi muszą być dodatnie.')
    rows = pixel_rows(segments, region_ids)
    n = len(region_ids)
    area = np.bincount(rows.ravel(), minlength=n)
    if (area == 0).any():
        raise ValueError('Tabela prawdopodobieństw zawiera region spoza mapy SLIC.')

    lab = rgb2lab(image).astype(np.float32)
    edge = sobel(lab[:, :, 0] / 100)
    colors = np.column_stack([
        np.bincount(rows.ravel(), weights=channel.ravel(), minlength=n) / area
        for channel in np.moveaxis(lab, -1, 0)
    ])

    # Każda para pikseli stykających się bokiem dodaje jednostkę długości granicy.
    contacts, strengths = [], []
    for a, b, ea, eb in (
        (rows[:, :-1], rows[:, 1:], edge[:, :-1], edge[:, 1:]),
        (rows[:-1], rows[1:], edge[:-1], edge[1:]),
    ):
        border = a != b
        lo = np.minimum(a[border], b[border])
        hi = np.maximum(a[border], b[border])
        contacts.append(lo * n + hi)
        strengths.append((ea[border] + eb[border]) / 2)

    pairs, inverse, lengths = np.unique(np.concatenate(contacts), return_inverse=True, return_counts=True)
    a, b = np.divmod(pairs, n)
    mean_edge = np.bincount(inverse, weights=np.concatenate(strengths)) / lengths
    color_distance_sq = np.square(colors[a] - colors[b]).sum(axis=1)
    weights = lengths * np.exp(-0.5 * (color_distance_sq / color_sigma**2 + (mean_edge / edge_sigma)**2))

    # Waga styku jest symetryczna. Normalizujemy osobno dla każdego regionu.
    graph = csr_matrix((np.tile(weights, 2), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    totals = np.asarray(graph.sum(axis=1))
    return np.divide(graph @ probabilities, totals, out=probabilities.copy(), where=totals > 0)


def corrected_labels(data, alpha):
    """Miesza obie tabele prawdopodobieństw i odczytuje ID zwycięskiej klasy."""
    if not 0 <= alpha <= 1:
        raise ValueError('Alfa musi należeć do przedziału od 0 do 1.')
    scores = (1 - alpha) * data['probabilities'] + alpha * data['neighbors']
    return data['class_ids'][scores.argmax(axis=1)]


def score_correction(images, alpha, n_classes):
    """Sumuje pikselową macierz pomyłek i skutki zmian według klasy GT."""
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    fixed = np.zeros(n_classes, dtype=np.int64)
    spoiled = np.zeros_like(fixed)
    changed_pixels = 0
    for data in images:
        old = data['prediction'] - 1
        new = corrected_labels(data, alpha) - 1
        counts = data['counts']
        np.add.at(confusion.T, new, counts)

        changed = np.flatnonzero(old != new)
        np.add.at(fixed, new[changed], counts[changed, new[changed]])
        np.add.at(spoiled, old[changed], counts[changed, old[changed]])
        changed_pixels += int(counts[changed].sum())

    return {'confusion': confusion, 'fixed': fixed, 'spoiled': spoiled, 'changed_pixels': changed_pixels}
