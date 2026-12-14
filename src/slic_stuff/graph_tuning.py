"""Strojenie korekty grafowej na zapisanych wynikach CatBoosta."""

import numpy as np
from scipy.sparse import csr_matrix
from skimage.color import rgb2lab
from skimage.filters import sobel

from .probability_maps import pixel_rows


def graph_data(image, segments, region_ids):
    """Wyznacza styki, odległości Lab i siłę krawędzi raz na zdjęcie."""
    rows = pixel_rows(segments, region_ids)
    n = len(region_ids)
    area = np.bincount(rows.ravel(), minlength=n)
    if not (area > 0).all() or len(np.unique(region_ids)) != n:
        raise ValueError('Każdy region SLIC musi mieć dokładnie jeden wynik modelu.')

    lab = rgb2lab(image).astype(np.float32)
    edge = sobel(lab[:, :, 0] / 100)
    colors = np.column_stack([
        np.bincount(rows.ravel(), weights=channel.ravel(), minlength=n) / area
        for channel in np.moveaxis(lab, -1, 0)
    ])
    pairs, strengths = [], []
    for a, b, ea, eb in (
        (rows[:, :-1], rows[:, 1:], edge[:, :-1], edge[:, 1:]),
        (rows[:-1], rows[1:], edge[:-1], edge[1:]),
    ):
        border = a != b
        left, right = a[border], b[border]
        pairs.append(np.minimum(left, right) * n + np.maximum(left, right))
        strengths.append((ea[border] + eb[border]) / 2)

    ids, inverse, lengths = np.unique(np.concatenate(pairs), return_inverse=True, return_counts=True)
    a, b = np.divmod(ids, n)
    mean_edge = np.bincount(inverse, weights=np.concatenate(strengths)) / lengths
    color_sq = np.square(colors[a] - colors[b]).sum(axis=1)

    # Oba kierunki styku korzystają z tej samej wagi. Układ grafu pozostaje stały.
    edge_ids = np.arange(len(ids), dtype=np.int32)
    graph = csr_matrix((np.tile(edge_ids, 2), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    return dict(indices=graph.indices, indptr=graph.indptr, edge_ids=graph.data,
                lengths=lengths, color_sq=color_sq, edge_sq=mean_edge ** 2)


def smooth(data, alpha, color_sigma, edge_sigma, passes=1, adaptive=False):
    """Wykonuje synchroniczne kroki grafu. Pewność pochodzi z surowej predykcji."""
    if not 0 <= alpha <= 1 or color_sigma <= 0 or edge_sigma <= 0 or passes < 1:
        raise ValueError('Sprawdź zakres alfy, dodatnie skale i liczbę przebiegów.')
    p = data['raw']
    if alpha == 0:
        return p
    weights = data['lengths'] * np.exp(-0.5 * (
        data['color_sq'] / color_sigma**2 + data['edge_sq'] / edge_sigma**2
    ))
    n = len(p)
    graph = csr_matrix((weights[data['edge_ids']], data['indices'], data['indptr']), shape=(n, n))
    totals = np.asarray(graph.sum(axis=1))
    if adaptive:
        alpha = alpha * data['uncertainty'][:, None]
    for _ in range(passes):
        neighbors = np.divide(graph @ p, totals, out=p.copy(), where=totals > 0)
        p = (1 - alpha) * p + alpha * neighbors
    return p


def uncertainty(raw):
    """Zwraca 0 dla pewnej klasy i 1 dla rozkładu jednostajnego."""
    return np.clip((1 - raw.max(axis=1)) / (1 - 1 / raw.shape[1]), 0, 1)


def confusion(data, params):
    """Sumuje piksele GT według klasy wybranej dla każdego regionu."""
    labels = smooth(data, **params).argmax(axis=1)
    n = data['raw'].shape[1]
    pairs = data['truth'] * n + labels[data['regions']]
    return np.bincount(pairs, weights=data['pixels'], minlength=n * n).reshape(n, n).astype(np.int64)


def evaluation_data(graph, counts):
    """Przechowuje jedynie niezerowe liczniki pikseli GT w regionach."""
    regions, truth = np.nonzero(counts)
    return dict(**graph, uncertainty=uncertainty(graph['raw']),
                regions=regions, truth=truth, pixels=counts[regions, truth])
