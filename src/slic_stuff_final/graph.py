"""Korekta surowych predykcji na grafie sąsiedztwa SLIC. Nie wymaga maski GT."""

import numpy as np
from scipy.sparse import csr_matrix
from skimage.color import rgb2lab
from skimage.filters import sobel


def build_graph(image, segments, probabilities):
    """Przygotowuje wygląd regionów i ich wspólnych granic raz na zdjęcie."""
    raw = np.asarray(probabilities, dtype=np.float64)
    if (raw.ndim != 2 or raw.shape[1] < 2 or not np.isfinite(raw).all()
            or np.any(raw < 0) or not np.allclose(raw.sum(axis=1), 1)):
        raise ValueError('Sprawdź prawdopodobieństwa klas przed grafem.')
    n = len(raw)
    if image.shape[:2] != segments.shape or segments.min() != 0 or segments.max() != n - 1:
        raise ValueError('Obraz, mapa SLIC i wyniki modelu muszą dotyczyć tych samych regionów.')
    rows = segments.astype(np.intp, copy=False)
    area = np.bincount(rows.ravel())
    if (area == 0).any():
        raise ValueError('Numery regionów SLIC powinny być kolejne od zera.')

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
    uncertainty = np.clip((1 - raw.max(axis=1)) / (1 - 1 / raw.shape[1]), 0, 1)
    return dict(raw=raw, uncertainty=uncertainty,
                indices=graph.indices, indptr=graph.indptr, edge_ids=graph.data,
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


def predict(data, correction):
    """Zwraca klasy 1–8 po wygładzeniu i zastosowaniu mnożników w kolejności klas."""
    scores = smooth(data, **correction['graph'])
    return (scores * correction['factors']).argmax(axis=1) + 1
