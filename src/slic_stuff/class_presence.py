"""Rozpoznawanie obecności klas na zdjęciu i korekta wyników ensemble z 22B."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import graph_tuning as gt


FEATURE_NAMES = [
    'top_1_mean', 'p90', 'p95', 'p99', 'mean', 'area_above_half',
    'components', 'largest_area', 'center_x', 'center_y', 'spread_x', 'spread_y',
]


def prepare_image(graph, segments, ids, raw):
    """Dołącza geometrię SLIC i uśrednione prawdopodobieństwa. Nie potrzebuje GT."""
    h, w = segments.shape
    rows = gt.pixel_rows(segments, ids).ravel()
    size = np.bincount(rows)
    y, x = np.divmod(np.arange(rows.size), w)
    cx = np.bincount(rows, weights=(x + 0.5) / w) / size
    cy = np.bincount(rows, weights=(y + 0.5) / h) / size
    n = len(ids)
    adjacency = csr_matrix((np.ones(len(graph['indices']), dtype=bool),
                            graph['indices'], graph['indptr']), shape=(n, n))
    return dict(graph, raw=raw, uncertainty=gt.uncertainty(raw), ids=ids,
                area=size / rows.size, cx=cx, cy=cy, adjacency=adjacency)


def image_features(image, scores, target_ids):
    """Jeden wiersz cech na klasę z mapy po grafie, przed mnożnikami."""
    area, x, y = image['area'], image['cx'], image['cy']
    top = max(1, int(np.ceil(len(area) * 0.01)))
    rows = []
    for k in target_ids:
        p = scores[:, k]
        strong = np.flatnonzero(p > 0.5)
        count, largest = 0, 0.
        if len(strong):
            graph = image['adjacency'][strong][:, strong]
            count, labels = connected_components(graph, directed=False)
            largest = np.bincount(labels, weights=area[strong]).max()

        # Większe i pewniejsze regiony mają większy wpływ na położenie klasy.
        mass = area * p**2
        mass /= max(mass.sum(), 1e-12)
        cx, cy = mass @ x, mass @ y
        sx, sy = np.sqrt(mass @ (x - cx)**2), np.sqrt(mass @ (y - cy)**2)
        rows.append([np.partition(p, -top)[-top:].mean(), *np.percentile(p, [90, 95, 99]),
                     area @ p, area[strong].sum(), count, largest, cx, cy, sx, sy])
    return np.array(rows)


def fit_detectors(x, y, regularization):
    """Osobny skaler i regresja logistyczna dla każdej klasy."""
    models = []
    for k in range(y.shape[1]):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=regularization, max_iter=500))
        model.fit(x[:, k], y[:, k])
        models.append(model)
    return dict(models=models, prior=y.mean(axis=0))


def predict_presence(detectors, x):
    return np.column_stack([model.predict_proba(x[:, k])[:, 1]
                            for k, model in enumerate(detectors['models'])])


def inner_predictions(x, y, regularization, n_splits, seed):
    """Ocenia detektory na zdjęciach pominiętych przy ich dopasowaniu."""
    probabilities = np.empty(y.shape, dtype=float)
    priors = np.empty_like(probabilities)
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit, held in folds.split(x):
        detectors = fit_detectors(x[fit], y[fit], regularization)
        probabilities[held] = predict_presence(detectors, x[held])
        priors[held] = detectors['prior']
    return probabilities, priors


def multipliers(probabilities, prior, strength, mode):
    """Koryguje tylko wybrane klasy. Siła 0 odtwarza 22B."""
    change = probabilities - prior
    if mode == 'suppress':
        change = np.minimum(change, 0.)
    elif mode != 'both':
        raise ValueError('Wybierz tryb suppress lub both.')
    return 1 + strength * change


def predict_labels(scores, factors, target_ids, correction):
    """Zamienia prawdopodobieństwa po grafie na klasy 1–8."""
    adjusted = np.array(factors, dtype=float)
    adjusted[target_ids] *= correction
    return (scores * adjusted).argmax(axis=1) + 1


def predict_mask(rgb, segments, region_ids, p6, p8, bundle):
    """Zwraca maskę i szacowaną obecność klas dla nowego zdjęcia bez maski GT."""
    weights = bundle['weights']
    raw = weights['21'] * p6 + weights['22'] * p8
    graph = gt.graph_data(rgb, segments, region_ids)
    image = prepare_image(graph, segments, region_ids, raw)
    config, target_ids = bundle['config'], bundle['target_ids']
    scores = gt.smooth(image, **config['graph'])
    x = image_features(image, scores, target_ids)
    detectors = bundle['detectors']
    q = predict_presence(detectors, x[:, bundle['columns']][None])[0]
    change = multipliers(q, detectors['prior'], bundle['strength'], bundle['mode'])
    labels = predict_labels(scores, config['factors'], target_ids, change)
    return labels[gt.pixel_rows(segments, region_ids)], q
