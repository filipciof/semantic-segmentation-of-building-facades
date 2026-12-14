"""Ciągłość koloru i pionowych krawędzi wokół superpiksela."""

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.color import rgb2lab
from skimage.filters import sobel_v

from . import features


def base_config(config):
    """Zwraca ustawienia używane przez dotychczasowe filtry."""
    return {key: value for key, value in config.items() if key != 'vertical_scales'}


def _strip_mean(integral, x0, x1, y0, y1):
    """Średnia kanałów w prostokącie przyciętym do obrazu."""
    h, w = np.array(integral.shape[:2]) - 1
    x0, x1 = x0.clip(0, w), x1.clip(0, w)
    y0, y1 = y0.clip(0, h), y1.clip(0, h)
    area = ((x1 - x0) * (y1 - y0))[:, None]
    total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    return np.divide(total, area, out=np.full_like(total, np.nan), where=area > 0)


def vertical_features(image, segments, scales):
    """Porównuje region z pasami powyżej, poniżej i po ich bokach."""
    if not scales or len(set(scales)) != len(scales) or any(scale <= 0 for scale in scales):
        raise ValueError('Podaj różne dodatnie skale pionowych pasów.')
    ids, region, counts = np.unique(segments.ravel(), return_inverse=True, return_counts=True)
    rows, cols = np.divmod(np.arange(segments.size), segments.shape[1])
    center_x = np.rint(np.bincount(region, weights=cols) / counts).astype(int)
    top = np.full(len(ids), segments.shape[0])
    bottom = np.zeros(len(ids), dtype=int)
    np.minimum.at(top, region, rows)
    np.maximum.at(bottom, region, rows)
    bottom += 1

    lab = rgb2lab(image).astype(np.float32)
    edge = np.abs(sobel_v(gaussian_filter(lab[:, :, 0] / 100, sigma=1)))
    channels = np.dstack((lab, edge))
    integral = cv2.integral(channels, sdepth=cv2.CV_64F)
    region_mean = np.column_stack([
        np.bincount(region, weights=channel.ravel()) / counts
        for channel in np.moveaxis(channels, -1, 0)
    ])

    unit = np.sqrt(segments.size / len(ids))
    width = max(1, round(1.5 * unit))
    x0 = center_x - width // 2
    x1 = x0 + width
    result = {'region_id': ids}
    for scale in scales:
        depth = max(1, round(scale * unit))
        for direction, y0, y1 in [('up', top - depth, top), ('down', bottom, bottom + depth)]:
            middle = _strip_mean(integral, x0, x1, y0, y1)
            left = _strip_mean(integral, x0 - width, x0, y0, y1)
            right = _strip_mean(integral, x1, x1 + width, y0, y1)
            side_distances = np.stack([
                np.linalg.norm(middle[:, :3] - side[:, :3], axis=1) for side in (left, right)
            ])
            valid_sides = np.isfinite(side_distances).sum(axis=0)
            prefix = f'vertical_{direction}_s{scale}'
            result[f'{prefix}_region_lab_distance'] = np.linalg.norm(middle[:, :3] - region_mean[:, :3], axis=1)
            result[f'{prefix}_side_lab_distance'] = np.divide(
                np.nansum(side_distances, axis=0), valid_sides,
                out=np.full(len(ids), np.nan), where=valid_sides > 0,
            )
            result[f'{prefix}_edge_mean'] = middle[:, 3]
            result[f'{prefix}_region_edge_difference'] = np.abs(middle[:, 3] - region_mean[:, 3])
    return pd.DataFrame({k: v if k == 'region_id' else v.astype(np.float32) for k, v in result.items()})


def add_vertical_columns(table, vertical):
    """Dołącza cechy obliczone na tej samej mapie SLIC."""
    if not np.array_equal(table['region_id'], vertical['region_id']):
        raise ValueError('Tabele cech mają różne identyfikatory lub kolejność regionów.')
    return pd.concat([table, vertical.drop(columns='region_id')], axis=1)


def extract_image_features(image, segments, config):
    """Odtwarza wszystkie bloki cech z konfiguracji zapisanego modelu."""
    table = features.extract_superpixel_features(image, segments, config=base_config(config))
    if config.get('vertical_scales'):
        table = add_vertical_columns(table, vertical_features(image, segments, config['vertical_scales']))
    return table
