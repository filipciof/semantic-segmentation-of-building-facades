"""Cechy superpikseli obliczane z oryginalnego obrazu RGB."""

from functools import lru_cache

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_laplace, uniform_filter
from scipy.sparse import csr_matrix
from skimage.color import rgb2lab
from skimage.feature import local_binary_pattern
from skimage.filters import gabor_kernel, sobel, sobel_h, sobel_v
from tqdm.auto import tqdm

from .cache import load_json, save_json
from .data import read_features, read_image, sample_path


@lru_cache(maxsize=8)
def gabor_kernels(wavelengths, angles):
    """Przygotowuje jądra raz dla danej konfiguracji."""
    kernels = {}
    for wavelength in wavelengths:
        for angle in angles:
            kernel = gabor_kernel(1 / wavelength, theta=np.deg2rad(angle), dtype=np.complex64)
            kernels[wavelength, angle] = (
                np.ascontiguousarray(kernel.real), np.ascontiguousarray(kernel.imag)
            )
    return kernels


def directional_sobel_maps(lightness, sigma):
    """Zwraca mapy bezwzględnych gradientów X i Y."""
    smooth = gaussian_filter(lightness, sigma=sigma)
    yield 'sobel_x', np.abs(sobel_v(smooth))
    yield 'sobel_y', np.abs(sobel_h(smooth))


def filter_responses(lab, n_regions, blocks, config):
    """Udostępnia po jednej mapie odpowiedzi filtra."""
    lightness = lab[:, :, 0]
    typical_size = np.sqrt(lightness.size / n_regions)

    if 'contrast' in blocks:
        for channel, channel_name in zip(np.moveaxis(lab, -1, 0), ('l', 'a', 'b')):
            for scale in config['contrast_scales']:
                smooth = gaussian_filter(channel, sigma=scale * typical_size)
                yield f'contrast_{channel_name}_s{scale}', channel - smooth

    if 'directional_sobel' in blocks:
        for sigma in config['edge_sigmas']:
            for axis, response in directional_sobel_maps(lightness, sigma):
                yield f'{axis}_sigma{sigma}', response

    if 'local_std' in blocks:
        squared = lightness ** 2
        for window in config['local_std_windows']:
            mean = uniform_filter(lightness, size=window)
            variance = uniform_filter(squared, size=window) - mean ** 2
            yield f'local_std_w{window}', np.sqrt(np.maximum(variance, 0))

    if 'log' in blocks:
        for sigma in config['edge_sigmas']:
            yield f'log_sigma{sigma}', gaussian_laplace(lightness, sigma=sigma)

    if 'gabor' in blocks:
        kernels = gabor_kernels(tuple(config['gabor_wavelengths']), tuple(config['gabor_angles']))
        for (wavelength, angle), (real_kernel, imag_kernel) in kernels.items():
            real = cv2.filter2D(lightness, -1, real_kernel, borderType=cv2.BORDER_REFLECT)
            imag = cv2.filter2D(lightness, -1, imag_kernel, borderType=cv2.BORDER_REFLECT)
            yield f'gabor_w{wavelength}_a{angle}', np.hypot(real, imag)


def context_strip_windows(image_shape, bounds, config):
    """Wyznacza przycięte do obrazu prostokąty pod regionami i po ich bokach."""
    height, width = image_shape
    left, top, right, bottom = bounds
    typical_size = np.sqrt(height * width / len(left))
    span = max(1, round(config['context_strip_span'] * typical_size))
    depth = max(1, round(config['context_strip_depth'] * typical_size))

    x_start = (left + right - span) // 2
    y_start = (top + bottom - span) // 2
    windows = {
        'down': (x_start, bottom, x_start + span, bottom + depth),
        'left': (left - depth, y_start, left, y_start + span),
        'right': (right, y_start, right + depth, y_start + span),
    }
    return {
        direction: (x0.clip(0, width), y0.clip(0, height), x1.clip(0, width), y1.clip(0, height))
        for direction, (x0, y0, x1, y1) in windows.items()
    }


def context_strip_means(response, windows, name):
    """Liczy średnie w prostokątach z jednej mapy odpowiedzi."""
    integral = cv2.integral(response, sdepth=cv2.CV_64F)
    features = {}
    for direction, (x0, y0, x1, y1) in windows.items():
        area = (x1 - x0) * (y1 - y0)
        total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        features[f'context_{direction}_{name}_mean'] = np.divide(
            total, area, out=np.full(area.size, np.nan), where=area > 0
        )
    return features


def region_shape_features(rows, cols, region_indices, pixel_counts, center_x, center_y):
    """Opisuje wydłużenie i orientację na podstawie współrzędnych pikseli regionu."""
    dx = cols - center_x[region_indices]
    dy = rows - center_y[region_indices]
    var_x = np.bincount(region_indices, weights=dx ** 2) / pixel_counts
    var_y = np.bincount(region_indices, weights=dy ** 2) / pixel_counts
    cov_xy = np.bincount(region_indices, weights=dx * dy) / pixel_counts

    eigen_gap = np.hypot(var_x - var_y, 2 * cov_xy)
    total_variance = var_x + var_y
    elongation = np.divide(
        eigen_gap, total_variance, out=np.zeros_like(eigen_gap), where=total_variance > 0
    )
    verticality = np.divide(
        var_y - var_x, eigen_gap, out=np.zeros_like(eigen_gap), where=eigen_gap > 0
    )
    return {'region_elongation': elongation, 'region_verticality': verticality}


def directional_edges(source, target, center_x, center_y):
    """Grupuje skierowane krawędzie według położenia środka sąsiada."""
    dx = center_x[target] - center_x[source]
    dy = center_y[target] - center_y[source]
    horizontal = np.abs(dx) >= np.abs(dy)
    return (
        ('left', horizontal & (dx < 0)),
        ('right', horizontal & (dx > 0)),
        ('up', ~horizontal & (dy < 0)),
        ('down', ~horizontal & (dy > 0)),
    )


def neighbor_features(
    regions, center_x, center_y, values, edge_map, *, weight_by_boundary=False, second_sobel=False
):
    """Liczy kontrasty i siłę granic na grafie regionów."""
    n_regions = len(center_x)
    contacts = []
    strengths = []
    for first, second, edge_first, edge_second in (
        (regions[:, :-1], regions[:, 1:], edge_map[:, :-1], edge_map[:, 1:]),
        (regions[:-1], regions[1:], edge_map[:-1], edge_map[1:]),
    ):
        boundary = first != second
        a, b = first[boundary], second[boundary]
        contacts.append(np.minimum(a, b) * n_regions + np.maximum(a, b))
        strengths.append((edge_first[boundary] + edge_second[boundary]) / 2)

    edge_ids, contact_index, contact_counts = np.unique(
        np.concatenate(contacts), return_inverse=True, return_counts=True
    )
    boundary_mean = np.bincount(contact_index, weights=np.concatenate(strengths)) / contact_counts
    a, b = np.divmod(edge_ids, n_regions)
    source = np.concatenate((a, b))
    target = np.concatenate((b, a))
    boundary_mean = np.tile(boundary_mean, 2)
    contact_weights = np.tile(contact_counts, 2) if weight_by_boundary else np.ones(source.size)

    features = {}
    for direction, selected in directional_edges(source, target, center_x, center_y):
        src, dst = source[selected], target[selected]
        weights = contact_weights[selected]
        count = np.bincount(src, weights=weights, minlength=n_regions)
        for name, region_values in values.items():
            total = np.bincount(src, weights=region_values[dst] * weights, minlength=n_regions)
            average = np.divide(total, count, out=np.full(n_regions, np.nan), where=count > 0)
            features[f'{name}_{direction}'] = region_values - average

        total = np.bincount(src, weights=boundary_mean[selected] * weights, minlength=n_regions)
        features[f'neighbor_boundary_{direction}'] = np.divide(
            total, count, out=np.full(n_regions, np.nan), where=count > 0
        )

    adjacency = csr_matrix(
        (np.ones(source.size, dtype=np.int32), (source, target)), shape=(n_regions, n_regions)
    )
    second = adjacency @ adjacency
    second.setdiag(0)
    second = second - second.multiply(adjacency)
    second.eliminate_zeros()
    source, target = second.nonzero()

    second_values = {'l': values['contrast_neighbor']}
    if second_sobel:
        second_values['sobel_x'] = values['contrast_neighbor_sobel_x']
        second_values['sobel_y'] = values['contrast_neighbor_sobel_y']
    for direction, selected in directional_edges(source, target, center_x, center_y):
        src, dst = source[selected], target[selected]
        count = np.bincount(src, minlength=n_regions)
        for name, region_values in second_values.items():
            total = np.bincount(src, weights=region_values[dst], minlength=n_regions)
            average = np.divide(total, count, out=np.full(n_regions, np.nan), where=count > 0)
            features[f'contrast_neighbor_2hop_{name}_{direction}'] = region_values - average

    return features


def region_mean_std(values, region_indices, pixel_counts):
    """Liczy średnią i odchylenie standardowe w każdym regionie."""
    values = values.ravel()
    sums = np.bincount(region_indices, weights=values)
    squared_sums = np.bincount(region_indices, weights=np.square(values, dtype=np.float64))
    mean = sums / pixel_counts
    variance = squared_sums / pixel_counts - mean ** 2
    return mean, np.sqrt(np.maximum(variance, 0))


def _strip_mean(integral, x0, x1, y0, y1):
    """Średnia kanałów w prostokącie przyciętym do obrazu."""
    h, w = np.array(integral.shape[:2]) - 1
    x0, x1 = x0.clip(0, w), x1.clip(0, w)
    y0, y1 = y0.clip(0, h), y1.clip(0, h)
    area = ((x1 - x0) * (y1 - y0))[:, None]
    total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    return np.divide(total, area, out=np.full_like(total, np.nan), where=area > 0)


def vertical_features(lab, region, counts, center_x, top, bottom, scales):
    """16 cech porównujących region z pasami powyżej i poniżej."""
    # Cechy pionowe z 03 używają jasności L w skali 0–1.
    edge = np.abs(sobel_v(gaussian_filter(lab[:, :, 0] / 100, sigma=1)))
    center_x = np.rint(center_x).astype(int)
    channels = np.dstack((lab, edge))
    integral = cv2.integral(channels, sdepth=cv2.CV_64F)
    region_mean = np.column_stack([
        np.bincount(region, weights=channel.ravel()) / counts
        for channel in np.moveaxis(channels, -1, 0)
    ])

    unit = np.sqrt(region.size / len(counts))
    width = max(1, round(1.5 * unit))
    x0 = center_x - width // 2
    x1 = x0 + width
    result = {}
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
                out=np.full(len(counts), np.nan), where=valid_sides > 0,
            )
            result[f'{prefix}_edge_mean'] = middle[:, 3]
            result[f'{prefix}_region_edge_difference'] = np.abs(middle[:, 3] - region_mean[:, 3])
    return result


def extract_image_features(image, segments, config):
    """Wyznacza cechy w kolejności regionów SLIC, bez użycia maski GT."""
    blocks = config['blocks']
    scales = config['vertical_scales']
    neighbor_sigma = config['neighbor_sobel_sigma']
    if image.shape[:2] != segments.shape:
        raise ValueError('Obraz i mapa superpikseli muszą mieć te same wymiary.')

    height, width = segments.shape
    region_indices = segments.ravel().astype(np.intp, copy=False)
    pixel_counts = np.bincount(region_indices)
    if (pixel_counts == 0).any():
        raise ValueError('Numery regionów SLIC powinny być kolejne od zera.')
    region_ids = np.arange(len(pixel_counts), dtype=np.int32)
    lab = rgb2lab(image).astype(np.float32)

    features = {'region_id': region_ids}
    if scales or any(block in blocks for block in ('geometry', 'region_shape', 'neighbors', 'context_strips')):
        rows, cols = np.divmod(np.arange(segments.size), width)
        center_x = np.bincount(region_indices, weights=cols) / pixel_counts
        center_y = np.bincount(region_indices, weights=rows) / pixel_counts

    if 'lab_stats' in blocks:
        for channel, name in enumerate(('lab_l', 'lab_a', 'lab_b')):
            mean, std = region_mean_std(lab[:, :, channel], region_indices, pixel_counts)
            features[f'{name}_mean'] = mean
            features[f'{name}_std'] = std

    if 'geometry' in blocks:
        features['center_x'] = (center_x + 0.5) / width
        features['center_y'] = (center_y + 0.5) / height
        features['relative_area'] = pixel_counts / segments.size

    if 'sobel' in blocks or 'neighbors' in blocks:
        edges = sobel(lab[:, :, 0] / 100)

    if 'sobel' in blocks:
        features['sobel_mean'], features['sobel_std'] = region_mean_std(
            edges, region_indices, pixel_counts
        )

    if scales or 'geometry' in blocks or 'context_strips' in blocks:
        left = np.full(len(region_ids), width)
        right = np.zeros(len(region_ids), dtype=int)
        top = np.full(len(region_ids), height)
        bottom = np.zeros(len(region_ids), dtype=int)
        np.minimum.at(left, region_indices, cols)
        np.maximum.at(right, region_indices, cols)
        np.minimum.at(top, region_indices, rows)
        np.maximum.at(bottom, region_indices, rows)
    if 'geometry' in blocks:
        features['bbox_aspect'] = (right - left + 1) / (bottom - top + 1)

    if 'region_shape' in blocks:
        features.update(region_shape_features(
            rows, cols, region_indices, pixel_counts, center_x, center_y
        ))

    strip_windows = {}
    strip_features = {}
    if 'context_strips' in blocks:
        strip_windows = context_strip_windows(segments.shape, (left, top, right + 1, bottom + 1), config)
        strip_features.update(context_strip_means(lab[:, :, 0], strip_windows, 'l'))

    sobel_names = {f'{axis}_sigma{neighbor_sigma}': axis for axis in ('sobel_x', 'sobel_y')}
    neighbor_sobel_means = {}
    for name, response in filter_responses(lab, pixel_counts.size, blocks, config):
        mean, std = region_mean_std(response, region_indices, pixel_counts)
        if name.startswith('log_'):
            features[f'{name}_mean'] = mean
            abs_sum = np.bincount(region_indices, weights=np.abs(response).ravel())
            features[f'{name}_abs_mean'] = abs_sum / pixel_counts
        else:
            features[f'{name}_mean'] = mean
            features[f'{name}_std'] = std

        if name in sobel_names:
            axis = sobel_names[name]
            neighbor_sobel_means[axis] = mean
            if strip_windows:
                strip_features.update(context_strip_means(response, strip_windows, axis))

    # Bloki kontekstu korzystają z Sobela również przy wyłączonym directional_sobel.
    if (strip_windows or 'neighbors' in blocks) and not neighbor_sobel_means:
        for axis, response in directional_sobel_maps(lab[:, :, 0], neighbor_sigma):
            if strip_windows:
                strip_features.update(context_strip_means(response, strip_windows, axis))
            if 'neighbors' in blocks:
                sums = np.bincount(region_indices, weights=response.ravel())
                neighbor_sobel_means[axis] = sums / pixel_counts

    if 'lbp' in blocks:
        lightness_uint8 = np.rint(lab[:, :, 0].clip(0, 100) * (255 / 100)).astype(np.uint8)
        for radius in config['lbp_radii']:
            pattern = local_binary_pattern(lightness_uint8, 8, radius, method='uniform')
            bins = pattern.ravel().astype(np.int64)
            counts = np.bincount(region_indices * 10 + bins, minlength=len(region_ids) * 10)
            histogram = counts.reshape(-1, 10) / pixel_counts[:, None]
            for bin_index in range(10):
                features[f'lbp_r{radius}_bin{bin_index}'] = histogram[:, bin_index]

    if 'neighbors' in blocks:
        neighbor_values = {}
        for channel, suffix in enumerate(('l', 'a', 'b')):
            mean = features.get(f'lab_{suffix}_mean')
            if mean is None:
                sums = np.bincount(region_indices, weights=lab[:, :, channel].ravel())
                mean = sums / pixel_counts
            name = 'contrast_neighbor' if suffix == 'l' else f'contrast_neighbor_{suffix}'
            neighbor_values[name] = mean

        for axis, mean in neighbor_sobel_means.items():
            neighbor_values[f'contrast_neighbor_{axis}'] = mean

        features.update(neighbor_features(
            region_indices.reshape(segments.shape), center_x, center_y, neighbor_values, edges,
            weight_by_boundary='neighbor_boundary_weights' in blocks,
            second_sobel='neighbor_sobel_2hop' in blocks,
        ))

    features.update(strip_features)
    if scales:
        features.update(vertical_features(
            lab, region_indices, pixel_counts, center_x, top, bottom + 1, scales
        ))

    for name, values in features.items():
        if values.dtype.kind == 'f':
            features[name] = values.astype(np.float32, copy=False)
    return pd.DataFrame(features)


def _feature_table(root, segment_path, sample, config):
    with np.load(segment_path) as saved:
        segments = saved['segments']
    return sample, extract_image_features(read_image(root, sample), segments, config)


def _check_columns(cache, table):
    """Zapisuje kolejność wejść do modelu bez metadanych i etykiet."""
    path = 'features/base_columns.json'
    columns = table.columns.drop('region_id').tolist()
    if cache.ready('features', path):
        if load_json(cache.read('features', path)) != columns:
            raise ValueError('Niezgodna kolejność kolumn cech bazowych.')
    else:
        with cache.output('features', path) as tmp:
            save_json(tmp, columns)


def prepare_features(root, cache, split, samples, config, n_jobs=1):
    """Zapisuje jedną tabelę na zdjęcie. Pomija aktualne tabele."""
    jobs = []
    for sample in samples:
        path = sample_path('features/base', split, sample, '.joblib')
        if not cache.ready('features', path):
            seg = cache.read('segments', sample_path('segments', split, sample))
            jobs.append(delayed(_feature_table)(root, seg, sample, config['features']))

    if not jobs:
        if samples and not cache.ready('features', 'features/base_columns.json'):
            _check_columns(cache, read_features(cache, split, samples[0]))
        return 0
    results = Parallel(n_jobs=n_jobs, prefer='threads', return_as='generator_unordered')(jobs)
    for sample, table in tqdm(results, total=len(jobs), desc=f'Cechy · {split}', unit='zdj.'):
        _check_columns(cache, table)
        with cache.output('features', sample_path('features/base', split, sample, '.joblib')) as tmp:
            joblib.dump(table, tmp, compress=1)
    return len(jobs)
