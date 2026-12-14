"""Segmentacja zdjęć CMP i niezależne zliczanie pikseli GT w regionach."""

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2lab
from skimage.filters import sobel
from skimage.segmentation import slic
from tqdm.auto import tqdm

from .data import read_image, read_mask, sample_path


def prepare_slic_input(image, config):
    """Łączy przefiltrowane Lab i krawędzie w cztery kanały dla SLIC."""
    if config['variant'] != 'Lab + bilateral + Sobel':
        raise ValueError('Finalny wariant SLIC wymaga Lab + bilateral + Sobel.')
    lab = rgb2lab(image).astype(np.float32)
    if config['sqrt_lightness']:
        lab[:, :, 0] = 100 * np.sqrt(lab[:, :, 0] / 100)
    smooth = cv2.bilateralFilter(lab, d=-1, sigmaColor=config['sigma_color'],
                                 sigmaSpace=config['sigma_space'])
    edge = sobel(smooth[:, :, 0] / 100)
    return np.dstack((smooth, 100 * config['sobel_weight'] * edge))


def segment_image(image, config):
    """Mapa regionów numerowanych od 0, bez zmiany rozdzielczości."""
    channels = prepare_slic_input(image, config)
    result = slic(channels, n_segments=config['n_segments'], compactness=config['compactness'],
                  convert2lab=False, start_label=0)
    return result.astype(np.int32)


def class_counts(segments, mask, n_classes):
    """Zlicza piksele bez sprowadzania całego regionu do jednej klasy."""
    if mask.shape != segments.shape or mask.min() < 1 or mask.max() > n_classes:
        raise ValueError('Sprawdź wymiary maski i jej etykiety.')
    pairs = segments.ravel().astype(np.int64) * n_classes + (mask.ravel() - 1)
    counts = np.bincount(pairs, minlength=(int(segments.max()) + 1) * n_classes)
    counts = counts.reshape(-1, n_classes)
    if (counts.sum(axis=1) == 0).any():
        raise ValueError('Numery regionów SLIC powinny być kolejne od zera.')
    return counts.astype(np.int32)


def _prepare_one(root, sample, existing_map, config):
    if existing_map is None:
        segments = segment_image(read_image(root, sample), config['slic'])
    else:
        with np.load(existing_map) as saved:
            segments = saved['segments']
    counts = class_counts(segments, read_mask(root, sample), len(config['data']['classes']))
    return sample, segments if existing_map is None else None, counts


def prepare_segments(root, cache, split, samples, config, n_jobs=1):
    """Uzupełnia brakujące pliki. Tylko główny wątek aktualizuje indeks cache."""
    jobs = []
    for sample in samples:
        path = sample_path('segments', split, sample)
        have_map = cache.ready('segments', path)
        have_targets = cache.ready('targets', sample_path('targets', split, sample))
        if not have_map or not have_targets:
            existing = cache.read('segments', path) if have_map else None
            jobs.append(delayed(_prepare_one)(root, sample, existing, config))

    if not jobs:
        return 0
    results = Parallel(n_jobs=n_jobs, prefer='threads', return_as='generator_unordered')(jobs)
    for sample, segments, counts in tqdm(results, total=len(jobs), desc=f'SLIC · {split}', unit='zdj.'):
        if segments is not None:
            with cache.output('segments', sample_path('segments', split, sample)) as tmp:
                np.savez_compressed(tmp, segments=segments)
        with cache.output('targets', sample_path('targets', split, sample)) as tmp:
            np.savez_compressed(tmp, counts=counts)
    return len(jobs)
