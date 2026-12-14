"""Podgląd granic CMP i ręczne zatwierdzanie obszaru ocenianego w treningu."""

import json

import cv2
import numpy as np
import pandas as pd

from .feature_cache import temporary_output


def padding_candidates(rgb):
    """Numeruje jednolite pola o kolorze częstym na brzegu. Zero oznacza resztę obrazu."""
    h, w = rgb.shape[:2]
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    gray = border.max(axis=1) - border.min(axis=1) <= 2
    counts = np.bincount(border[gray, 0], minlength=256)
    labels = np.zeros((h, w), dtype=np.int32)
    number = 0
    for level in np.argsort(-counts, kind='stable'):
        if counts[level] < .04 * len(border):
            break
        low, high = max(0, int(level) - 2), min(255, int(level) + 2)
        flat = cv2.inRange(rgb, (low,) * 3, (high,) * 3)
        n, parts, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=8)
        for component in range(1, n):
            x, y, width, height, area = stats[component]
            touches = x == 0 or y == 0 or x + width == w or y + height == h
            if touches and area >= .001 * h * w:
                region = parts[y:y+height, x:x+width] == component
                view = labels[y:y+height, x:x+width]
                if not view[region].any():
                    number += 1
                    view[region] = number
    return labels


def review_path(folder, sample):
    return (folder / sample['image_key']).with_suffix('.npz')


def save_review(folder, sample, candidates, selected, flags, note):
    """Zapisuje decyzję i dokładną maskę valid_pixels w jednym osobnym pliku."""
    ids = sorted(map(int, selected))
    if any(i < 1 or i > candidates.max() for i in ids):
        raise ValueError('Wybrany numer pola nie występuje na zdjęciu.')
    valid = ~np.isin(candidates, ids)
    record = dict(image_key=sample['image_key'], image_sha256=sample['image_sha256'],
                  mask_sha256=sample['mask_sha256'], selected=ids, flags=list(flags), note=note)
    with temporary_output(review_path(folder, sample)) as tmp, tmp.open('wb') as file:
        np.savez_compressed(file, valid_pixels=valid, record=json.dumps(record, ensure_ascii=False))


def read_review(folder, sample):
    path = review_path(folder, sample)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as saved:
        record = json.loads(saved['record'].item())
        if any(record[key] != sample[key] for key in ('image_key', 'image_sha256', 'mask_sha256')):
            raise ValueError('Zdjęcie lub maska zmieniły się od zapisania decyzji.')
        return record, saved['valid_pixels']


def valid_region_targets(segments, gt, valid, n_classes):
    """Przelicza label i purity z zatwierdzonych pikseli, pomija puste regiony."""
    if not (segments.shape == gt.shape == valid.shape) or valid.dtype != np.bool_:
        raise ValueError('Maska bool valid_pixels, mapa SLIC i GT muszą mieć ten sam rozmiar.')
    ids = segments[valid].astype(np.int64)
    labels = gt[valid].astype(np.int64) - 1
    if labels.size and (labels.min() < 0 or labels.max() >= n_classes):
        raise ValueError('Etykiety GT muszą mieć numery od 1 do liczby klas.')
    counts = np.bincount(ids * n_classes + labels, minlength=(int(segments.max()) + 1) * n_classes)
    counts = counts.reshape(-1, n_classes)
    keep = np.flatnonzero(counts.any(axis=1))
    votes = counts[keep]
    size = votes.sum(axis=1)
    return pd.DataFrame(dict(region_id=keep, valid_pixels=size, label=votes.argmax(axis=1) + 1,
                             purity=votes.max(axis=1) / size))
