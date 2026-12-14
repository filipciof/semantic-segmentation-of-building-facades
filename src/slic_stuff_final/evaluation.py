"""Metryki pikselowe, ocena Oracle i purity superpikseli treningowych."""

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .cache import load_json, save_json
from .data import read_counts, read_prediction, region_targets, sample_path


FINAL_MATRICES = 'results/confusion_matrices/final.npz'
FINAL_SCORES = 'results/metrics/summary.csv'
FINAL_IOU = 'results/metrics/iou_per_class.csv'


def pixel_confusion(labels, counts):
    """Wiersze odpowiadają klasom GT, kolumny klasom przewidzianym (1–8)."""
    labels = np.asarray(labels, dtype=np.intp).ravel()
    n_classes = counts.shape[1]
    if len(labels) != len(counts) or labels.min() < 1 or labels.max() > n_classes:
        raise ValueError('Sprawdź liczbę i zakres przewidzianych etykiet.')
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix.T, labels - 1, counts)
    return matrix


def class_iou(matrix):
    """Pomija klasę, której nie ma ani w GT, ani w predykcji."""
    correct = matrix.diagonal()
    union = matrix.sum(0) + matrix.sum(1) - correct
    return np.divide(correct, union, out=np.full(len(correct), np.nan), where=union > 0)


def pixel_scores(matrix, minority):
    """Wartości w zakresie 0–1 dla macierzy zsumowanej po zdjęciach."""
    iou = class_iou(matrix)
    minority = np.asarray(minority, dtype=bool)

    def mean(values):
        return float(np.nanmean(values)) if np.isfinite(values).any() else None

    return {
        'pixel_accuracy': float(matrix.trace() / matrix.sum()),
        'miou': mean(iou),
        'miou_minority': mean(iou[minority]),
        'miou_majority': mean(iou[~minority]),
    }


def purity_stats(purity, area, thresholds):
    """Podsumowuje regiony, z których każdy ma jeden głos, oraz średnią ważoną polem."""
    low, high = thresholds
    result = {'regions': len(purity)}
    if len(purity):
        result.update(
            mean=float(purity.mean()), median=float(np.median(purity)),
            weighted=float(np.average(purity, weights=area)),
            below_low=float((purity < low).mean()), above_high=float((purity > high).mean()),
            pure=float((purity == 1).mean()),
        )
    return result


def evaluate_slic(cache, train, folds, config):
    """Liczy purity i udziały klas na train, a Oracle tylko na wybranej próbie."""
    folder = 'results/oracle'
    summary_path = f'{folder}/summary.json'
    matrices_path = f'{folder}/matrices.npz'
    purity_path = f'{folder}/train_purity.npz'
    if all(cache.ready('oracle', p) for p in (summary_path, matrices_path, purity_path)):
        return load_json(cache.read('oracle', summary_path))

    names = config['data']['classes']
    settings = config['evaluation']
    thresholds = settings['purity_thresholds']
    if folds['image_key'].tolist() != [s['image_key'] for s in train]:
        raise ValueError('Lista zdjęć train różni się od kolejności w folds.csv.')
    selected = folds['oracle'].to_numpy(dtype=bool)
    pixels = np.zeros(len(names), dtype=np.int64)
    matrices, areas, labels, purities = [], [], [], []
    for i, sample in enumerate(tqdm(train, desc='Purity i Oracle · train', unit='zdj.')):
        counts = read_counts(cache, 'train', sample)
        label, purity = region_targets(counts)
        pixels += counts.sum(axis=0)
        areas.append(counts.sum(axis=1))
        labels.append(label.astype(np.uint8))
        purities.append(purity)
        if selected[i]:
            matrices.append(pixel_confusion(label, counts))

    minority = pixels / pixels.sum() < settings['minority_threshold']
    matrices = np.stack(matrices)
    total = matrices.sum(axis=0)
    area = np.concatenate(areas)
    label = np.concatenate(labels)
    purity = np.concatenate(purities)
    by_class = {}
    for k, name in enumerate(names, 1):
        keep = label == k
        by_class[name] = purity_stats(purity[keep], area[keep], thresholds)

    summary = {
        'classes': names, 'train_pixels': pixels.tolist(), 'minority': minority.tolist(),
        'oracle_images': len(matrices), 'oracle_confusion': total.tolist(),
        'oracle_scores': pixel_scores(total, minority),
        'purity_thresholds': thresholds, 'purity': purity_stats(purity, area, thresholds),
        'purity_by_class': by_class,
    }
    with cache.output('oracle', matrices_path) as tmp:
        np.savez_compressed(tmp, matrices=matrices, image_index=np.flatnonzero(selected),
                            image_keys=folds.loc[selected, 'image_key'].to_numpy(dtype=str))
    # Regiony zdjęcia i są w przedziale offsets[i] do offsets[i+1] (bez końca).
    offsets = np.cumsum([0] + [len(values) for values in areas])
    with cache.output('oracle', purity_path) as tmp:
        np.savez_compressed(tmp, label=label, purity=purity, area=area, offsets=offsets)
    with cache.output('oracle', summary_path) as tmp:
        save_json(tmp, summary)
    return summary


def load_final_scores(cache):
    """Wczytuje metryki w skali 0–1, gotowe do prezentacji bez ponownej ewaluacji."""
    scores = pd.read_csv(cache.read('metrics', FINAL_SCORES), index_col='split', float_precision='round_trip')
    iou = pd.read_csv(cache.read('metrics', FINAL_IOU), index_col='class', float_precision='round_trip')
    return scores, iou


def evaluate_final(cache, splits, config, minority):
    """Sumuje piksele po zdjęciach. Grupy klas pozostają takie jak w analizie train."""
    outputs = [FINAL_MATRICES, FINAL_SCORES, FINAL_IOU]
    latest = max(cache.read('predictions', sample_path('predictions', split, s)).stat().st_mtime_ns
                 for split, samples in splits.items() for s in samples)
    if all(cache.ready('metrics', p) and (cache.folder / p).stat().st_mtime_ns >= latest for p in outputs):
        return load_final_scores(cache)

    classes = config['data']['classes']
    matrices = {'class_names': classes, 'minority': minority}
    scores, iou = {}, {}
    for split, samples in splits.items():
        by_image = []
        for sample in tqdm(samples, desc=f'Ocena pikselowa · {split}', unit='zdj.'):
            labels = read_prediction(cache, split, sample, region_labels=True)
            by_image.append(pixel_confusion(labels, read_counts(cache, split, sample)))
        by_image = np.stack(by_image)
        if split == 'val':
            with np.load(cache.read('postprocessing', 'results/confusion_matrices/postprocessing_val.npz')) as cv:
                if not np.array_equal(by_image, cv['corrected']):
                    raise ValueError('Maski walidacyjne nie odtwarzają wyników z sekcji 8.')

        total = by_image.sum(axis=0)
        matrices[split] = total
        matrices[f'{split}_by_image'] = by_image
        matrices[f'{split}_keys'] = [s['image_key'] for s in samples]
        scores[split] = pixel_scores(total, minority)
        iou[split] = class_iou(total)

    with cache.output('metrics', FINAL_MATRICES) as tmp:
        np.savez_compressed(tmp, **matrices)
    with cache.output('metrics', FINAL_SCORES) as tmp:
        pd.DataFrame.from_dict(scores, orient='index').to_csv(tmp, index_label='split')
    with cache.output('metrics', FINAL_IOU) as tmp:
        pd.DataFrame(iou, index=classes).to_csv(tmp, index_label='class')
    return load_final_scores(cache)
