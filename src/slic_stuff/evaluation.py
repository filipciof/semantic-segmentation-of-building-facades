"""Ocena na pikselach i wizualizacja predykcji CatBoosta."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .feature_cache import read_class_counts, read_image, read_mask, read_segments, read_table
from .segmentation import make_mask_palette


def class_iou(confusion):
    """Liczy IoU dla klas obecnych w GT lub predykcji."""
    intersection = confusion.diagonal()
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - intersection
    present = union > 0

    iou = np.full(len(confusion), np.nan)
    iou[present] = intersection[present] / union[present]
    return iou


def _pixel_labels(ids, labels, segments):
    class_by_region = np.zeros(int(ids.max()) + 1, dtype=np.uint8)
    class_by_region[ids] = labels
    return class_by_region[segments]


def predict_mask(model, features, segments):
    """Przypisuje pikselom klasę przewidzianą dla ich region_id."""
    labels = model.predict(features[model.feature_names_]).ravel()
    return _pixel_labels(features['region_id'].to_numpy(), labels, segments)


def evaluate_split(root, cache, run, split, model, preview_indices=(), features=None):
    """Sumuje piksele klas GT z regionów. Mapy SLIC wczytuje dla podglądów."""
    n_classes = len(run['class_names'])
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    previews = {}
    samples = run['splits'][split]
    columns = ['region_id', *model.feature_names_]
    if features is not None:
        rows = features.groupby('image_index', sort=False).indices
    for index, sample in enumerate(tqdm(samples, desc=f'Ocena · {split}', unit='zdj.')):
        if features is None:
            table = read_table(cache, run, split, index, columns)
        else:
            table = features.iloc[rows.get(index, [])]
        ids = table['region_id'].to_numpy()
        counts = read_class_counts(root, cache, sample, n_classes)
        if features is not None and not np.array_equal(np.sort(ids), np.flatnonzero(counts.any(axis=1))):
            raise ValueError(f"Do oceny użyj wszystkich regionów zdjęcia {sample['image_key']}.")
        labels = model.predict(table[model.feature_names_]).ravel().astype(np.intp)
        # Kolumna przewidzianej klasy dostaje wszystkie piksele GT danego regionu.
        np.add.at(confusion.T, labels - 1, counts[ids])
        if index in preview_indices:
            previews[index] = _pixel_labels(ids, labels, read_segments(cache, sample))
    return confusion, previews


def segmentation_scores(split_name, confusion, class_names):
    """Wyświetla mIoU i pixel accuracy oraz zwraca IoU klas."""
    iou = class_iou(confusion)
    accuracy = confusion.trace() / confusion.sum()
    print(f'{split_name} · mIoU: {np.nanmean(iou):.2%} · pixel accuracy: {accuracy:.2%}')
    return pd.DataFrame({'IoU [%]': (100 * iou).round(2)}, index=pd.Index(class_names, name='Klasa'))


def plot_confusion_matrix(confusion, split_name, class_names):
    """Pokazuje procent pikseli w każdej klasie GT."""
    totals = confusion.sum(axis=1, keepdims=True)
    percentages = np.divide(
        100.0 * confusion, totals, out=np.zeros_like(confusion, dtype=float), where=totals > 0
    )

    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    heatmap = ax.imshow(percentages, cmap='Blues', vmin=0, vmax=100)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=35, ha='right')
    ax.set_yticks(ticks, class_names)
    ax.set_xlabel('Klasa przewidziana')
    ax.set_ylabel('Klasa GT')
    ax.set_title(f'Macierz pomyłek · {split_name}', loc='left')
    fig.colorbar(heatmap, ax=ax, label='Piksele danej klasy GT [%]', shrink=0.8)

    for (row, col), value in np.ndenumerate(percentages):
        label = f'{value:.1f}' if totals[row, 0] else '–'
        color = 'white' if value >= 60 else '#243549'
        ax.text(col, row, label, ha='center', va='center', color=color, fontsize=9)

    plt.show()


def plot_segmentation_predictions(root, run, split_name, predictions):
    """Pokazuje obraz RGB, maskę GT i predykcję dla wybranych zdjęć."""
    if not predictions:
        print(f'Brak predykcji do wyświetlenia dla {split_name}.')
        return

    split = run['splits'][split_name]
    class_names = run['class_names']
    cmap, norm = make_mask_palette(len(class_names))
    fig, axes = plt.subplots(
        len(predictions), 3, figsize=(12, 3.2 * len(predictions)),
        squeeze=False, layout='constrained',
    )

    for (index, prediction), (image_ax, gt_ax, pred_ax) in zip(predictions.items(), axes):
        image_ax.imshow(read_image(root, split[index]))
        image_ax.set_title(f"Obraz {split_name}[{index}] · ID {split[index]['image_key']}", loc='left')
        gt_ax.imshow(read_mask(root, split[index]), cmap=cmap, norm=norm, interpolation='nearest')
        prediction_plot = pred_ax.imshow(prediction, cmap=cmap, norm=norm, interpolation='nearest')

        for ax in (image_ax, gt_ax, pred_ax):
            ax.axis('off')

    axes[0, 1].set_title('Maska GT', loc='left')
    axes[0, 2].set_title('Predykcja CatBoosta', loc='left')
    colorbar = fig.colorbar(prediction_plot, ax=axes[:, 1:], shrink=0.8)
    colorbar.set_ticks(np.arange(1, len(class_names) + 1), labels=class_names)
    colorbar.outline.set_visible(False)
    plt.show()
