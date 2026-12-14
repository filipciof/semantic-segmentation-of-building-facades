"""Przygotowanie wejścia SLIC i ocena superpikseli."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from skimage.color import rgb2lab
from skimage.filters import sobel
from skimage.segmentation import mark_boundaries, slic

SOBEL_VARIANT = 'Lab + bilateral + Sobel'
DEFAULT_SLIC_CONFIG = {
    'variant': SOBEL_VARIANT, 'n_segments': 6000, 'compactness': 0.175,
    'sobel_weight': 1, 'sigma_color': 10, 'sigma_space': 3,
}


def prepare_slic_input(image, variant, sobel_weight, sigma_color=10, sigma_space=3):
    """Przygotowuje kanały wejściowe dla wybranego wariantu."""
    if variant == 'RGB':
        return image

    lab = rgb2lab(image).astype(np.float32)
    lab[:, :, 0] = 100 * np.sqrt(lab[:, :, 0] / 100)
    if variant == 'Lab':
        return lab

    lab_smooth = cv2.bilateralFilter(
        lab, d=-1, sigmaColor=sigma_color, sigmaSpace=sigma_space
    )
    if variant == 'Lab + bilateral':
        return lab_smooth

    if variant == SOBEL_VARIANT:
        edge = sobel(lab_smooth[:, :, 0] / 100)
        # Skala 100 pozwala zestawić amplitudę Sobela z kanałami Lab.
        return np.dstack((lab_smooth, 100 * sobel_weight * edge))

    raise ValueError(f'Nieznany wariant SLIC: {variant}')


def run_slic(slic_input, n_segments, compactness):
    """Zwraca mapę superpikseli z indeksami od zera."""
    return slic(
        slic_input,
        n_segments=n_segments,
        compactness=compactness,
        convert2lab=False,
        start_label=0,
    )


def segment_image(image, config):
    """Uruchamia wybraną konfigurację SLIC na obrazie RGB."""
    slic_input = prepare_slic_input(
        image, config['variant'], config['sobel_weight'], config['sigma_color'], config['sigma_space']
    )
    return run_slic(slic_input, config['n_segments'], config['compactness'])


def oracle_confusion(segments, gt, n_classes):
    """Liczy macierz pomyłek po przypisaniu regionom dominującej klasy GT."""
    regions = segments.ravel()
    n_regions = int(regions.max()) + 1

    # Wiersze to regiony, kolumny to klasy GT.
    votes = np.bincount(regions * n_classes + gt, minlength=n_regions * n_classes)
    votes = votes.reshape(n_regions, n_classes)
    region_classes = votes.argmax(axis=1)
    prediction = region_classes[regions]

    counts = np.bincount(gt * n_classes + prediction, minlength=n_classes ** 2)
    return counts.reshape(n_classes, n_classes), n_regions


def make_mask_palette(n_classes):
    """Tworzy paletę kolorów klas fasady."""
    colors = ['#CFD4D9', '#365C7D', '#C99E5F', '#925D6B', '#659B8C', '#81729B', '#B87555', '#718053']
    mask_cmap = ListedColormap(colors)
    mask_norm = BoundaryNorm(np.arange(0.5, n_classes + 1), mask_cmap.N)
    return mask_cmap, mask_norm


def plot_superpixels(image, mask, segments, class_names):
    """Pokazuje obraz i maskę GT z granicami superpikseli."""
    class_ids = np.arange(1, len(class_names) + 1)
    mask_cmap, mask_norm = make_mask_palette(len(class_names))
    mask_rgb = mask_cmap(mask_norm(mask))[..., :3]
    boundary_color = (1, 0.82, 0.2)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout='constrained')
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Obraz RGB', loc='left')
    axes[0, 1].imshow(mark_boundaries(image, segments, color=boundary_color))
    axes[0, 1].set_title('Granice superpikseli na RGB', loc='left')

    mask_plot = axes[1, 0].imshow(mask, cmap=mask_cmap, norm=mask_norm, interpolation='nearest')
    axes[1, 0].set_title('Maska GT', loc='left')
    axes[1, 1].imshow(mark_boundaries(mask_rgb, segments, color=boundary_color))
    axes[1, 1].set_title('Granice superpikseli na masce GT', loc='left')

    for ax in axes.flat:
        ax.axis('off')

    colorbar = fig.colorbar(mask_plot, ax=axes[1], shrink=0.8, pad=0.03)
    colorbar.set_ticks(class_ids, labels=class_names)
    colorbar.outline.set_visible(False)
    plt.show()
