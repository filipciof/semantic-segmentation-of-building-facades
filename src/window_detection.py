"""
Window candidate detection on facade images, plus evaluation and miss analysis.

A detector proposes candidate window boxes (min_row, min_col, max_row, max_col);
a later classifier is meant to decide window / not window for each box.

A detector is built from:
- a *stages function* img -> dict of binary images; "binary" is the final
  foreground the regions are taken from, other keys are intermediate steps
  (used by the miss analysis, e.g. "raw" = before cleanup),
- area limits: regions with area in [min_area, max_area] become boxes.

Regions are the connected components of "binary", unless the stages function
also returns "labels" (a label image, 0 = background), e.g. after splitting
merged regions with watershed; then those labels are used as they are.

New variants: write a new stages function and wrap it in Detector, e.g.
    Detector(partial(threshold_mode_stages, block_size=31), min_area=50, max_area=900)
"""

from dataclasses import dataclass
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skimage as ski
from scipy import ndimage as ndi
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from skimage.draw import line as draw_line
from skimage.feature import canny
from skimage.filters import threshold_local
from skimage.filters.rank import modal
from skimage.measure import label, regionprops
from skimage.morphology import dilation, footprint_rectangle, h_maxima
from skimage.segmentation import clear_border, watershed
from skimage.transform import probabilistic_hough_line

from src.dataloader import WINDOW_NEW as WINDOW

# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------


def labels_to_bboxes(labels, min_area=70, max_area=700):
    """Bounding boxes (min_row, min_col, max_row, max_col) of labelled regions with area in [min_area, max_area]."""
    return [
        region.bbox
        for region in regionprops(labels)
        if min_area <= region.area <= max_area
    ]


def regions_to_bboxes(binary, min_area=70, max_area=700):
    """Bounding boxes of the connected regions of a binary image with area in [min_area, max_area]."""
    return labels_to_bboxes(label(binary), min_area, max_area)


def stage_regions(stages):
    """Label image of a detector's regions: stages["labels"] if given, else connected components of stages["binary"]."""
    return stages["labels"] if "labels" in stages else label(stages["binary"])


def bboxes_to_mask(bboxes, shape):
    """Fill every box into one binary mask."""
    out = np.zeros(shape, dtype=bool)
    for min_row, min_col, max_row, max_col in bboxes:
        out[min_row:max_row, min_col:max_col] = True
    return out


def show_bboxes(ax, img, bboxes, color="red", fill_alpha=0.0, linewidth=1.5, **imshow_kwargs):
    """Draw boxes on top of an image; fill_alpha > 0 adds a transparent fill."""
    ax.imshow(img, **imshow_kwargs)
    for min_row, min_col, max_row, max_col in bboxes:
        ax.add_patch(Rectangle(
            (min_col, min_row), max_col - min_col, max_row - min_row,
            facecolor=to_rgba(color, fill_alpha), edgecolor=color, linewidth=linewidth,
        ))
    ax.axis("off")


def gt_window_bboxes(mask):
    """Bounding boxes of the GT windows (connected components of mask == WINDOW)."""
    return labels_to_bboxes(label(mask == WINDOW), min_area=0, max_area=np.inf)


@dataclass
class Detector:
    """Stages function + area filter. Calling it on an image returns the candidate boxes."""

    stages_fn: Callable[[np.ndarray], dict]
    min_area: int
    max_area: int

    def __call__(self, img):
        return labels_to_bboxes(stage_regions(self.stages_fn(img)), self.min_area, self.max_area)


# ---------------------------------------------------------------------------
# Running a 256x256 detector on original-size images
# ---------------------------------------------------------------------------


def resize_like_dataloader(img, size=256):
    """Resize an image exactly like src.dataloader does (PIL bilinear, stretched to size x size)."""
    return np.array(Image.fromarray(img).resize((size, size), resample=Image.Resampling.BILINEAR))


def scale_bboxes(bboxes, from_shape, to_shape):
    """Map boxes from an image of from_shape (H, W) to to_shape, rounding outwards."""
    sy, sx = to_shape[0] / from_shape[0], to_shape[1] / from_shape[1]
    return [
        (int(np.floor(r0 * sy)), int(np.floor(c0 * sx)),
         min(int(np.ceil(r1 * sy)), to_shape[0]), min(int(np.ceil(c1 * sx)), to_shape[1]))
        for r0, c0, r1, c1 in bboxes
    ]


@dataclass
class ResizedDetector:
    """Runs `detector` on the image resized to size x size (the resolution it was tuned at)
    and returns the boxes in the original image's coordinates."""
    detector: Callable
    size: int = 256

    def __call__(self, img):
        small = resize_like_dataloader(img, self.size)
        return scale_bboxes(self.detector(small), small.shape[:2], img.shape[:2])


# ---------------------------------------------------------------------------
# Approach 1: Hough transform
# ---------------------------------------------------------------------------


def hough_axis_aligned_lines(gray, sigma=1.5, threshold=5, line_length=5, line_gap=6, angle_tol_deg=2):
    """Canny edges + probabilistic Hough restricted to near-horizontal / near-vertical lines.

    skimage's theta is the angle of the line's normal: 0 = vertical line, +-90 deg = horizontal line.
    """
    edges = canny(gray, sigma=sigma)
    tol = np.deg2rad(np.linspace(-angle_tol_deg, angle_tol_deg, 2 * angle_tol_deg + 1))
    theta = np.concatenate([
        tol,                         # vertical lines
        np.pi / 2 + tol[tol < 0],    # horizontal lines (theta just below +90 deg)
        -np.pi / 2 + tol[tol >= 0],  # horizontal lines (theta just above -90 deg)
    ])
    lines = probabilistic_hough_line(
        edges, threshold=threshold, line_length=line_length,
        line_gap=line_gap, theta=theta, rng=0,
    )
    return edges, lines


def lines_to_mask(lines, shape, thickness=3):
    """Rasterise Hough segments ((x0, y0), (x1, y1)) into a binary mask, thickened to close small gaps."""
    mask = np.zeros(shape, dtype=bool)
    for (x0, y0), (x1, y1) in lines:
        rows, cols = draw_line(y0, x0, y1, x1)
        mask[rows, cols] = True
    return dilation(mask, footprint_rectangle((thickness, thickness)))


def hough_stages(img, thickness=3, **hough_kwargs):
    """Edges -> Hough lines -> line mask -> cells fully enclosed by lines ("binary")."""
    gray = ski.color.rgb2gray(img)
    edges, lines = hough_axis_aligned_lines(gray, **hough_kwargs)
    line_mask = lines_to_mask(lines, gray.shape, thickness=thickness)
    return {
        "edges": edges,
        "lines": line_mask,
        "binary": clear_border(~line_mask),  # areas not connected to the image border
    }


detect_windows_hough = Detector(hough_stages, min_area=20, max_area=700)


# ---------------------------------------------------------------------------
# Approach 2: Local threshold + mode filter
# ---------------------------------------------------------------------------


def threshold_dark(gray, block_size=21, offset=0.0):
    """Pixels darker than their local (Gaussian-weighted) mean by more than `offset`
    (windows are usually darker than the facade)."""
    return gray < threshold_local(gray, block_size=block_size, offset=offset)


def mode_filter(binary, size=5):
    """Majority vote over a size x size window; rank filters need uint8 input."""
    return modal(binary.astype(np.uint8), footprint_rectangle((size, size))).astype(bool)


def threshold_mode_stages(img, block_size=21, mode_size=5):
    """Local threshold ("raw") -> mode filter ("binary")."""
    gray = ski.color.rgb2gray(img)
    raw = threshold_dark(gray, block_size)
    return {"raw": raw, "binary": mode_filter(raw, mode_size)}


detect_windows_threshold_mode = Detector(threshold_mode_stages, min_area=70, max_area=700)


# ---------------------------------------------------------------------------
# Approach 3: Local threshold (offset) + mode filter + distance watershed
# Parameters from Experiment 1 in notebooks/matg/improve_threshold.ipynb
# ---------------------------------------------------------------------------


def watershed_split(binary, h=2):
    """Split touching blobs: watershed on the inverted distance transform, one marker per h-maximum.

    Blob centres are distance peaks; thin bridges are low "passes" between them, where the floods
    meet. A peak must stand at least h above its surroundings to become a marker, so the flat
    ridges of thin strips (distance ~1-2) don't get their own markers.
    Returns (distance, markers, labels).
    """
    distance = ndi.distance_transform_edt(binary)
    markers = label(h_maxima(distance, h))
    return distance, markers, watershed(-distance, markers, mask=binary)


def threshold_watershed_stages(img, block_size=15, offset=0.01, mode_size=3, h=2):
    """Offset local threshold ("raw") -> mode filter ("binary") -> distance watershed ("labels")."""
    gray = ski.color.rgb2gray(img)
    raw = threshold_dark(gray, block_size, offset)
    binary = mode_filter(raw, mode_size)
    distance, markers, labels = watershed_split(binary, h)
    return {
        "gray": gray, "raw": raw, "binary": binary,
        "distance": distance, "markers": markers, "labels": labels,
    }


detect_windows_watershed = Detector(threshold_watershed_stages, min_area=70, max_area=700)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

OBJECT_RECALL_THRESHOLDS = (0.5, 0.8)


def best_box_coverage(bboxes, gt_labels):
    """For each GT window (label 1..n in gt_labels): the largest share of its area covered by any single box."""
    n_windows = gt_labels.max()
    window_areas = np.bincount(gt_labels.ravel(), minlength=n_windows + 1)
    best = np.zeros(n_windows + 1)
    for min_row, min_col, max_row, max_col in bboxes:
        inside = np.bincount(gt_labels[min_row:max_row, min_col:max_col].ravel(), minlength=n_windows + 1)
        best = np.maximum(best, inside / np.maximum(window_areas, 1))
    return best[1:]  # drop background (label 0)


def image_metrics(bboxes, mask):
    """All metrics' raw counts for one image."""
    gt = mask == WINDOW
    pred = bboxes_to_mask(bboxes, gt.shape)
    gt_labels = label(gt)
    coverage = best_box_coverage(bboxes, gt_labels)

    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    row = {
        "iou": inter / union if union > 0 else np.nan,
        "inter": inter,
        "union": union,
        "gt_area": gt.sum(),
        "pred_area": pred.sum(),
        "img_area": gt.size,
        "n_windows": gt_labels.max(),
        "n_candidates": len(bboxes),
    }
    for t in OBJECT_RECALL_THRESHOLDS:
        row[f"found@{t:.0%}"] = int((coverage >= t).sum())
    return row


def evaluate(detect_fn, split):
    """Per-image metrics (one row per image) for one detector on one split."""
    return pd.DataFrame([
        image_metrics(detect_fn(img), mask)
        for img, mask in zip(split["images"], split["masks"])
    ])


def summarise(per_image):
    """Aggregate per-image rows of one (approach, split) into the summary metrics."""
    summary = {
        "mean IoU": per_image["iou"].mean(),  # pandas skips NaN
        "median IoU": per_image["iou"].median(),
        "pooled IoU": per_image["inter"].sum() / per_image["union"].sum(),
        "pixel recall": per_image["inter"].sum() / per_image["gt_area"].sum(),
    }
    for t in OBJECT_RECALL_THRESHOLDS:
        summary[f"object recall @{t:.0%}"] = per_image[f"found@{t:.0%}"].sum() / per_image["n_windows"].sum()
    summary["area fraction"] = (per_image["pred_area"] / per_image["img_area"]).mean()
    summary["candidates / img"] = per_image["n_candidates"].mean()
    return pd.Series(summary)


def evaluate_all(detectors, splits):
    """Evaluate every detector on every split.

    detectors: {name: detector}, splits: {name: split}.
    Returns (per_image, results): one row per image, and the summary table indexed by (approach, split).
    """
    per_image = pd.concat(
        [
            evaluate(detect_fn, split).assign(approach=approach_name, split=split_name)
            for approach_name, detect_fn in detectors.items()
            for split_name, split in splits.items()
        ],
        ignore_index=True,
    )
    per_image["pixel recall"] = per_image["inter"] / per_image["gt_area"].replace(0, np.nan)
    results = per_image.groupby(["approach", "split"], sort=False).apply(summarise).round(3)
    return per_image, results


ORACLE_THRESHOLDS = (0.25, 0.5, 0.75)


def box_window_fraction(bboxes, mask):
    """For each box: the share of its pixels that are GT window."""
    gt = mask == WINDOW
    return np.array([gt[r0:r1, c0:c1].mean() for r0, c0, r1, c1 in bboxes])


def oracle_filter(bboxes, mask, min_window_fraction=0.5):
    """A perfect keep/drop classifier: keep the boxes that are at least min_window_fraction window."""
    if len(bboxes) == 0:
        return bboxes
    keep = box_window_fraction(bboxes, mask) >= min_window_fraction
    return [box for box, k in zip(bboxes, keep) if k]


def evaluate_oracle(detectors, splits, thresholds=ORACLE_THRESHOLDS):
    """Metrics after an oracle classifier (uses the ground truth!) filters each detector's boxes.

    "oracle >= t" keeps boxes that are at least t window; "all boxes" is the unfiltered detector.
    Shows the best final result a perfect window / not-window classifier could reach on these
    candidates. Each detector runs once per image. Returns (per_image, results) like evaluate_all.
    """
    rows = []
    for approach_name, detect_fn in detectors.items():
        for split_name, split in splits.items():
            for img, mask in zip(split["images"], split["masks"]):
                bboxes = detect_fn(img)
                variants = {"all boxes": bboxes}
                for t in thresholds:
                    variants[f"oracle >= {t:.0%}"] = oracle_filter(bboxes, mask, t)
                for filter_name, kept in variants.items():
                    rows.append({**image_metrics(kept, mask), "approach": approach_name,
                                 "split": split_name, "filter": filter_name})
    per_image = pd.DataFrame(rows)
    per_image["pixel recall"] = per_image["inter"] / per_image["gt_area"].replace(0, np.nan)
    results = per_image.groupby(["approach", "split", "filter"], sort=False).apply(summarise).round(3)
    return per_image, results


def plot_metric_histograms(per_image, metrics=("iou", "pixel recall")):
    """Per-image histograms: one row per metric, one column per split, approaches overlaid."""
    split_names = per_image["split"].unique()
    approach_names = per_image["approach"].unique()
    fig, ax = plt.subplots(
        len(metrics), len(split_names),
        figsize=(6 * len(split_names), 4 * len(metrics)), sharey="row", squeeze=False,
    )
    bins = np.linspace(0, 1, 21)
    for row, metric in enumerate(metrics):
        for col, split_name in enumerate(split_names):
            for approach_name in approach_names:
                values = per_image.loc[
                    (per_image["approach"] == approach_name) & (per_image["split"] == split_name), metric
                ].dropna()
                ax[row, col].hist(values, bins=bins, alpha=0.6, label=approach_name)
            ax[row, col].set_title(f"Per-image {metric} ({split_name})")
            ax[row, col].set_xlabel(metric)
            ax[row, col].legend()
        ax[row, 0].set_ylabel("Number of images")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Miss analysis
# ---------------------------------------------------------------------------

REASON_ORDER = [
    "found", "not in binary", "removed by mode filter", "not labelled",
    "region too big", "region too small", "fragmented",
]

REASON_COLORS = {
    "found": "lime",
    "not in binary": "red",
    "removed by mode filter": "orange",
    "region too big": "magenta",
    "region too small": "cyan",
    "fragmented": "yellow",
    "not labelled": "white",
}


def window_miss_reasons(img, mask, detector, found_at=0.5, in_binary_at=0.5):
    """One row per GT window: was it found, and if not, at which stage was it lost.

    Reasons, checked in this order:
    - found: one box covers >= found_at of the window
    - not in binary: < in_binary_at of the window's pixels are foreground in stages["binary"]
      ("removed by mode filter" instead, if stages["raw"] exists and had the window)
    - region too big / too small: the region holding most of the window failed the area filter
    - not labelled: the window is foreground but in no region (only with stages["labels"],
      e.g. a watershed component that got no marker)
    - fragmented: that region was kept, but its box covers < found_at of the window
    """
    gt_labels = label(mask == WINDOW)
    stages = detector.stages_fn(img)
    binary = stages["binary"]
    regions = stage_regions(stages)
    region_areas = np.bincount(regions.ravel())
    coverage = best_box_coverage(
        labels_to_bboxes(regions, detector.min_area, detector.max_area), gt_labels
    )

    rows = []
    for window in regionprops(gt_labels):
        rr, cc = window.coords[:, 0], window.coords[:, 1]
        in_binary = binary[rr, cc].mean()
        region_area = np.nan

        if coverage[window.label - 1] >= found_at:
            reason = "found"
        elif in_binary < in_binary_at:
            if "raw" in stages and stages["raw"][rr, cc].mean() >= in_binary_at:
                reason = "removed by mode filter"
            else:
                reason = "not in binary"
        elif not (regions[rr, cc] > 0).any():
            reason = "not labelled"  # foreground, but in no region (e.g. watershed gave it no marker)
        else:
            overlapping = regions[rr, cc]
            dominant = np.bincount(overlapping[overlapping > 0]).argmax()
            region_area = region_areas[dominant]
            if region_area > detector.max_area:
                reason = "region too big"
            elif region_area < detector.min_area:
                reason = "region too small"
            else:
                reason = "fragmented"

        min_row, min_col, max_row, max_col = window.bbox
        rows.append({
            "reason": reason,
            "window_area": window.area,
            "window_h": max_row - min_row,
            "window_w": max_col - min_col,
            "in_binary": in_binary,
            "region_area": region_area,
        })
    return rows


def miss_analysis(detectors, split):
    """Miss reasons for every GT window of a split, for every detector.

    Returns (per_window, reason_table, reason_stats):
    one row per window, share of windows per reason, and counts / median sizes per reason.
    """
    per_window = pd.DataFrame([
        {"approach": approach_name, "image": i, **row}
        for approach_name, detector in detectors.items()
        for i, (img, mask) in enumerate(zip(split["images"], split["masks"]))
        for row in window_miss_reasons(img, mask, detector)
    ])

    reason_table = (
        per_window.groupby("approach", sort=False)["reason"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .reindex(columns=REASON_ORDER, fill_value=0)
        .round(3)
    )
    reason_stats = (
        per_window.groupby(["approach", "reason"], sort=False)
        .agg(
            n_windows=("reason", "size"),
            window_area=("window_area", "median"),
            window_h=("window_h", "median"),
            window_w=("window_w", "median"),
            in_binary=("in_binary", "median"),
            region_area=("region_area", "median"),
        )
        .round(2)
    )
    return per_window, reason_table, reason_stats


def show_miss_reasons(detector, split, idx, title=""):
    """Image with GT windows outlined by reason | detector binary with dropped too-big regions highlighted."""
    img, mask = split["images"][idx], split["masks"][idx]
    rows = window_miss_reasons(img, mask, detector)
    windows = regionprops(label(mask == WINDOW))  # same order as rows

    stages = detector.stages_fn(img)
    binary = stages["binary"]
    regions = stage_regions(stages)
    region_areas = np.bincount(regions.ravel())
    too_big = (region_areas > detector.max_area)[regions] & (regions > 0)

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].imshow(img)
    for window, row in zip(windows, rows):
        min_row, min_col, max_row, max_col = window.bbox
        ax[0].add_patch(Rectangle(
            (min_col, min_row), max_col - min_col, max_row - min_row,
            fill=False, edgecolor=REASON_COLORS[row["reason"]], linewidth=1.5,
        ))
    ax[0].set_title(f"{title}: GT windows by reason" if title else "GT windows by reason")
    ax[0].axis("off")
    ax[0].legend(
        handles=[Line2D([], [], color=c, linewidth=3, label=r) for r, c in REASON_COLORS.items()],
        loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8,
    )

    overlay = np.dstack([binary, binary, binary]).astype(float) * 0.5
    overlay[too_big] = [1.0, 0.0, 1.0]
    ax[1].imshow(overlay)
    ax[1].set_title(f"binary (magenta = region > {detector.max_area} px, dropped)")
    ax[1].axis("off")
    plt.tight_layout()
    plt.show()


def window_area_limits_report(split, detectors):
    """Percentiles of GT window area, and how many windows each detector's area limits would reject."""
    areas = np.array([
        window.area
        for mask in split["masks"]
        for window in regionprops(label(mask == WINDOW))
    ])
    percentiles = [1, 5, 25, 50, 75, 95, 99]
    print("window area percentiles:")
    print(pd.Series(np.percentile(areas, percentiles).round(), index=[f"p{p}" for p in percentiles]).to_string())
    for name, detector in detectors.items():
        print(
            f"{name}: [{detector.min_area}, {detector.max_area}] rejects "
            f"{(areas < detector.min_area).mean():.1%} of windows as too small, "
            f"{(areas > detector.max_area).mean():.1%} as too big (if they were perfectly segmented)"
        )
    return areas
