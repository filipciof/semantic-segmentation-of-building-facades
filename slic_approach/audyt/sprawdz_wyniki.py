"""Kontrola metryk z notebooka 24. Bez treningu, strojenia ani zapisu do cache."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.slic_stuff_final.graph import build_graph, smooth
from src.slic_stuff.annotation_audit import padding_candidates


DATA = ROOT / 'datasets' / '.slic_final'
PAIRS = Path(__file__).with_name('pary.csv')
# Mapa 12 → 8 jest jawna, żeby wykryć zmianę etykiet w dataloaderze.
LABELS = np.array([0, 1, 2, 3, 4, 2, 5, 6, 3, 2, 2, 8, 7], dtype=np.uint8)
N_BOOT = 10_000
SEED = 42


def read_json(path):
    return json.loads((DATA / path).read_text(encoding='utf-8'))


def array(path, key):
    with np.load(DATA / path) as f:
        return f[key]


def confusion(gt, pred):
    """Liczy piksele bez tabel superpikseli i funkcji oceniających z 24."""
    if gt.shape != pred.shape or pred.min() < 1 or pred.max() > 8:
        raise ValueError('Nieprawidłowa maska wynikowa.')
    pairs = (gt.astype(int) - 1) * 8 + pred - 1
    return np.bincount(pairs.ravel(), minlength=64).reshape(8, 8)


def miou(matrices):
    tp = np.diagonal(matrices, axis1=-2, axis2=-1)
    union = matrices.sum(-1) + matrices.sum(-2) - tp
    scores = np.divide(tp, union, out=np.full(tp.shape, np.nan), where=union > 0)
    return 100 * np.nanmean(scores, axis=-1)


def inspect_split(split, samples, graph, factors):
    """Weryfikuje zapisane maski. Odtwarza etapy tylko dla testu."""
    stored = array('results/confusion_matrices/final.npz', split + '_by_image')
    if len(samples) != len(stored):
        raise ValueError('Liczba zdjęć nie pasuje do macierzy z 24.')
    stages = []
    border = np.zeros((8, 8), dtype=np.int64)
    for i, sample in enumerate(samples):
        for field in ('image', 'mask'):
            with (ROOT / sample[field]).open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != sample[field + '_sha256']:
                    raise ValueError(f"Zmieniono plik {sample[field]}")
        with Image.open(ROOT / sample['mask']) as im:
            labels = np.asarray(im)
        if labels.min() < 1 or labels.max() > 12:
            raise ValueError('Klasa spoza zakresu CMP.')
        gt = LABELS[labels]
        key = Path(sample['image_key']).with_suffix('.npz')
        pred = array(Path('predictions') / split / key, 'mask')
        if not np.array_equal(confusion(gt, pred), stored[i]):
            raise ValueError(f'Inna macierz pomyłek dla {split}[{i}]')
        if split != 'test':
            continue

        with Image.open(ROOT / sample['image']) as im:
            rgb = np.array(im.convert('RGB'))
        suspect = padding_candidates(rgb) > 0
        if suspect.any():
            border += confusion(gt[suspect], pred[suspect])
        regions = array(Path('segments/test') / key, 'segments')
        p1 = array(Path('probabilities/catboost_1/test') / key, 'probabilities')
        p2 = array(Path('probabilities/catboost_2/test') / key, 'probabilities')
        smoothed = smooth(build_graph(rgb, regions, p2), **graph)
        masks = [(p.argmax(1) + 1)[regions] for p in (p1, p2, smoothed, smoothed * factors)]
        if not np.array_equal(masks[-1], pred):
            raise ValueError(f'Inny wynik wariantu D dla test[{i}]')
        stages.append([confusion(gt, m) for m in masks])

    total = stored.sum(0)
    print(f'{split}  {len(samples)} zdjęć, mIoU {miou(total):.4f}%, trafność {total.trace()/total.sum():.4%}')
    if split == 'test':
        print(f'Po wyłączeniu kandydatów na marginesy  {miou(total - border):.4f}%')
    return np.asarray(stages)


def compare(stages):
    """Te same zdjęcia i krotności dla wszystkich etapów w danym losowaniu."""
    n = len(stages)
    draws = np.random.default_rng(SEED).integers(n, size=(N_BOOT, n))
    counts = np.zeros((N_BOOT, n))
    np.add.at(counts, (np.arange(N_BOOT)[:, None], draws), 1)
    totals = (counts @ stages.reshape(n, -1)).reshape(N_BOOT, 4, 8, 8)
    boot = miou(totals)
    scores = miou(stages.sum(0))
    print('CB1, CB2, graf, wariant D [%]', scores.round(4))
    print('Przedział 95% dla D [%]', np.percentile(boot[:, 3], [2.5, 97.5]).round(4))
    for a, b in [(0, 1), (1, 2), (2, 3), (1, 3)]:
        lo, hi = np.percentile(boot[:, b] - boot[:, a], [2.5, 97.5])
        print(f'Etap {a+1} → {b+1}  {scores[b]-scores[a]:+.4f} p.p.  [{lo:+.4f}, {hi:+.4f}]')


def main():
    splits = read_json('splits.json')
    graph = read_json('postprocessing/graph.json')
    factors = read_json('postprocessing/class_multipliers.json')
    names = read_json('config.json')['data']['classes']
    weights = np.array([factors[c] for c in names])
    for split in ('train', 'val', 'test'):
        stages = inspect_split(split, splits[split], graph, weights)
    compare(stages)

    pairs = pd.read_csv(PAIRS)
    for row in pairs.itertuples():
        if (splits[row.split_1][row.index_1]['image_key'] != row.key_1 or
                splits[row.split_2][row.index_2]['image_key'] != row.key_2):
            raise ValueError('Pary dotyczą innego podziału danych.')
    for source in (['train'], ['train', 'val']):
        rows = pairs[(pairs.split_2 == 'test') & pairs.split_1.isin(source)]
        keep = np.delete(stages[:, -1], rows.index_2.unique(), axis=0)
        print(f"Bez par z {' i '.join(source)}  {len(keep)} zdjęć, mIoU {miou(keep.sum(0)):.4f}%")


if __name__ == '__main__':
    main()
