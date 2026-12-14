"""Trening i pikselowa ocena drugiego CatBoosta na cechach OOF."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from tqdm.auto import tqdm

from . import oof, window_geometry, window_layout
from .evaluation import class_iou
from .feature_cache import read_class_counts, read_image, read_segments, read_table, temporary_output
from .graph_smoothing import neighbor_probabilities
from .probability_maps import read_probabilities


def validation_layout_path(root, cache, run, manifest):
    """Odtwarza klucze z 06 i 08 dla tych samych ustawień geometrii co OOF."""
    ref = manifest['reference_model']
    geometry = manifest['geometry']
    box = geometry['box_settings']
    aspect = oof.window_aspect_range(root, run, range(len(run['splits']['train'])))
    settings = [run['id'], ref, aspect, box['levels'], box['min_contrast'],
                box['min_side_support'], run['slic']['n_segments']]
    code = Path(window_geometry.__file__).read_bytes()
    box_id = hashlib.sha256(json.dumps(settings).encode() + code).hexdigest()[:16]
    csv = cache / 'window_geometry' / ref / f'val_{box_id}.csv'
    if not csv.is_file():
        raise FileNotFoundError('Uruchom 06 z ustawieniami ramek zgodnymi z manifestem OOF.')
    layout_id = oof.digest(dict(run=run['id'], probabilities=ref, settings=geometry['row_settings'],
                                boxes=hashlib.sha256(csv.read_bytes()).hexdigest(),
                                implementation=hashlib.sha256(Path(window_layout.__file__).read_bytes()).hexdigest()))
    path = cache / 'window_layout' / ref / f'val_{layout_id}.joblib'
    if not path.is_file():
        raise FileNotFoundError('Uruchom 08 z ramkami i ustawieniami rzędów zgodnymi z 09.')
    return path


def align_regions(context, ids):
    """Ustawia wiersze jednego zdjęcia w kolejności regionów tabeli bazowej."""
    ids = pd.Index(ids)
    if not ids.is_unique or not context.index.is_unique or len(context) != len(ids):
        raise ValueError('Niezgodna liczba regionów lub powtórzony region_id.')
    return context.loc[ids]


def image_tables(frame, samples, columns):
    groups = {key: part.set_index('region_id')[columns] for key, part in
              frame.groupby('image_key', sort=False, observed=True)}
    if set(groups) != {sample['image_key'] for sample in samples}:
        raise ValueError('Zestaw zdjęć w tabeli kontekstu różni się od podziału danych.')
    return groups


def load_context(cache, run, manifest_path, manifest, layout_path):
    """Train korzysta z 09, a val z prawdopodobieństw pełnego modelu (04) i rzędów (08)."""
    probs, layout = manifest['probability_columns'], manifest['layout_columns']
    classes = run['class_names']
    if probs != [f'p_{name}' for name in classes] or layout != window_layout.FEATURE_COLUMNS:
        raise ValueError('Sprawdź kolejność klas i cech układu w 09.')
    train = image_tables(oof.load_oof_table(manifest_path), run['splits']['train'], probs + layout)
    val = image_tables(joblib.load(layout_path), run['splits']['val'], layout)
    folder = cache / 'probabilities' / manifest['reference_model'] / 'val'
    for sample in run['splits']['val']:
        key = sample['image_key']
        data = read_probabilities(folder, sample)
        order = np.argsort(data['class_ids'])
        if (not np.array_equal(data['class_ids'][order], np.arange(1, len(classes) + 1))
                or data['class_names'][order].tolist() != classes):
            raise ValueError(f'Niezgodna kolejność klas modelu 04 dla {key}.')
        region_layout = align_regions(val[key], data['region_id'])
        p = pd.DataFrame(data['probabilities'][:, order], index=region_layout.index, columns=probs)
        val[key] = pd.concat([p, region_layout], axis=1)
    return {'train': train, 'val': val}


@contextmanager
def split_matrix(root, cache, run, split, context, base, extra, folder):
    """Jedna macierz float32 na podział. Oba warianty biorą kolejne kolumny tej macierzy."""
    size = sum(map(len, context.values()))
    x = np.memmap(folder / f'{split}.bin', mode='w+', dtype=np.float32,
                  shape=(size, len(base) + len(extra)), order='F')
    y = np.empty(size, dtype=np.int32)
    weights = np.empty(size, dtype=np.float32) if split == 'train' else None
    counts = np.empty((size, len(run['class_names'])), dtype=np.int64) if split == 'val' else None
    targets = ['label', 'purity'] if weights is not None else ['label']
    pos = 0
    try:
        for i, sample in enumerate(tqdm(run['splits'][split], desc=f'Tabela · {split}', unit='zdj.', leave=False)):
            table = read_table(cache, run, split, i, ['region_id', *base, *targets])
            ids = table['region_id']
            aligned = align_regions(context[sample['image_key']], ids)
            end = pos + len(table)
            x[pos:end, :len(base)] = table[base]
            x[pos:end, len(base):] = aligned[extra]
            y[pos:end] = table['label']
            if weights is not None:
                weights[pos:end] = table['purity']
            if counts is not None:
                counts[pos:end] = read_class_counts(root, cache, sample, counts.shape[1])[ids]
            pos = end
        yield x, y, weights, counts
    finally:
        x._mmap.close()


def pixel_confusion(labels, counts):
    """Sumuje piksele klas GT z regionów. Etykiety predykcji mają numery od 1."""
    predicted = np.asarray(labels, dtype=np.intp).ravel() - 1
    return np.array([np.bincount(predicted, weights=v, minlength=counts.shape[1])
                     for v in counts.T], dtype=np.int64)


def select_trees(model, val_pool, counts, step):
    """Wybiera liczbę drzew według pikselowego mIoU przed grafem."""
    trained = model.tree_count_
    f1_trees = model.get_best_iteration() + 1
    curve = {}
    for i, labels in enumerate(model.staged_predict(val_pool, prediction_type='Class', eval_period=step), 1):
        cm = pixel_confusion(labels, counts)
        curve[min(i * step, trained)] = float(np.nanmean(class_iou(cm)))
    if f1_trees not in curve:
        labels = model.predict(val_pool, ntree_end=f1_trees)
        curve[f1_trees] = float(np.nanmean(class_iou(pixel_confusion(labels, counts))))
    best = max(sorted(curve), key=curve.get)
    model.shrink(ntree_end=best)
    model.get_metadata()['selection'] = json.dumps(dict(trained=trained, f1_trees=f1_trees, miou=curve))


def train_models(root, cache, run, context, base, variants, extra, params, step, output):
    """Trenuje brakujące warianty i zapisuje każdy model po wyborze liczby drzew."""
    paths = {name: output / f'{name}.cbm' for name in variants}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        with (
            TemporaryDirectory(dir=cache) as temp,
            split_matrix(root, cache, run, 'train', context['train'], base, extra, Path(temp)) as train,
            split_matrix(root, cache, run, 'val', context['val'], base, extra, Path(temp)) as val,
        ):
            for name in missing:
                columns = variants[name]
                if columns != (base + extra)[:len(columns)]:
                    raise ValueError('Kolejność kolumn wariantu różni się od macierzy wejściowej.')
                print(f'Trening {name} · liczba cech: {len(columns)}', flush=True)
                train_pool = Pool(train[0][:, :len(columns)], train[1], weight=train[2], feature_names=columns)
                val_pool = Pool(val[0][:, :len(columns)], val[1], feature_names=columns)
                try:
                    model = CatBoostClassifier(**params)
                    model.fit(train_pool, eval_set=val_pool)
                    select_trees(model, val_pool, val[3], step)
                    with temporary_output(paths[name]) as tmp:
                        model.save_model(str(tmp), format='cbm')
                finally:
                    del train_pool, val_pool
    return {name: CatBoostClassifier().load_model(str(path)) for name, path in paths.items()}


def validation_confusions(root, cache, run, context, base, probs, models, alpha, color_sigma, edge_sigma):
    """Macierze dla każdego zdjęcia, modelu i wariantu korekty (surowy, graf)."""
    classes = np.arange(1, len(probs) + 1)
    samples = run['splits']['val']
    matrices = np.zeros((len(samples), 1 + len(models), 2, len(probs), len(probs)), dtype=np.int64)
    for i, sample in enumerate(tqdm(samples, desc='Walidacja pikselowa', unit='zdj.', leave=False)):
        table = read_table(cache, run, 'val', i, ['region_id', *base]).set_index('region_id')
        ids = table.index.to_numpy()
        aligned = align_regions(context[sample['image_key']], ids)
        x = pd.concat([table, aligned], axis=1)
        scores = [aligned[probs].to_numpy()]
        for model in models.values():
            order = np.argsort(model.classes_)
            if not np.array_equal(model.classes_[order], classes):
                raise ValueError('Model auto-context nie przewiduje wszystkich klas.')
            scores.append(model.predict_proba(x[model.feature_names_])[:, order])
        seg = read_segments(cache, sample)
        neighbors = neighbor_probabilities(read_image(root, sample), seg, ids, np.hstack(scores),
                                           color_sigma, edge_sigma)
        counts = read_class_counts(root, cache, sample, len(classes), seg)[ids]
        for j, (p, near) in enumerate(zip(scores, np.hsplit(neighbors, len(scores)))):
            matrices[i, j, 0] = pixel_confusion(classes[p.argmax(axis=1)], counts)
            mixed = (1 - alpha) * p + alpha * near
            matrices[i, j, 1] = pixel_confusion(classes[mixed.argmax(axis=1)], counts)
    return matrices
