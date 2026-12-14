"""Drugi etap. Modele na całym train z cechami OOF i średnia ich prawdopodobieństw."""

from tempfile import TemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from . import auto_context as ac, training as tr
from .cache import load_json
from .config import model_plan
from .data import read_counts, sample_path
from .evaluation import pixel_confusion, pixel_scores


STAGE = 'catboost_2'
PROBS = f'probabilities/{STAGE}'


def _members(config):
    return [spec for spec in model_plan(config) if spec['stage'] == STAGE]


def _predict_member(cache, model, name, split, samples, dataset, classes):
    """Zachowuje kolejność zdjęć i granice między nimi do późniejszego uśrednienia."""
    pool, _, offsets = dataset
    p = tr.predict_probabilities(model, pool, len(classes))
    with cache.output(STAGE, f'{PROBS}/members/{name}/{split}.npz') as path:
        np.savez(path, probabilities=p, offsets=offsets, class_names=classes,
                 image_keys=[s['image_key'] for s in samples])


def _fit(spec, train_pool, validation, n_images, step):
    start = perf_counter()
    model = CatBoostClassifier(**spec['params'])
    model.fit(train_pool, eval_set=validation[0])
    weights = np.asarray(model.get_all_params()['class_weights'])[np.argsort(model.classes_)]
    return tr.finish_model(
        model, spec, validation, step, start, train_images=n_images,
        depth=spec['params']['depth'], random_seed=spec['params']['random_seed'],
        class_weights=weights.tolist(),
    )


def train_second_stage(cache, splits, config):
    """Buduje wspólne macierze raz i trenuje kolejno tylko brakujące modele."""
    base_columns = load_json(cache.read('features', 'features/base_columns.json'))
    ac_columns = load_json(cache.read('auto_context', ac.COLUMNS))
    columns = base_columns + ac_columns
    classes = config['data']['classes']
    rows = []
    datasets = {}

    with TemporaryFile(dir=cache.folder) as train_file, TemporaryFile(dir=cache.folder) as val_file:
        def dataset(split):
            if split not in datasets:
                temp = train_file if split == 'train' else val_file
                datasets[split] = tr.build_pool(cache, split, splits[split], columns, temp, ac.model_features)
            return datasets[split]

        for spec in _members(config):
            name = spec['name']
            path = f'models/{STAGE}/{name}.cbm'
            history = f'results/training_history/{STAGE}/{name}.json'
            importance = f'results/feature_importance/{STAGE}/{name}.csv'
            model = None
            if not cache.ready(STAGE, path):
                print(f"{name} · trening na {len(splits['train'])} zdjęciach · {len(columns)} cech", flush=True)
                model = _fit(spec, dataset('train')[0], dataset('val'), len(splits['train']),
                             config['training']['check_every'])
                with cache.output(STAGE, path) as tmp:
                    model.save_model(str(tmp), format='cbm')

            model_path = cache.read(STAGE, path)
            timestamp = model_path.stat().st_mtime_ns
            need_report = not all(tr.current(cache, f, timestamp, STAGE) for f in (history, importance))
            missing = [s for s in ('val', 'train')
                       if not tr.current(cache, f'{PROBS}/members/{name}/{s}.npz', timestamp, STAGE)]
            if need_report or missing:
                if model is None:
                    print(f'{name} · uzupełniam wyniki zapisanego modelu')
                    model = CatBoostClassifier().load_model(str(model_path))
                if model.feature_names_ != columns:
                    raise ValueError(f'Kolejność cech modelu {name} nie zgadza się z tabelami.')
                if need_report:
                    tr.save_report(cache, spec, model, ac_columns)
                for split in missing:
                    print(f'{name} · predykcje {split}', flush=True)
                    _predict_member(cache, model, name, split, splits[split], dataset(split), classes)
            del model

            result = load_json(cache.read(STAGE, history))
            print(f"{name} · gotowy · {result['selected']} drzew · mIoU val {result['val_miou']:.3%}")
            keys = ['depth', 'random_seed', 'train_images', 'trained', 'f1_trees',
                    'selected', 'val_f1', 'val_miou', 'seconds']
            rows.append({'model': name, **{k: result[k] for k in keys}})
        datasets.clear()
    return pd.DataFrame(rows).set_index('model')


def _ensemble(cache, samples, split, names, classes, minority):
    """Uśrednia predykcje dla tych samych regionów. Każdy model ma równą wagę."""
    counts = [read_counts(cache, split, s) for s in samples]
    offsets = np.cumsum([0] + [len(c) for c in counts])
    counts = np.concatenate(counts)
    keys = [s['image_key'] for s in samples]
    total = np.zeros(counts.shape, dtype=np.float64)
    scores = {}
    latest = 0

    for name in names:
        path = f'{PROBS}/members/{name}/{split}.npz'
        model_time = cache.read(STAGE, f'models/{STAGE}/{name}.cbm').stat().st_mtime_ns
        if not tr.current(cache, path, model_time, STAGE):
            raise ValueError(f'Uruchom sekcję 7, aby uzupełnić predykcje {name} dla {split}.')
        source = cache.read(STAGE, path)
        latest = max(latest, source.stat().st_mtime_ns)
        with np.load(source) as data:
            if (data['image_keys'].tolist() != keys or data['class_names'].tolist() != classes
                    or not np.array_equal(data['offsets'], offsets)):
                raise ValueError(f'Niezgodna kolejność zdjęć, klas lub regionów dla {name}.')
            p = data['probabilities']
        if p.shape != counts.shape:
            raise ValueError(f'Niezgodny rozmiar predykcji {name}.')
        total += p
        if split == 'val':
            scores[name] = pixel_scores(pixel_confusion(p.argmax(axis=1) + 1, counts), minority)
        del p

    total /= len(names)
    mean = total.astype(np.float32)
    for i, sample in enumerate(samples):
        if not tr.current(cache, sample_path(PROBS, split, sample), latest, STAGE):
            p = mean[offsets[i]:offsets[i + 1]]
            tr.save_image_probabilities(cache, STAGE, split, sample, p, classes, models=names)
    matrix = pixel_confusion(mean.argmax(axis=1) + 1, counts)
    return matrix, scores, latest


def second_stage_scores(cache, splits, config, minority):
    """Zapisuje surowy ensemble przed grafem. Wynik train jest wynikiem treningowym."""
    names = [spec['name'] for spec in _members(config)]
    classes = config['data']['classes']
    train_cm, _, train_time = _ensemble(cache, splits['train'], 'train', names, classes, minority)
    val_cm, scores, val_time = _ensemble(cache, splits['val'], 'val', names, classes, minority)
    matrices = f'results/confusion_matrices/{STAGE}.npz'
    if not tr.current(cache, matrices, max(train_time, val_time), STAGE):
        with cache.output(STAGE, matrices) as path:
            np.savez(path, train=train_cm, val=val_cm)
    scores['Val · ensemble'] = pixel_scores(val_cm, minority)
    scores['Train · ensemble (trening)'] = pixel_scores(train_cm, minority)
    return pd.DataFrame.from_dict(scores, orient='index')
