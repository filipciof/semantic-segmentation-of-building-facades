"""Trening po zdjęciach, wspólny wybór drzew i predykcje OOF pierwszego CatBoosta."""

import json
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from tqdm.auto import tqdm

from .cache import load_json, save_json
from .config import model_plan
from .data import read_counts, read_features, region_targets, sample_path
from .evaluation import class_iou, pixel_confusion, pixel_scores


STAGE = 'catboost_1'
PROBS = f'probabilities/{STAGE}'


def _folds(splits, folds, config):
    """Trzyma wszystkie regiony danego zdjęcia po jednej stronie podziału."""
    train = splits['train']
    plan = [m for m in model_plan(config) if m['stage'] == STAGE]
    if (folds['image_key'].tolist() != [s['image_key'] for s in train]
            or set(folds['fold']) != {m['held_fold'] for m in plan}):
        raise ValueError('Tabela foldów nie pasuje do zbioru train lub konfiguracji.')
    seen = {s['image_sha256'] for s in splits['val']}
    if any(s['image_sha256'] in seen for s in train):
        raise ValueError('Zdjęcie z train występuje również w val.')
    for spec in plan:
        fit, held = [], []
        for sample, fold in zip(train, folds['fold']):
            (held if fold == spec['held_fold'] else fit).append(sample)
        if {s['image_sha256'] for s in fit} & {s['image_sha256'] for s in held}:
            raise ValueError('Kopie jednego zdjęcia trafiły do różnych foldów.')
        yield spec, fit, held


def base_features(cache, split, sample):
    """Zwraca wejście pierwszego CatBoosta w kolejności regionów SLIC, bez etykiet."""
    table = read_features(cache, split, sample)
    if not np.array_equal(table['region_id'], np.arange(len(table))):
        raise ValueError(f"Niezgodna kolejność regionów dla {sample['image_key']}.")
    return table.set_index('region_id')


def build_pool(cache, split, samples, columns, temp_file=None, feature_reader=base_features):
    """Buduje macierz po jednym zdjęciu. Duża tabela train korzysta z pliku tymczasowego."""
    counts = [read_counts(cache, split, s) for s in samples]
    offsets = np.cumsum([0] + [len(c) for c in counts])
    counts = np.concatenate(counts)
    labels, purity = region_targets(counts)
    shape = (len(labels), len(columns))
    if temp_file is not None:
        x = np.memmap(temp_file, mode='w+', dtype='float32', shape=shape, order='F')
    else:
        x = np.empty(shape, dtype='float32', order='F')

    for i, sample in enumerate(tqdm(samples, desc=f'Tabela · {split}', unit='zdj.', leave=False)):
        features = feature_reader(cache, split, sample)
        if features.columns.tolist() != columns:
            raise ValueError(f"Niezgodna kolejność cech dla {sample['image_key']}.")
        if len(features) != offsets[i + 1] - offsets[i]:
            raise ValueError(f"Niezgodne liczby regionów i etykiet dla {sample['image_key']}.")
        x[offsets[i]:offsets[i + 1]] = features.to_numpy()

    weights = purity.astype('float32') if split == 'train' else None
    pool = Pool(x, labels, weight=weights, feature_names=columns)
    return pool, counts, offsets


def select_trees(model, val_pool, counts, step):
    """Porównuje pikselowe mIoU co step drzew, na końcu i w maksimum makro F1."""
    trained = model.tree_count_
    f1_trees = model.get_best_iteration() + 1
    curve = {}

    def miou(labels):
        return float(np.nanmean(class_iou(pixel_confusion(labels, counts))))

    predictions = model.staged_predict(val_pool, prediction_type='Class', eval_period=step)
    for i, labels in enumerate(predictions, 1):
        curve[min(i * step, trained)] = miou(labels)
    if f1_trees not in curve:
        curve[f1_trees] = miou(model.predict(val_pool, ntree_end=f1_trees))

    selected = max(sorted(curve), key=curve.get)
    if selected < trained:
        model.shrink(ntree_end=selected)
    return dict(trained=trained, f1_trees=f1_trees, selected=selected,
                val_miou=curve[selected], miou_curve=curve)


def finish_model(model, spec, validation, step, start, **details):
    """Wybiera liczbę drzew i zachowuje opis treningu w samym pliku modelu."""
    val_pool, counts, _ = validation
    selection = select_trees(model, val_pool, counts, step)
    metric = spec['params']['eval_metric']
    summary = dict(val_f1=model.get_best_score()['validation'][metric],
                   seconds=round(perf_counter() - start, 1), **details, **selection)
    model.get_metadata()['selection'] = json.dumps(summary)
    return model


def _fit_fold(cache, spec, fit, held, columns, validation, step):
    start = perf_counter()
    model = CatBoostClassifier(**spec['params'])
    with TemporaryFile(dir=cache.folder) as temp:
        train_pool = build_pool(cache, 'train', fit, columns, temp)[0]
        try:
            model.fit(train_pool, eval_set=validation[0])
        finally:
            del train_pool

    return finish_model(model, spec, validation, step, start, fold=spec['held_fold'],
                        train_images=len(fit), oof_images=len(held), held_keys=[s['image_key'] for s in held])


def predict_probabilities(model, features, n_classes):
    """Porządkuje kolumny zgodnie z numerami klas GT od 1 do 8."""
    order = np.argsort(model.classes_)
    if not np.array_equal(model.classes_[order], np.arange(1, n_classes + 1)):
        raise ValueError('Model nie zawiera wszystkich klas wczytanych z konfiguracji.')
    return model.predict_proba(features)[:, order].astype('float32')


def save_image_probabilities(cache, stage, part, sample, probabilities, classes, **sources):
    """Zapisuje surowy rozkład klas oraz informację, które modele go przygotowały."""
    relative = sample_path(f'probabilities/{stage}', part, sample)
    with cache.output(stage, relative) as path:
        np.savez(path, image_key=sample['image_key'], region_id=np.arange(len(probabilities), dtype='int32'),
                 class_names=classes, probabilities=probabilities, **sources)


def read_probabilities(cache, part, sample, expected_folds=None, classes=None, *, stage=STAGE):
    """Zwraca macierz [region_id, klasa - 1] dla wybranego etapu."""
    path = cache.read(stage, sample_path(f'probabilities/{stage}', part, sample))
    with np.load(path) as data:
        if data['image_key'].item() != sample['image_key']:
            raise ValueError('Prawdopodobieństwa pochodzą z innego zdjęcia.')
        if expected_folds is not None and data['folds'].tolist() != expected_folds:
            raise ValueError(f"Niewłaściwy model dla {sample['image_key']}.")
        if classes is not None and data['class_names'].tolist() != list(classes):
            raise ValueError(f"Niezgodna kolejność klas dla {sample['image_key']}.")
        probabilities = data['probabilities']
        if not np.array_equal(data['region_id'], np.arange(len(probabilities))):
            raise ValueError(f"Niezgodna kolejność regionów dla {sample['image_key']}.")
        return probabilities


def _save_fold(cache, spec, model, held, validation, classes):
    """Dla train zapisuje tylko odłożone zdjęcia. Dla val zachowuje cały wynik foldu."""
    name, fold = spec['name'], spec['held_fold']
    val_pool, _, offsets = validation
    probabilities = predict_probabilities(model, val_pool, len(classes))
    with cache.output(STAGE, f'{PROBS}/folds/{name}.npz') as path:
        np.savez(path, probabilities=probabilities, offsets=offsets)

    for sample in tqdm(held, desc=f'OOF · {name}', unit='zdj.', leave=False):
        features = base_features(cache, 'train', sample)
        p = predict_probabilities(model, features, len(classes))
        save_image_probabilities(cache, STAGE, 'train_oof', sample, p, classes, folds=[fold])

    save_report(cache, spec, model)


def save_report(cache, spec, model, ac_columns=None):
    """Zapisuje pełny ranking cech i historię także po odtworzeniu modelu z dysku."""
    stage, name = spec['stage'], spec['name']
    importance = pd.DataFrame({'feature': model.feature_names_, 'importance': model.get_feature_importance()})
    if ac_columns is not None:
        importance['is_auto_context'] = importance['feature'].isin(ac_columns)
    with cache.output(stage, f'results/feature_importance/{stage}/{name}.csv') as path:
        importance.sort_values('importance', ascending=False).to_csv(path, index=False)

    summary = json.loads(model.get_metadata()['selection'])
    summary['metrics'] = model.get_evals_result()
    with cache.output(stage, f'results/training_history/{stage}/{name}.json') as path:
        save_json(path, summary)


def current(cache, relative, source_time, stage=STAGE):
    """Po wznowieniu pomija tylko pliki powstałe po zapisaniu modelu źródłowego."""
    return cache.ready(stage, relative) and (cache.folder / relative).stat().st_mtime_ns >= source_time


def train_first_stage(cache, splits, folds, config):
    """Wznawia trening od pierwszego brakującego modelu lub uzupełnia jego wyniki."""
    columns = load_json(cache.read('features', 'features/base_columns.json'))
    validation = None
    rows = []
    for spec, fit, held in _folds(splits, folds, config):
        name = spec['name']
        path = f'models/{STAGE}/{name}.cbm'
        history = f'results/training_history/{STAGE}/{name}.json'
        outputs = [history, f'results/feature_importance/{STAGE}/{name}.csv', f'{PROBS}/folds/{name}.npz']
        outputs.extend(sample_path(PROBS, 'train_oof', s) for s in held)
        trained = cache.ready(STAGE, path)
        model_time = (cache.folder / path).stat().st_mtime_ns if trained else 0
        if not trained or not all(current(cache, f, model_time) for f in outputs):
            if validation is None:
                validation = build_pool(cache, 'val', splits['val'], columns)
            if trained:
                print(f'{name} · uzupełniam wyniki zapisanego modelu')
                model = CatBoostClassifier().load_model(str(cache.read(STAGE, path)))
            else:
                print(f'{name} · trening na {len(fit)} zdjęciach · OOF na {len(held)}', flush=True)
                model = _fit_fold(cache, spec, fit, held, columns, validation, config['training']['check_every'])
                with cache.output(STAGE, path) as tmp:
                    model.save_model(str(tmp), format='cbm')
            _save_fold(cache, spec, model, held, validation, config['data']['classes'])
            del model

        result = load_json(cache.read(STAGE, history))
        print(f"{name} · gotowy · {result['selected']} drzew · mIoU val {result['val_miou']:.3%}")
        keys = ['fold', 'train_images', 'oof_images', 'trained', 'f1_trees',
                'selected', 'val_f1', 'val_miou', 'seconds']
        rows.append({k: result[k] for k in keys})
    return pd.DataFrame(rows).set_index('fold')


def first_stage_scores(cache, splits, folds, config, minority):
    """Łączy foldy na val i sumuje pikselowe macierze pomyłek po całych zdjęciach."""
    classes = config['data']['classes']
    val = splits['val']
    val_counts = [read_counts(cache, 'val', s) for s in val]
    offsets = np.cumsum([0] + [len(c) for c in val_counts])
    total = np.zeros((offsets[-1], len(classes)), dtype='float64')
    train_cm = np.zeros((len(classes), len(classes)), dtype='int64')
    val_cm = np.zeros_like(train_cm)
    members = []
    latest = 0
    for spec, _, held in _folds(splits, folds, config):
        name = spec['name']
        members.append(spec['held_fold'])
        model_time = cache.read(STAGE, f'models/{STAGE}/{name}.cbm').stat().st_mtime_ns
        history = f'results/training_history/{STAGE}/{name}.json'
        if not current(cache, history, model_time):
            raise ValueError(f'Uruchom ponownie trening, aby uzupełnić wyniki {name}.')
        latest = max(latest, (cache.folder / history).stat().st_mtime_ns)
        with np.load(cache.read(STAGE, f'{PROBS}/folds/{name}.npz')) as data:
            if not np.array_equal(data['offsets'], offsets):
                raise ValueError(f'Niezgodna kolejność regionów val dla {name}.')
            total += data['probabilities']
        for sample in held:
            p = read_probabilities(cache, 'train_oof', sample, [spec['held_fold']])
            train_cm += pixel_confusion(p.argmax(axis=1) + 1, read_counts(cache, 'train', sample))

    mean = (total / len(members)).astype('float32')
    for i, sample in enumerate(val):
        p = mean[offsets[i]:offsets[i + 1]]
        if not current(cache, sample_path(PROBS, 'val', sample), latest):
            save_image_probabilities(cache, STAGE, 'val', sample, p, classes, folds=members)
        val_cm += pixel_confusion(p.argmax(axis=1) + 1, val_counts[i])

    matrices = f'results/confusion_matrices/{STAGE}.npz'
    if not current(cache, matrices, latest):
        with cache.output(STAGE, matrices) as path:
            np.savez(path, train_oof=train_cm, val=val_cm)
    return pd.DataFrame([pixel_scores(cm, minority) for cm in (train_cm, val_cm)],
                        index=['Train · OOF', 'Val · ensemble'])


def feature_importance(cache, stage, name, top=30):
    """Zwraca najważniejsze cechy konkretnego zapisanego modelu."""
    path = cache.read(stage, f'results/feature_importance/{stage}/{name}.csv')
    return pd.read_csv(path).head(top)
