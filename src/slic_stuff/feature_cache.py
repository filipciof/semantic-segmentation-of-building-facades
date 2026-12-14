"""Podział CMP i zapis wyników ekstrakcji osobno dla każdego zdjęcia."""

import hashlib
import inspect
import json
import shutil
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import joblib
import numpy as np
import pandas as pd
import PIL
import scipy
import skimage
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from src import dataloader
from . import features, segmentation, vertical_context


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _key(value):
    return _digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


@contextmanager
def temporary_output(path):
    """Podmienia plik dopiero po zakończeniu zapisu."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, value):
    with temporary_output(path) as temp:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def dataset_splits(root, dataset='full', seed=42):
    """Odtwarza kolejność i podział z dataloader_slic bez ładowania zdjęć do RAM."""
    suffix = {'full': '', 'selected': '_selected'}[dataset]
    samples = []
    for group in ('base', 'extended'):
        folder = root / 'datasets' / f'CMP_facade_DB_{group}{suffix}' / group
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() == '.jpg':
                samples.append({
                    'image_id': len(samples),
                    'image_key': f'{group}/{path.name}',
                    'image': path.relative_to(root).as_posix(),
                    'mask': path.with_suffix('.png').relative_to(root).as_posix(),
                })
    train_val, test = train_test_split(samples, test_size=0.15, random_state=seed)
    train, val = train_test_split(train_val, test_size=0.15 / 0.85, random_state=seed)
    return {'train': train, 'val': val, 'test': test}


def _open_sample(root, sample, field):
    path = root / sample[field]
    content = path.read_bytes()
    expected = sample.get(f'{field}_sha256')
    if expected and _digest(content) != expected:
        raise ValueError(f'Plik {path.name} zmienił się od ekstrakcji. Uruchom notebook 02.')
    with Image.open(BytesIO(content)) as image:
        return np.array(image.convert('RGB') if field == 'image' else image)


def read_image(root, sample):
    return _open_sample(root, sample, 'image')


def read_mask(root, sample):
    return dataloader.convert_mask(_open_sample(root, sample, 'mask'))


def implementation_key(feature_config=None):
    """Rozpoznaje zmiany obliczeń, w tym mapowania etykiet i dekodowania obrazu."""
    steps = (segmentation.prepare_slic_input, segmentation.run_slic, segmentation.segment_image,
             _open_sample, read_mask)
    base = _key({
        'features': Path(features.__file__).read_text(encoding='utf8'),
        'steps': [inspect.getsource(step) for step in steps],
        'sobel_variant': segmentation.SOBEL_VARIANT,
        'classes': dataloader.get_labels(),
        'labels': dataloader.convert_mask(np.arange(256, dtype=np.uint8)).tolist(),
        'packages': [np.__version__, scipy.__version__, skimage.__version__, cv2.__version__, PIL.__version__],
    })
    if feature_config and feature_config.get('vertical_scales'):
        return _key([base, Path(vertical_context.__file__).read_text(encoding='utf8')])
    return base


def _set_stage_keys(run):
    """Oddziela zależności mapy SLIC, cech obrazu i etykiet GT."""
    slic_steps = (segmentation.prepare_slic_input, segmentation.run_slic, segmentation.segment_image,
                  _open_sample, read_image)
    slic_key = _key([run['slic'], segmentation.SOBEL_VARIANT,
                     [inspect.getsource(step) for step in slic_steps],
                     [np.__version__, scipy.__version__, skimage.__version__, cv2.__version__, PIL.__version__]])
    feature_key = _key([implementation_key(), vertical_context.base_config(run['features'])])
    vertical_key = _key([run['implementation'], run['features'].get('vertical_scales')])
    target_key = _key([run['class_names'], dataloader.convert_mask(np.arange(256, dtype=np.uint8)).tolist(),
                       inspect.getsource(read_mask), inspect.getsource(_count_classes)])
    for samples in run['splits'].values():
        for sample in samples:
            segment = _key([slic_key, sample['image_sha256']])
            sample['segment_key'] = segment
            sample['feature_key'] = _key([segment, feature_key])
            if run['features'].get('vertical_scales'):
                sample['vertical_key'] = _key([segment, vertical_key])
            sample['target_key'] = _key([segment, target_key, sample['mask_sha256']])


def _path(cache, folder, key, extension):
    return cache / folder / key[:2] / f'{key}.{extension}'


def _share_legacy_file(source, target):
    """Udostępnia gotowy plik pod nowym kluczem bez kolejnej ekstrakcji."""
    if source.is_file() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.hardlink_to(source)
        except FileExistsError:
            pass
        except OSError:
            with temporary_output(target) as temp:
                shutil.copyfile(source, temp)


def _reuse_legacy(cache, sample):
    for folder, key, extension in [('segments', 'segment_key', 'npz'), ('features', 'feature_key', 'joblib')]:
        _share_legacy_file(_path(cache, 'images', sample['cache_key'], extension),
                           _path(cache, folder, sample[key], extension))


def create_run(root, cache, dataset, seed, slic_config, feature_config):
    """Zapisuje skład podziałów, ustawienia i identyfikatory plików na dysku."""
    splits = dataset_splits(root, dataset, seed)
    settings = {'slic': slic_config, 'features': feature_config, 'implementation': implementation_key(feature_config)}
    config_key = _key(settings)
    for samples in splits.values():
        for sample in samples:
            for field in ('image', 'mask'):
                sample[f'{field}_sha256'] = _digest((root / sample[field]).read_bytes())
            sample['cache_key'] = _key([config_key, sample['image_sha256'], sample['mask_sha256']])
    run = {**settings, 'dataset': dataset, 'seed': seed, 'splits': splits,
           'class_names': dataloader.get_labels()}
    legacy_id = _key(run)
    _set_stage_keys(run)
    run_id = _key(run)
    # Zachowaj ścieżkę istniejącego modelu po aktualizacji starego manifestu.
    legacy_manifest = cache / 'runs' / legacy_id / 'manifest.json'
    if legacy_manifest.is_file():
        existing = load_json(legacy_manifest)
        if 'segment_key' not in existing['splits']['train'][0] or existing['splits'] == run['splits']:
            run_id = legacy_id
    run['id'] = run_id
    active = cache / f'active_{dataset}.json'
    if active.is_file():
        previous_id = load_json(active)['id']
        previous = load_json(cache / 'runs' / previous_id / 'manifest.json')
        first = previous['splits']['train'][0]
        if 'segment_key' not in first and previous['implementation'] == run['implementation']:
            _set_stage_keys(previous)
            for samples in previous['splits'].values():
                for sample in samples:
                    _reuse_legacy(cache, sample)
    save_json(cache / 'runs' / run['id'] / 'manifest.json', run)
    return run


def load_run(cache, dataset='full', run_id=None):
    """Otwiera wskazany lub ostatni przygotowany zestaw train i val."""
    if run_id is None:
        active = cache / f'active_{dataset}.json'
        if not active.is_file():
            raise FileNotFoundError(f'Brak gotowych cech dla {dataset}. Uruchom notebook 02.')
        run_id = load_json(active)['id']
    run = load_json(cache / 'runs' / run_id / 'manifest.json')
    if 'segment_key' not in run['splits']['train'][0] and run['implementation'] == implementation_key():
        _set_stage_keys(run)
    return run


def _segment_path(cache, sample):
    if 'segment_key' in sample:
        path = _path(cache, 'segments', sample['segment_key'], 'npz')
        if path.is_file():
            return path
    return _path(cache, 'images', sample['cache_key'], 'npz')


def _table_path(cache, sample):
    if 'feature_key' in sample:
        path = _path(cache, 'features', sample['feature_key'], 'joblib')
        if path.is_file():
            return path
    return _path(cache, 'images', sample['cache_key'], 'joblib')


def read_segments(cache, sample):
    with np.load(_segment_path(cache, sample)) as data:
        return data['segments']


def _count_classes(segments, mask, n_classes):
    """Wiersz to region_id, kolumna to klasa GT w kolejności z get_labels."""
    gt = mask.ravel().astype(np.int64) - 1
    if mask.shape != segments.shape or gt.min() < 0 or gt.max() >= n_classes:
        raise ValueError('Sprawdź rozmiar i zakres etykiet maski GT.')
    pairs = segments.ravel().astype(np.int64) * n_classes + gt
    counts = np.bincount(pairs, minlength=(int(segments.max()) + 1) * n_classes)
    return counts.reshape(-1, n_classes).astype(np.min_scalar_type(int(counts.max())))


def _target_path(cache, sample):
    return _path(cache, 'targets', sample.get('target_key', sample['cache_key']), 'npy')


def read_class_counts(root, cache, sample, n_classes, segments=None):
    """Przy pierwszym użyciu uzupełnia także liczniki dla starszego cache."""
    path = _target_path(cache, sample)
    if path.is_file():
        return np.load(path, allow_pickle=False)
    if segments is None:
        segments = read_segments(cache, sample)
    counts = _count_classes(segments, read_mask(root, sample), n_classes)
    with temporary_output(path) as temp, temp.open('wb') as file:
        np.save(file, counts, allow_pickle=False)
    return counts


def prepare_split(root, cache, run, split, indices=None):
    """Uzupełnia brakujące mapy, cechy i liczniki GT. Zwraca liczbę uzupełnionych zdjęć."""
    current_code = run['implementation'] == implementation_key(run['features'])
    if current_code and 'segment_key' not in run['splits'][split][0]:
        _set_stage_keys(run)

    samples = run['splits'][split]
    if indices is not None:
        samples = [samples[index] for index in indices]
    updated = 0
    for sample in tqdm(samples, desc=f'Ekstrakcja · {split}', unit='zdj.'):
        if 'segment_key' in sample:
            _reuse_legacy(cache, sample)
        have_map = _segment_path(cache, sample).is_file()
        have_table = _table_path(cache, sample).is_file()
        have_counts = _target_path(cache, sample).is_file()
        vertical_path = _path(cache, 'vertical', sample['vertical_key'], 'joblib') if 'vertical_key' in sample else None
        need_vertical = vertical_path is not None and not vertical_path.is_file()
        if have_map and have_table and have_counts and not need_vertical:
            continue
        if not current_code and (need_vertical or not (have_map and have_table)):
            raise ValueError('Do uzupełnienia cech tego zestawu użyj wersji ekstrakcji z treningu.')

        image = None
        if have_map:
            segments = read_segments(cache, sample)
        else:
            image = read_image(root, sample)
            segments = segmentation.segment_image(image, run['slic']).astype(np.int32)
            path = _path(cache, 'segments', sample['segment_key'], 'npz')
            with temporary_output(path) as temp, temp.open('wb') as file:
                np.savez_compressed(file, segments=segments)

        if image is None and (not have_table or need_vertical):
            image = read_image(root, sample)
        if not have_table:
            table = features.extract_superpixel_features(image, segments, config=vertical_context.base_config(run['features']))
            path = _path(cache, 'features', sample['feature_key'], 'joblib')
            with temporary_output(path) as temp:
                joblib.dump(table, temp, compress=1)
        if need_vertical:
            vertical = vertical_context.vertical_features(image, segments, run['features']['vertical_scales'])
            with temporary_output(vertical_path) as temp:
                joblib.dump(vertical, temp, compress=1)
        if not have_counts:
            read_class_counts(root, cache, sample, len(run['class_names']), segments)
        updated += 1
    return updated


def read_table(cache, run, split, index, columns=None):
    """Łączy cechy i etykiety po region_id. Samo purity wymaga tylko liczników GT."""
    sample = run['splits'][split][index]
    counts_path = _target_path(cache, sample)
    targets = {'label', 'purity'}
    need_targets = columns is None or bool(targets.intersection(columns))
    counts = np.load(counts_path) if need_targets and counts_path.is_file() else None
    if counts is not None and columns is not None and set(columns) <= targets:
        counts = counts[counts.sum(axis=1) > 0]
        table = pd.DataFrame(index=range(len(counts)))
    else:
        path = _table_path(cache, sample)
        if need_targets and counts is None:
            # Stara tabela zawiera label i purity konkretnej maski.
            path = _path(cache, 'images', sample['cache_key'], 'joblib')
            if not path.is_file():
                raise FileNotFoundError('Uzupełnij etykiety dla tej maski w notebooku 02.')
        table = joblib.load(path)
        if 'vertical_key' in sample and (columns is None or any(c.startswith('vertical_') for c in columns)):
            vertical = joblib.load(_path(cache, 'vertical', sample['vertical_key'], 'joblib'))
            table = vertical_context.add_vertical_columns(table, vertical)
        if counts is not None:
            counts = counts[table['region_id']]
    if counts is not None:
        if columns is None or 'label' in columns:
            table['label'] = counts.argmax(axis=1) + 1
        if columns is None or 'purity' in columns:
            table['purity'] = (counts.max(axis=1) / counts.sum(axis=1)).astype(np.float32)

    metadata = {'split': split, 'image_index': index, 'image_id': sample['image_id'],
                'image_key': sample['image_key']}
    for name in reversed(metadata):
        if columns is None or name in columns:
            table.insert(0, name, metadata[name])
    return table if columns is None else table[columns]


def load_features(cache, run, split, columns=None):
    """Łączy tabele wybranego podziału, opcjonalnie tylko podane kolumny."""
    indices = range(len(run['splits'][split]))
    return pd.concat(
        (read_table(cache, run, split, i, columns) for i in tqdm(indices, desc=f'Odczyt · {split}', unit='zdj.')),
        ignore_index=True,
    )
