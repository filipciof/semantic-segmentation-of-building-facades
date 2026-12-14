"""Indeks plików CMP, podział zdjęć i próba do oceny Oracle."""

import hashlib
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import KFold, train_test_split

from src.dataloader import convert_mask


def file_hash(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def dataset_splits(root, settings):
    """Odtwarza kolejność z dataloadera. W indeksie zapisuje ścieżki względne."""
    samples = []
    for group in settings['groups']:
        folder = root / 'datasets' / f'CMP_facade_DB_{group}' / group
        for image in sorted(folder.iterdir()):
            if not image.is_file() or image.suffix.lower() != '.jpg':
                continue
            mask = image.with_suffix('.png')
            if not mask.is_file():
                raise FileNotFoundError(f'Brak maski dla {group}/{image.name}.')
            samples.append({
                'image_id': len(samples), 'image_key': f'{group}/{image.name}',
                'image': image.relative_to(root).as_posix(), 'mask': mask.relative_to(root).as_posix(),
                'image_sha256': file_hash(image), 'mask_sha256': file_hash(mask),
            })

    seed, test_size = settings['seed'], settings['test_size']
    train_val, test = train_test_split(samples, test_size=test_size, random_state=seed)
    train, val = train_test_split(train_val, test_size=settings['val_size'] / (1 - test_size),
                                  random_state=seed)
    splits = {'train': train, 'val': val, 'test': test}
    seen = set()
    for name, part in splits.items():
        hashes = {s['image_sha256'] for s in part}
        if seen & hashes:
            raise ValueError(f'Identyczne zdjęcie występuje w {name} i w innym zbiorze.')
        seen.update(hashes)
    return splits


def training_folds(train, config):
    """Przypisuje całe zdjęcia do foldów pierwszego modelu i losuje próbę Oracle."""
    seed = config['data']['seed']
    n_folds = config['catboost_1']['folds']
    n_oracle = config['evaluation']['oracle_images']
    groups, inverse = np.unique([s['image_sha256'] for s in train], return_inverse=True)
    by_group = np.empty(len(groups), dtype=int)
    for fold, (_, held) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(groups), 1):
        by_group[held] = fold

    if not 0 < n_oracle <= len(train):
        raise ValueError('Liczba zdjęć dla Oracle musi mieścić się w rozmiarze train.')
    oracle = np.zeros(len(train), dtype=bool)
    oracle[np.random.default_rng(seed).choice(len(train), n_oracle, replace=False)] = True
    return pd.DataFrame({
        'image_index': np.arange(len(train)),
        'image_id': [s['image_id'] for s in train],
        'image_key': [s['image_key'] for s in train],
        'fold': by_group[inverse],
        'oracle': oracle,
    })


def _read(root, sample, field):
    content = (root / sample[field]).read_bytes()
    if hashlib.sha256(content).hexdigest() != sample[f'{field}_sha256']:
        raise ValueError(f"Plik {sample[field]} zmienił się. Uruchom ponownie przygotowanie danych.")
    with Image.open(BytesIO(content)) as image:
        return np.array(image.convert('RGB') if field == 'image' else image)


def read_image(root, sample):
    """Odczytuje oryginalny obraz RGB w jego własnej rozdzielczości."""
    return _read(root, sample, 'image')


def read_mask(root, sample):
    """Zamienia etykiety oryginalnej maski na klasy 1–8."""
    return convert_mask(_read(root, sample, 'mask'))


def sample_path(group, split, sample, suffix='.npz'):
    """Zachowuje nazwę pliku i grupę base lub extended."""
    return Path(group) / split / Path(sample['image_key']).with_suffix(suffix)


def read_segments(cache, split, sample):
    with np.load(cache.read('segments', sample_path('segments', split, sample))) as saved:
        return saved['segments']


def read_prediction(cache, split, sample, *, region_labels=False):
    """Zwraca maskę klas 1–8 lub etykiety w kolejności region_id."""
    path = cache.read('predictions', sample_path('predictions', split, sample))
    with np.load(path) as saved:
        if saved['image_key'].item() != sample['image_key']:
            raise ValueError('Predykcja dotyczy innego zdjęcia.')
        return saved['labels' if region_labels else 'mask']


def read_counts(cache, split, sample):
    """Wiersz to identyfikator regionu, kolumny to liczby pikseli klas 1–8."""
    with np.load(cache.read('targets', sample_path('targets', split, sample))) as saved:
        return saved['counts']


def region_targets(counts):
    """Zwraca klasę dominującą oraz udział jej pikseli w regionie."""
    return counts.argmax(axis=1) + 1, counts.max(axis=1) / counts.sum(axis=1)


def read_features(cache, split, sample):
    """Cechy jednego zdjęcia wraz z region_id, bez pól wyliczanych z maski."""
    path = sample_path('features/base', split, sample, '.joblib')
    return joblib.load(cache.read('features', path))


def read_table(cache, splits, folds, split, index, with_targets=False):
    """Dołącza metadane do cech zdjęcia. Etykiety GT są opcjonalne."""
    sample = splits[split][index]
    table = read_features(cache, split, sample)
    if with_targets:
        counts = read_counts(cache, split, sample)
        ids = table['region_id'].to_numpy()
        label, purity = region_targets(counts[ids])
        table['label'] = label
        table['purity'] = purity.astype(np.float32)
    metadata = {
        'split': split, 'image_index': index, 'image_id': sample['image_id'],
        'image_key': sample['image_key'], 'fold': int(folds.iloc[index]['fold']) if split == 'train' else None,
    }
    for name, value in reversed(metadata.items()):
        table.insert(0, name, value)
    return table
