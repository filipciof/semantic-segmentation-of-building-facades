"""Zapis wyników CatBoosta dla regionów i odtwarzanie map pikselowych."""

from pathlib import Path

import numpy as np

from .feature_cache import read_table, temporary_output


def probability_path(folder, sample):
    """Zachowuje nazwę zdjęcia i jego grupę, np. base/cmp_b0001.npz."""
    return folder / Path(sample['image_key']).with_suffix('.npz')


def cache_probabilities(folder, cache, run, split, index, model):
    """Zapisuje wyniki jednego zdjęcia. Zwraca True po utworzeniu pliku."""
    path = probability_path(folder, run['splits'][split][index])
    if path.is_file():
        return False

    columns = list(model.feature_names_)
    table = read_table(cache, run, split, index, ['region_id', *columns])
    x = table[columns]
    class_ids = np.asarray(model.classes_, dtype=np.intp)
    class_names = np.asarray(run['class_names'])[class_ids - 1]
    probabilities = model.predict_proba(x)
    prediction = model.predict(x).ravel().astype(np.intp)

    with temporary_output(path) as temp, temp.open('wb') as file:
        np.savez_compressed(file, region_id=table['region_id'].to_numpy(),
                            probabilities=probabilities, class_ids=class_ids,
                            class_names=class_names, prediction=prediction)
    return True


def read_probabilities(folder, sample):
    """Wczytuje wyniki jednego zdjęcia do słownika tablic NumPy."""
    with np.load(probability_path(folder, sample), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def pixel_rows(segments, region_ids):
    """Dla każdego piksela wskazuje wiersz tabeli jego superpiksela."""
    lookup = np.full(max(segments.max(), region_ids.max()) + 1, -1, dtype=np.intp)
    lookup[region_ids] = np.arange(len(region_ids))
    rows = lookup[segments]
    if (rows < 0).any():
        raise ValueError('Mapa SLIC zawiera region bez zapisanej predykcji.')
    return rows
