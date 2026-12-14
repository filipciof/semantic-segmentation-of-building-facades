"""Galeria zdjęć bez GT. Wyniki są niezależne od indeksów treningowych z 24."""

from pathlib import Path

import joblib
import numpy as np

from .cache import temporary_output
from .data import file_hash
from .predictor import model_signature, predict_facade, read_rgb


def _cache_path(path, folder):
    source = Path(__file__).parent
    modules = ['predictor', 'segmentation', 'features', 'auto_context', 'spatial_context',
               'window_layout', 'graph', 'training', 'config']
    version = joblib.hash((file_hash(path), model_signature(folder),
                           [file_hash(source / f'{name}.py') for name in modules]))
    return folder.parent / '.slic_examples' / f'{version}.npz'


def predict_example(path, folder, refresh=False):
    """Przelicza zdjęcie po zmianie obrazu, modeli lub kodu ekstrakcji."""
    path, folder = Path(path), Path(folder)
    target = _cache_path(path, folder)
    if refresh or not target.is_file():
        mask = predict_facade(path, model_dir=folder)
        with temporary_output(target) as tmp:
            np.savez_compressed(tmp, mask=mask)
    with np.load(target) as file:
        return read_rgb(path), file['mask']


def example_stages(path, folder):
    """Zwraca RGB i cztery maski do porównania w notebooku 26."""
    path, folder = Path(path), Path(folder)
    cache = _cache_path(path, folder)
    target = cache.parent / 'stages' / cache.name
    if not target.is_file():
        result = predict_facade(path, model_dir=folder, return_steps=True)
        masks = {key: result[key] for key in ('cb1', 'cb2', 'graph', 'final')}
        with temporary_output(target) as tmp:
            np.savez_compressed(tmp, **masks)
        return {'image': result['image'], **masks}
    with np.load(target) as file:
        return {'image': read_rgb(path), **dict(file)}
