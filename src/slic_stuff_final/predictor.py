"""Segmentacja pojedynczego zdjęcia zapisanymi modelami z notebooka 24."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from PIL import Image, ImageOps

from .auto_context import extract_context
from .cache import load_json
from .config import model_plan
from .features import extract_image_features
from .graph import build_graph, smooth
from .segmentation import segment_image
from .training import predict_probabilities


DEFAULT_DIR = Path(__file__).resolve().parents[2] / 'datasets' / '.slic_final'


def model_files(folder):
    """Pliki potrzebne do predykcji, bez masek i tablic z danymi treningowymi."""
    folder = Path(folder)
    config = load_json(folder / 'config.json')
    paths = ['config.json', 'features/auto_context/window_ranges.json',
             'postprocessing/graph.json', 'postprocessing/class_multipliers.json']
    return paths + [f"models/{m['stage']}/{m['name']}.cbm" for m in model_plan(config)]


def model_signature(folder):
    return tuple((name, (folder / name).stat().st_mtime_ns) for name in model_files(folder))


@lru_cache(maxsize=1)
def _load_models(folder, signature):
    """Przy kolejnych zdjęciach wykorzystuje już wczytane modele."""
    config = load_json(folder / 'config.json')
    aspect = load_json(folder / 'features/auto_context/window_ranges.json')['all_train']
    graph = load_json(folder / 'postprocessing/graph.json')
    weights = load_json(folder / 'postprocessing/class_multipliers.json')
    classes = config['data']['classes']
    groups = {'catboost_1': [], 'catboost_2': []}
    for spec in model_plan(config):
        path = folder / 'models' / spec['stage'] / (spec['name'] + '.cbm')
        groups[spec['stage']].append(CatBoostClassifier().load_model(str(path)))
    return config, aspect, graph, [weights[c] for c in classes], groups


def _average(models, table, n_classes):
    columns = table.columns.tolist()
    if any(model.feature_names_ != columns for model in models):
        raise ValueError('Kolejność cech różni się od tej zapisanej w modelu.')
    pool = Pool(table)
    total = np.zeros((len(table), n_classes), dtype=np.float64)
    for model in models:
        total += predict_probabilities(model, pool, n_classes)
    return (total / len(models)).astype(np.float32)


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert('RGB'))


def predict_facade(path, *, model_dir=DEFAULT_DIR, return_steps=False):
    """Zwraca maskę uint8 z klasami 1–8 w rozdzielczości zdjęcia po uwzględnieniu EXIF."""
    image = read_rgb(path)
    folder = Path(model_dir).resolve()
    config, aspect, graph, factors, groups = _load_models(folder, model_signature(folder))
    n_classes = len(config['data']['classes'])
    segments = segment_image(image, config['slic'])
    base = extract_image_features(image, segments, config['features']).set_index('region_id')
    first = _average(groups['catboost_1'], base, n_classes)
    context = extract_context(image, segments, first, aspect, config).set_index('region_id')
    features = pd.concat([base, context], axis=1, verify_integrity=True)
    second = _average(groups['catboost_2'], features, n_classes)
    smoothed = smooth(build_graph(image, segments, second), **graph)

    def mask(scores):
        return (scores.argmax(axis=1) + 1).astype(np.uint8)[segments]

    final = mask(smoothed * factors)
    if return_steps:
        return dict(image=image, segments=segments, cb1=mask(first), cb2=mask(second),
                    graph=mask(smoothed), final=final)
    return final
