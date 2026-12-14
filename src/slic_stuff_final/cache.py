"""Czytelne ścieżki i wznawianie obliczeń finalnego pipeline'u."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from uuid import uuid4

import numpy as np

from src.dataloader import convert_mask
from .config import model_plan
from .data import dataset_splits, training_folds


@contextmanager
def temporary_output(path):
    """Przenosi gotowy plik na miejsce dopiero po poprawnym zapisie."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        tmp = Path(file.name)
    try:
        yield tmp
        if not tmp.stat().st_size:
            raise ValueError(f'Pusty wynik dla {path.name}.')
        # W Windows indeks może być chwilowo zajęty przez inny proces.
        for delay in (0.05, 0.1, 0.25, 0.5, 1, None):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                if delay is None:
                    raise
                sleep(delay)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with temporary_output(path) as tmp:
        tmp.write_text(text, encoding='utf8')


def load_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def _relative_key(relative):
    path = Path(relative)
    if path.anchor or '..' in path.parts or not path.name:
        raise ValueError('Podaj ścieżkę pliku względem .slic_final.')
    return path.as_posix()


def _stage_inputs(config, splits, folds):
    """Każdy etap zależy wyłącznie od swoich ustawień i wymienionych poprzedników."""
    samples = [s for part in splits.values() for s in part]
    images = [(s['image_key'], s['image_sha256']) for s in samples]
    masks = [s['mask_sha256'] for s in samples]
    labels = convert_mask(np.arange(256, dtype=np.uint8)).tolist()
    groups = {name: [s['image_key'] for s in part] for name, part in splits.items()}
    metrics = config['evaluation']
    return {
        'segments': ([], [images, groups, config['slic']]),
        'targets': (['segments'], [masks, labels, config['data']['classes']]),
        'oracle': (['targets'], [folds['oracle'].tolist(), metrics['minority_threshold'],
                                metrics['purity_thresholds']]),
        'features': (['segments'], config['features']),
        'catboost_1': (['features', 'targets'], [folds['fold'].tolist(), config['training'], config['catboost_1']]),
        'auto_context': (['catboost_1'], config['auto_context']),
        'catboost_2': (['auto_context'], [config['training'], config['catboost_2']]),
        'postprocessing': (['catboost_2'], config['postprocessing']),
        'predictions': (['postprocessing'], None),
        'metrics': (['predictions', 'targets'], metrics),
    }


def _create_folders(folder, splits):
    for group in ('segments', 'targets', 'features/base', 'features/auto_context', 'predictions',
                  'probabilities/catboost_1', 'probabilities/catboost_2'):
        for split in splits:
            (folder / group / split).mkdir(parents=True, exist_ok=True)
    for group in ('features/auto_context/train_oof', 'probabilities/catboost_1/train_oof',
                  'models/catboost_1', 'models/catboost_2', 'postprocessing',
                  'results/oracle', 'results/metrics', 'results/confusion_matrices',
                  'results/feature_importance', 'results/training_history'):
        (folder / group).mkdir(parents=True, exist_ok=True)


class Cache:
    """Przechowuje postęp etapów. Zmiana ustawień unieważnia tylko zależne wyniki."""

    def __init__(self, folder, stages, rebuild=()):
        self.folder = folder
        self.state = {}
        self.reset = []
        unknown = set(rebuild) - stages.keys()
        if unknown:
            raise ValueError(f'Nieznane etapy do przeliczenia {sorted(unknown)}.')
        for name, (parents, settings) in stages.items():
            versions = [self.state[parent]['version'] for parent in parents]
            text = json.dumps([settings, versions], sort_keys=True, allow_nan=False)
            key = hashlib.sha256(text.encode()).hexdigest()
            path = self._index(name)
            old = load_json(path) if path.is_file() else {}
            if old.get('key') != key or name in rebuild:
                if old:
                    self.reset.append(name)
                old = {'key': key, 'version': uuid4().hex, 'files': {}}
                save_json(path, old)
            self.state[name] = old

    def _index(self, stage):
        return self.folder / '.state' / f'{stage}.json'

    def ready(self, stage, relative):
        """Sprawdza wpis w bieżącym indeksie oraz obecność i rozmiar pliku."""
        key = _relative_key(relative)
        info = self.state[stage]['files'].get(key)
        path = self.folder / key
        if not info or not path.is_file():
            return False
        stat = path.stat()
        return info == [stat.st_size, stat.st_mtime_ns]

    def read(self, stage, relative):
        """Zwraca ścieżkę tylko do gotowego wyniku bieżącej konfiguracji."""
        if not self.ready(stage, relative):
            raise FileNotFoundError(f'Brak aktualnego wyniku {relative}. Uruchom etap {stage}.')
        return self.folder / relative

    @contextmanager
    def output(self, stage, relative):
        """Po udanym zapisie oznacza pojedynczy wynik jako gotowy."""
        key = _relative_key(relative)
        path = self.folder / key
        state = self.state[stage]
        with temporary_output(path) as tmp:
            yield tmp
        stat = path.stat()
        state['files'][key] = [stat.st_size, stat.st_mtime_ns]
        save_json(self._index(stage), state)

    def count(self, stage, prefix):
        return sum(self.ready(stage, key) for key in self.state[stage]['files'] if key.startswith(prefix))


def prepare_run(root, config, rebuild=()):
    """Tworzy katalog finalny i zwraca cache, podział zdjęć i tabelę foldów."""
    folder = Path(root) / 'datasets' / '.slic_final'
    splits = dataset_splits(Path(root), config['data'])
    folds = training_folds(splits['train'], config)
    plan = model_plan(config)
    if not config['catboost_2']['members'] or len({m['name'] for m in plan}) != len(plan):
        raise ValueError('Podaj różne pary głębokości i seeda dla drugiego CatBoosta.')

    cache = Cache(folder, _stage_inputs(config, splits, folds), rebuild)
    _create_folders(folder, splits)
    save_json(folder / 'config.json', config)
    save_json(folder / 'splits.json', splits)
    with temporary_output(folder / 'folds.csv') as tmp:
        folds.to_csv(tmp, index=False, encoding='utf8')
    return cache, splits, folds
