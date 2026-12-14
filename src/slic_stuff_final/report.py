"""Odczyt gotowych wyników z 24. Ten moduł nie rozpoczyna treningu ani strojenia."""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .cache import Cache, load_json
from .config import model_plan
from .data import read_counts, read_image, read_mask, read_prediction, read_segments
from .evaluation import FINAL_MATRICES, class_iou, load_final_scores, pixel_confusion
from .graph import build_graph, smooth
from .postprocessing import RESULTS, load_correction
from .training import read_probabilities


def _arrays(path):
    with np.load(path) as saved:
        return dict(saved)


def miou(matrix):
    """Średnia po klasach obecnych w GT lub w predykcji, w procentach."""
    return float(100 * np.nanmean(class_iou(matrix)))


class Results(Cache):
    """Otwiera istniejące indeksy bez uruchamiania prepare_run z notebooka 24."""

    def __init__(self, root):
        self.root = Path(root)
        self.folder = self.root / 'datasets' / '.slic_final'
        self.state = {f.stem: load_json(f) for f in (self.folder / '.state').glob('*.json')}
        if not self.state or not self.ready('metrics', FINAL_MATRICES):
            raise FileNotFoundError('Brak gotowego podsumowania. Dokończ sekcję 9 notebooka 24.')
        self.config = load_json(self.folder / 'config.json')
        self.classes = self.config['data']['classes']
        self.splits = load_json(self.folder / 'splits.json')
        self.oracle = load_json(self.read('oracle', 'results/oracle/summary.json'))
        self.final = _arrays(self.read('metrics', FINAL_MATRICES))
        self.validation = _arrays(self.read('postprocessing', RESULTS))
        self.scores, self.iou = load_final_scores(self)
        self.scores['miou_no_bg'] = self.iou.drop(index='background').mean()
        self.base = load_json(self.read('features', 'features/base_columns.json'))
        self.ac = load_json(self.read('auto_context', 'features/auto_context_columns.json'))
        self.correction = load_correction(self, self.classes)
        self.history = {}
        self.importance = {}
        for stage in ('catboost_1', 'catboost_2'):
            columns = {}
            for spec in model_plan(self.config):
                if spec['stage'] != stage:
                    continue
                name = spec['name']
                self.history[name] = load_json(self.read(stage, f'results/training_history/{stage}/{name}.json'))
                path = self.read(stage, f'results/feature_importance/{stage}/{name}.csv')
                columns[name] = pd.read_csv(path, index_col='feature')['importance']
            self.importance[stage] = pd.DataFrame(columns)

        for split, samples in self.splits.items():
            if self.final[f'{split}_keys'].tolist() != [s['image_key'] for s in samples]:
                raise ValueError(f'Kolejność zdjęć w macierzach i splits.json różni się dla {split}.')

    def output(self, *args, **kwargs):
        raise RuntimeError('Raport otwarto tylko do odczytu.')

    def sample(self, split, index):
        """Zdjęcie, GT, wynik i mapa regionów o tych samych wymiarach."""
        sample = self.splits[split][index]
        return dict(key=sample['image_key'], image=read_image(self.root, sample),
                    gt=read_mask(self.root, sample), final=read_prediction(self, split, sample),
                    segments=read_segments(self, split, sample))

    def _stages(self, split, index, image, segments):
        sample = self.splits[split][index]
        part = 'train_oof' if split == 'train' else split
        p1 = read_probabilities(self, part, sample, classes=self.classes)
        p2 = read_probabilities(self, split, sample, classes=self.classes, stage='catboost_2')
        correction = self.correction
        if split == 'val':
            fold = self.validation['fold_id'][index]
            correction = load_correction(self, self.classes, f'postprocessing/folds/fold_{fold:02d}')
        graph = smooth(build_graph(image, segments, p2), **correction['graph'])
        stages = [p1, p2, graph, graph * correction['factors']]
        return [(p.argmax(axis=1) + 1).astype(np.uint8) for p in stages]

    def evolution(self, split, index):
        """Odtwarza etapy wyłącznie z zapisanych prawdopodobieństw i geometrii."""
        item = self.sample(split, index)
        regions = item['segments']
        labels = self._stages(split, index, item['image'], regions)
        if not np.array_equal(item['final'], labels[-1][regions]):
            raise ValueError('Odtworzona korekta różni się od maski z 24.')
        for name, values in zip(['cb1', 'cb2', 'graph'], labels):
            item[name] = values[regions]
        return item

    def _test_matrices(self, index, sample):
        image = read_image(self.root, sample)
        segments = read_segments(self, 'test', sample)
        labels = self._stages('test', index, image, segments)
        counts = read_counts(self, 'test', sample)
        return np.stack([pixel_confusion(y, counts) for y in labels])

    def stage_scores(self, n_jobs=2):
        """Sumuje macierze zdjęć przed obliczeniem mIoU każdego etapu."""
        first = self.read('catboost_1', 'results/confusion_matrices/catboost_1.npz')
        with np.load(first) as saved:
            val = [saved['val']]
        val += [self.validation[name].sum(axis=0) for name in ('raw', 'adaptive', 'corrected')]
        test = Parallel(n_jobs=n_jobs, prefer='threads')(
            delayed(self._test_matrices)(i, s) for i, s in enumerate(self.splits['test'])
        )
        test = np.stack(test)
        if not np.array_equal(test[:, -1], self.final['test_by_image']):
            raise ValueError('Odtworzone macierze testowe różnią się od wyników z 24.')
        return pd.DataFrame({'Val': list(map(miou, val)), 'Test': list(map(miou, test.sum(axis=0)))},
                            index=['CatBoost 1', 'CatBoost 2 + AC', 'Graf adaptacyjny', 'Mnożniki klas'])

    def ranking(self, split='test'):
        scores = [miou(cm) for cm in self.final[f'{split}_by_image']]
        return pd.Series(scores, name='mIoU [%]').sort_values()

    def training_table(self):
        rows = []
        for name, h in self.history.items():
            rows.append([name, h['trained'], h['selected'], h['val_f1'] * 100,
                         h['val_miou'] * 100, h['seconds'] / 60])
        columns = ['Model', 'Wytrenowane', 'Zapisane', 'Maks. F1 val [%]', 'mIoU val [%]', 'Minuty']
        return pd.DataFrame(rows, columns=columns).set_index('Model')

    def group_importance(self):
        """Grupuje cechy według ich źródła, po uśrednieniu ważności w każdym etapie."""
        def group(name):
            if name in self.ac:
                if name.startswith('p_'):
                    return 'Prawdopodobieństwa CB1'
                if name.startswith('neighbor_'):
                    return 'Sąsiedzi I i II stopnia'
                if name.startswith('context_'):
                    return 'Pasy i trzy skale'
                return 'Rzędy okien i struktura fasady'
            if name.startswith(('lab_', 'contrast_l_', 'contrast_a_', 'contrast_b_')):
                return 'Kolor i kontrast'
            if name.startswith(('center_', 'relative_area', 'bbox_', 'region_')):
                return 'Położenie i geometria'
            if name.startswith(('context_', 'contrast_neighbor', 'neighbor_boundary', 'vertical_')):
                return 'Otoczenie i ciągłość pionowa'
            return 'Tekstura i krawędzie'

        table = pd.DataFrame({key: frame.mean(axis=1) for key, frame in self.importance.items()})
        return table.fillna(0).groupby(group, sort=False).sum()
