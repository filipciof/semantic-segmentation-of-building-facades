"""Galerie porównawcze w notebooku 26."""

from html import escape
from io import BytesIO
from pathlib import Path
from random import choice

import cv2
import ipywidgets as widgets
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from . import plots
from .evaluation import class_iou, pixel_scores
from .gallery import example_stages


STAGES = {
    'cb1': 'CatBoost 1',
    'cb2': 'CatBoost 2 + AC',
    'graph': 'Po grafie',
    'final': 'Po mnożnikach',
}
IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def percent(value):
    if value is None or not np.isfinite(value):
        return '—'
    return f'{100 * value:.2f}%'.replace('.', ',')


def photo_scores(data, minority):
    """Metryki pojedynczego zdjęcia liczone z masek w pełnej rozdzielczości."""
    n = len(minority)
    rows = (data['gt'].astype(np.int32) - 1) * n
    scores = {}
    for key in STAGES:
        pairs = rows + data[key] - 1
        matrix = np.bincount(pairs.ravel(), minlength=n*n).reshape(n, n)
        iou = class_iou(matrix)
        scores[key] = pixel_scores(matrix, minority)
        scores[key]['iou'] = iou
        scores[key]['no_bg'] = np.nanmean(iou[1:]) if np.isfinite(iou[1:]).any() else None
    return scores


def _score_table(ax, scores, classes, per_class):
    """Wyróżniamy najlepsze mIoU albo najwyższe IoU w każdej kolumnie."""
    ax.axis('off')
    ax.set(xlim=(0, 1), ylim=(0, 5))
    if per_class:
        headings = classes
        values = np.array([s['iou'] for s in scores.values()])
    else:
        headings = ['mIoU', 'Trafność pikseli', 'mIoU klas rzadszych', 'mIoU klas częstszych', 'mIoU bez tła']
        cols = ['miou', 'pixel_accuracy', 'miou_minority', 'miou_majority', 'no_bg']
        values = np.array([[s[c] for c in cols] for s in scores.values()], dtype=float)

    x = .19 + .81 * (np.arange(len(headings)) + .5) / len(headings)
    ax.text(.005, 4.5, 'IoU klas' if per_class else 'Etap', va='center', color=plots.GRAY)
    for pos, title in zip(x, headings):
        ax.text(pos, 4.5, title, ha='center', va='center', color=plots.GRAY, size=9.6)
    ax.axhline(4, color=plots.GRID, lw=1)
    best = (values > 0) & (values == np.max(np.where(np.isnan(values), -np.inf, values), axis=0))
    if not per_class:
        best[:, 1:] = False
    for i, stage in enumerate(STAGES.values()):
        y = 3.5 - i
        ax.text(.005, y, stage, va='center', color=plots.INK, size=10)
        for pos, value, highlight in zip(x, values[i], best[i]):
            ax.text(pos, y, percent(value), va='center', ha='center', size=10,
                    color=plots.BLUE if highlight else plots.INK, weight='bold' if highlight else 'normal')


def comparison_png(data, classes, title, scores=None, focus='all', per_class=False):
    """Rysuje sześć paneli dla CMP lub zdjęcie i cztery maski dla własnego pliku."""
    width, gap, head, margin = 13, .15, .41, .12
    has_gt = scores is not None
    ratio = data['image'].shape[0] / data['image'].shape[1]
    if focus != 'all':
        cols, rows, left_scale = 2, 1, 1
    else:
        cols, rows, left_scale = 3, 2, 1 if has_gt else 1.4
    cell_w = (width - 2 * margin - (cols - 1) * gap) / (cols - 1 + left_scale)
    cell_h = min(cell_w * ratio, 5.9 if rows == 1 else 4.1)
    grid_h = rows * (cell_h + head)
    footer = 2.45 if has_gt else .5
    height = grid_h + footer
    fig = Figure(figsize=(width, height), dpi=112, facecolor='white')

    def panel(key, row, col, span=1):
        x = 0 if col == 0 else (left_scale + col - 1) * cell_w + col * gap
        w = cell_w * left_scale if col == 0 else cell_w
        available = span * (cell_h + head) - head
        h = min(w * ratio, available)
        y = height - (row + span) * (cell_h + head) + (available - h) / 2
        ax = fig.add_axes([(x + margin) / width, y / height, w / width, h / height])
        values = data[key]
        # Zmniejszamy jedynie podgląd dużych zdjęć. W maskach zachowujemy numery klas.
        if values.shape[1] > 2 * w * fig.dpi:
            size = round(w * fig.dpi), max(1, round(w * fig.dpi * ratio))
            method = cv2.INTER_AREA if key == 'image' else cv2.INTER_NEAREST_EXACT
            values = cv2.resize(values, size, interpolation=method)
        if key == 'image':
            ax.imshow(values)
            label = title
        else:
            ax.imshow(values, cmap=plots.MASK, vmin=1, vmax=len(classes), interpolation='nearest')
            label = 'Maska GT' if key == 'gt' else STAGES[key]
            if has_gt and key in STAGES:
                label += '  ·  ' + percent(scores[key]['miou'])
        ax.set_title(label, loc='left', fontsize=11, pad=6, color=plots.INK)
        ax.axis('off')

    if focus != 'all':
        panel('gt' if focus == 'gt' else 'image', 0, 0)
        panel('final' if focus == 'gt' else focus, 0, 1)
    elif has_gt:
        for i, key in enumerate(['image', 'gt', *STAGES]):
            panel(key, i // 3, i % 3)
    else:
        panel('image', 0, 0, span=2)
        for i, key in enumerate(STAGES):
            panel(key, i // 2, i % 2 + 1)

    plots._legend(fig, classes)
    fig.legends[0].set_bbox_to_anchor((.5, (footer - .44) / height))
    if has_gt:
        table = fig.add_axes([margin / width, .04 / height, 1 - 2 * margin / width, 1.83 / height])
        _score_table(table, scores, classes, per_class)

    buffer = BytesIO()
    FigureCanvasAgg(fig).print_png(buffer, pil_kwargs={'compress_level': 3})
    fig.clear()
    return buffer.getvalue()


def _row(*items):
    return widgets.HBox(items, layout=widgets.Layout(flex_flow='row wrap', align_items='center'))


def _button(text, width, tooltip):
    return widgets.Button(description=text, tooltip=tooltip, layout=widgets.Layout(width=width))


class Gallery:
    """Dwie niezależne galerie z nawigacją i powiększeniem wybranego etapu."""

    def __init__(self, report, *, split='test', index=27, examples=None, filename=None):
        self.report = report
        self.examples = Path(examples) if examples is not None else None
        self.data = None
        self.scores = None
        self._updating = False
        self.picture = widgets.Image(format='png', layout=widgets.Layout(
            width='100%', max_width='1456px', height='auto', display='none'))
        self.status = widgets.HTML()
        self.select = widgets.Dropdown(layout=widgets.Layout(width='345px', max_width='100%'))
        self.previous = _button('←', '42px', 'Poprzednie zdjęcie')
        self.next = _button('→', '42px', 'Następne zdjęcie')
        self.random = _button('Losuj', '78px', 'Inne losowe zdjęcie')
        navigation = [self.previous, self.select, self.next, self.random]
        views = [('Wszystkie etapy', 'all')] + [('RGB  ·  ' + label, key) for key, label in STAGES.items()]
        if self.examples is None:
            self.split = widgets.ToggleButtons(options=[('Val', 'val'), ('Test', 'test')],
                                               value=split, style={'button_width': '68px'})
            self.order = widgets.Dropdown(options=[('Numer zdjęcia', 'id'), ('Najwyższe mIoU', 'best'),
                                                   ('Najniższe mIoU', 'worst')],
                                          layout=widgets.Layout(width='176px'))
            self.metrics = widgets.ToggleButtons(options=[('Podsumowanie', False), ('IoU klas', True)],
                                                 style={'button_width': '126px'})
            navigation = [self.split, *navigation, self.order]
            views.append(('GT  ·  Po mnożnikach', 'gt'))
            self.split.observe(self._change_split, names='value')
            self.order.observe(lambda _: self._populate(), names='value')
            self.metrics.observe(self._draw, names='value')
        else:
            self.refresh = _button('Odśwież listę', '130px', 'Ponowne odczytanie folderu ze zdjęciami')
            self.refresh.on_click(lambda _: self._populate(self.select.value))
            navigation.append(self.refresh)

        self.view = widgets.Dropdown(options=views, description='Widok',
                                     style={'description_width': 'initial'},
                                     layout=widgets.Layout(width='285px'))
        self.view.observe(self._draw, names='value')
        self.select.observe(self._load, names='value')
        self.previous.on_click(lambda _: self._move(-1))
        self.next.on_click(lambda _: self._move(1))
        self.random.on_click(lambda _: self._move(None))
        modes = _row(self.view, self.metrics) if self.examples is None else _row(self.view)
        self.widget = widgets.VBox([_row(*navigation), modes, self.status, self.picture],
                                   layout=widgets.Layout(width='100%'))
        self._populate(index if self.examples is None else filename)

    def _change_split(self, change):
        self._populate(self.select.value if self.order.value == 'id' else None)

    def _populate(self, selected=None):
        """Odświeża listę bez ładowania zdjęć pośrednich."""
        if self.examples is None:
            split = self.split.value
            ranking = self.report.ranking(split)
            if self.order.value == 'id':
                ranking = ranking.sort_index()
            elif self.order.value == 'best':
                ranking = ranking.iloc[::-1]
            options = []
            for i, value in ranking.items():
                sample = self.report.splits[split][i]
                name = Path(sample['image_key']).name
                options.append((f'[{i}]   {name}   ·   {percent(value / 100)}', i))
        else:
            files = sorted(self.examples.glob('*'), key=lambda p: p.name.casefold())
            options = [(p.name, p.name) for p in files if p.is_file() and p.suffix.lower() in IMAGE_TYPES]

        self._updating = True
        try:
            self.select.options = options
            values = [value for _, value in options]
            self.select.index = values.index(selected) if selected in values else (0 if values else None)
            self.select.disabled = not options
            for button in (self.previous, self.next, self.random):
                button.disabled = len(options) < 2
        finally:
            self._updating = False
        self._load()

    def _move(self, step):
        n = len(self.select.options)
        if n > 1:
            offset = choice(range(1, n)) if step is None else step
            self.select.index = (self.select.index + offset) % n

    def _load(self, change=None):
        if self._updating:
            return
        selected = self.select.value
        self.data = self.scores = None
        if selected is None:
            self.picture.layout.display = 'none'
            self.status.value = 'Brak zdjęć w folderze. Po dodaniu zdjęć można odświeżyć listę.'
            return

        self.status.value = 'Odtwarzamy etapy…' if self.examples is None else 'Przygotowujemy cztery predykcje…'
        try:
            if self.examples is None:
                split = self.split.value
                self.data = self.report.evolution(split, selected)
                self.scores = photo_scores(self.data, self.report.final['minority'])
                self.title = f'{split.capitalize()} [{selected}]  ·  RGB'
                name = self.data['key']
            else:
                name = selected
                self.data = example_stages(self.examples / name, self.report.folder)
                self.title = 'Zdjęcie RGB'
            self._draw()
        except (OSError, ValueError, KeyError) as error:
            self.data = None
            self.picture.layout.display = 'none'
            if self.examples is None:
                self.status.value = 'Nie udało się odtworzyć wyników. Sprawdź dane CMP i pliki z notebooka 24.'
            else:
                self.status.value = f'Nie udało się wczytać zdjęcia lub modeli ({type(error).__name__}).'
            return

        h, w = self.data['image'].shape[:2]
        if self.examples is None:
            position = f'{self.split.value.capitalize()} [{selected}]'
        else:
            position = f'{self.select.index + 1} z {len(self.select.options)}'
        self.status.value = (f'<span style="font-size:13px">{position} &nbsp; · &nbsp; '
                             f'<b>{escape(name)}</b> &nbsp; · &nbsp; {w} × {h} px</span>')

    def _draw(self, change=None):
        if self.data is None:
            return
        per_class = self.examples is None and self.metrics.value
        self.picture.value = comparison_png(self.data, self.report.classes, self.title,
                                            self.scores, self.view.value, per_class)
        self.picture.layout.display = 'block'
