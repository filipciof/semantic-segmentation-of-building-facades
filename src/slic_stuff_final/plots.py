"""Wykresy do notebooka 25. Wartości metryk w plikach są w skali 0–1."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter, MaxNLocator
from skimage.segmentation import find_boundaries

from .report import miou


BLUE, NAVY, GRAY = '#23659A', '#183C5C', '#536573'
LIGHT, GRID, INK = '#A8B6C2', '#DFE6EC', '#203547'
COLORS = ['#CFD4D9', '#365C7D', '#C99E5F', '#925D6B', '#659B8C', '#81729B', '#B87555', '#718053']
MASK = ListedColormap(COLORS)
HEAT = LinearSegmentedColormap.from_list('business', ['#F4F7FA', '#8EBCDD', '#276EA6', '#103857'])


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'figure.dpi': 110,
        'text.color': INK, 'axes.labelcolor': GRAY, 'axes.titlelocation': 'left',
        'axes.titlepad': 10, 'axes.titlesize': 12, 'axes.titleweight': 'normal',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
        'axes.spines.bottom': False, 'axes.grid': False, 'axes.axisbelow': True,
        'xtick.color': GRAY, 'ytick.color': GRAY, 'xtick.major.size': 0, 'ytick.major.size': 0,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'legend.frameon': False,
        'savefig.facecolor': 'white', 'savefig.bbox': 'tight',
    })


def _number(value, digits=1):
    return f'{value:.{digits}f}'.replace('.', ',')


def _legend(fig, classes, error=False):
    items = [Patch(color=color, label=name) for name, color in zip(classes, COLORS)]
    if error:
        items.append(Patch(color=NAVY, label='błąd'))
    fig.legend(handles=items, loc='lower center', ncol=len(items), fontsize=9.5,
               handlelength=1, handleheight=1, handletextpad=.45, columnspacing=1.6)


def _grid(rows, classes, error=False, width=12.4, max_height=4.2):
    """Każdy wiersz zachowuje proporcje zdjęcia. Nie rozciągamy masek."""
    cols = len(rows[0])
    gap, head, foot = .14, .43, .48
    cell_w = (width - (cols - 1) * gap) / cols
    ratios = [row[0][1].shape[0] / row[0][1].shape[1] for row in rows]
    heights = [min(cell_w * ratio, max_height) for ratio in ratios]
    height = sum(heights) + len(rows) * head + foot
    fig = plt.figure(figsize=(width, height))
    top = height
    for row, h in zip(rows, heights):
        top -= h + head
        for i, (title, values) in enumerate(row):
            ax = fig.add_axes([i * (cell_w + gap) / width, top / height, cell_w / width, h / height])
            if values.ndim == 3:
                ax.imshow(values)
            elif values.dtype == bool:
                ax.imshow(values, cmap=ListedColormap(['#F0F3F6', NAVY]), vmin=0, vmax=1, interpolation='nearest')
            else:
                ax.imshow(values, cmap=MASK, vmin=1, vmax=len(classes), interpolation='nearest')
            ax.set_title(title, fontsize=11, pad=6)
            ax.axis('off')
    _legend(fig, classes, error)
    plt.show()


def overview(report, index):
    item = report.sample('test', index)
    _grid([[(f'Test [{index}]  ·  RGB', item['image']), ('Maska referencyjna', item['gt']),
            ('Predykcja końcowa', item['final'])]], report.classes)
    scores = report.scores.loc['test']
    fig, ax = plt.subplots(figsize=(12.4, 1.05))
    ax.set(xlim=(0, 4), ylim=(0, 1))
    ax.axis('off')
    ax.set_title(f"Wyniki na całym zbiorze testowym  ·  {len(report.splits['test'])} zdjęć", fontsize=11)
    for i, (label, key) in enumerate([('mIoU', 'miou'), ('Pixel accuracy', 'pixel_accuracy'),
                                       ('mIoU klas mniejszościowych', 'miou_minority'),
                                       ('mIoU bez tła', 'miou_no_bg')]):
        ax.text(i + .5, .61, _number(100 * scores[key], 2) + '%', fontsize=23,
                weight='bold' if i == 0 else 'normal', color=BLUE if not i else INK, ha='center')
        ax.text(i + .5, .18, label, fontsize=10, color=GRAY, ha='center')
    plt.show()


def pipeline(report):
    config = report.config
    steps = [
        ('SLIC', f"około {config['slic']['n_segments']} regionów", 'Lab, filtr bilateralny, Sobel'),
        ('CatBoost 1', f'{len(report.base)} cech bazowych', f"{config['catboost_1']['folds']} modeli"),
        ('Auto-context', f'+{len(report.ac)} cech', 'sąsiedzi, pasy, układ okien'),
        ('CatBoost 2', f'{len(report.base) + len(report.ac)} cechy', f"{len(config['catboost_2']['members'])} modele"),
        ('Wariant D', 'graf adaptacyjny', 'mnożniki 7 klas'),
    ]
    fig, ax = plt.subplots(figsize=(13, 1.9))
    ax.set(xlim=(-.5, 4.5), ylim=(0, 1))
    ax.axis('off')
    ax.hlines(.78, 0, 4, color=LIGHT, lw=1.4)
    for i, (title, first, second) in enumerate(steps):
        ax.scatter(i, .78, color=BLUE, s=320, zorder=3)
        ax.text(i, .78, str(i + 1), color='white', weight='bold', ha='center', va='center')
        ax.text(i, .49, title, size=12, weight='bold', ha='center', color=NAVY)
        ax.text(i, .29, first, size=10, ha='center')
        ax.text(i, .10, second, size=9, ha='center', color=GRAY)
    plt.show()


def slic_examples(report, indices, zoom=1):
    """Wyświetla cały kadr lub zbliżenie jego środka z tym samym podziałem SLIC."""
    rows = []
    for split, index in indices.items():
        item = report.sample(split, index)
        regions = item['segments']
        h, w = regions.shape
        top, left = int(h * (1 - 1 / zoom) / 2), int(w * (1 - 1 / zoom) / 2)
        crop = np.s_[top:h-top, left:w-left]
        border = find_boundaries(regions, mode='inner')[crop]
        image = item['image'][crop].copy()
        image[border] = [255, 213, 58]
        gt = item['gt'][crop]
        truth = np.asarray([to_rgb(c) for c in COLORS])[gt - 1]
        truth[border] = 1.
        title = f'{regions.max() + 1} superpikseli' if zoom == 1 else f'Granice SLIC  ·  ×{zoom}'
        rows.append([(f'{split.capitalize()} [{index}]  ·  RGB', item['image'][crop]),
                     (title, image), ('Maska GT', gt), ('Granice na masce GT', truth)])
    _grid(rows, report.classes, max_height=3.35)


def _bars(ax, names, values, xmax, color=BLUE, suffix='%', digits=1):
    pos = np.arange(len(names))
    ax.barh(pos, values, height=.56, color=color)
    ax.set_yticks(pos, labels=names)
    ax.set(xlim=(0, xmax), ylim=(len(names) - .45, -.55))
    ax.set_xticks([])
    for y, value in enumerate(values):
        ax.text(value + xmax * .013, y, _number(value, digits) + suffix, va='center', fontsize=9)


def purity(report):
    oracle = report.oracle
    cm = np.asarray(oracle['oracle_confusion'])
    iou = 100 * cm.diagonal() / (cm.sum(0) + cm.sum(1) - cm.diagonal())
    purity = np.array([100 * oracle['purity_by_class'][c]['mean'] for c in report.classes])
    order = np.argsort(iou)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), layout='constrained')
    names = np.array(report.classes)[order]
    _bars(axes[0], names, iou[order], 110)
    _bars(axes[1], names, purity[order], 112, color=GRAY)
    axes[0].set_title(f"Oracle IoU  ·  {oracle['oracle_images']} zdjęć train")
    axes[1].set_title('Średnie purity regionu  ·  cały train')
    plt.show()

    with np.load(report.read('oracle', 'results/oracle/train_purity.npz')) as saved:
        p = saved['purity']
    levels = [0, .50, .75, .9, .95, 1., 1.1]
    parts = np.histogram(p, bins=levels)[0] * 100 / len(p)
    fig, ax = plt.subplots(figsize=(11.7, 2.3), layout='constrained')
    labels = ['< 50%', '50 – <75%', '75 – <90%', '90 – <95%', '95 – <100%', '100%']
    ax.bar(labels, parts, color=[LIGHT] * 5 + [BLUE], width=.63)
    for i, v in enumerate(parts):
        ax.text(i, v + 3, _number(v, 2) + '%', ha='center', color=BLUE if i == 5 else GRAY)
    ax.set(ylim=(0, 99), yticks=[])
    ax.set_title('Udział superpikseli w przedziałach purity')
    plt.show()


def curves(report, first, second):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6), layout='constrained')
    metric = report.config['training']['params']['eval_metric']
    for row, name in enumerate([first, second]):
        h = report.history[name]
        for j, key in enumerate(['MultiClass', metric]):
            ax = axes[row, j]
            for split, label, color in [('learn', 'Train', GRAY), ('validation', 'Val', BLUE)]:
                series = np.array(h['metrics'][split][key])
                ax.plot(np.arange(1, len(series) + 1), series, lw=1.4, color=color, label=label)
            if j:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax = axes[row, 2]
        points = sorted((int(k), v) for k, v in h['miou_curve'].items())
        x, y = zip(*points)
        ax.plot(x, y, color=BLUE, lw=1.6)
        ax.scatter(h['selected'], h['val_miou'], color=NAVY, s=27, zorder=5)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.set_title(f"mIoU val  ·  {h['selected']} drzew", fontsize=11)
        axes[row, 0].set_title(name + '  ·  MultiClass', fontsize=11)
        axes[row, 1].set_title('Makro F1 superpikseli', fontsize=11)
        for sub in axes[row]:
            sub.grid(axis='y', color=GRID, lw=.7)
            sub.axvline(h['selected'], color=LIGHT, ls='--', lw=1)
            sub.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            sub.tick_params(labelsize=9)
            sub.set_xlabel('Liczba drzew')
    axes[0, 0].legend(ncol=2, fontsize=9)
    plt.show()


def choose_models(report, plot, first, second, *, interactive=False, average=False):
    """Wyświetla statyczną parę wykresów lub dwa przełączniki modeli w Jupyterze."""
    if not interactive:
        plot(report, first, second)
        return
    import ipywidgets as widgets
    from IPython.display import display

    def dropdown(stage, label, value):
        names = list(report.importance[stage])
        options = ['Średnia'] + names if average else names
        return widgets.Dropdown(description=label, options=options, value=value)

    cb1 = dropdown('catboost_1', 'CatBoost 1', first)
    cb2 = dropdown('catboost_2', 'CatBoost 2', second)
    output = widgets.interactive_output(lambda a, b: plot(report, a, b), {'a': cb1, 'b': cb2})
    display(widgets.HBox([cb1, cb2]), output)


def importance(report, first='Średnia', second='Średnia', top=30):
    """Przy średniej każdy model danego etapu ma ten sam udział."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, max(4, .265 * top + 1.1)), layout='constrained')
    for i, (stage, name) in enumerate(zip(['catboost_1', 'catboost_2'], [first, second])):
        values = report.importance[stage]
        values = (values.mean(axis=1) if name == 'Średnia' else values[name]).nlargest(top)
        ac = values.index.isin(report.ac)
        colors = [BLUE if flag else '#95A7B6' for flag in ac]
        if i == 0:
            colors = GRAY
        ax = axes[i]
        _bars(ax, values.index, values.values, values.max() * 1.23, color=colors, suffix='', digits=2)
        ax.tick_params(axis='y', labelsize=8.5)
        for label, flag in zip(ax.get_yticklabels(), ac):
            if flag:
                label.set_weight('bold')
                label.set_color(NAVY)
        ax.set_title(f'CatBoost {i + 1}  ·  {name}', fontsize=12)
    plt.show()


def group_importance(report):
    groups = report.group_importance().sort_values('catboost_2', ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 3.65), layout='constrained')
    for i, ax in enumerate(axes):
        vals = groups.iloc[:, i]
        _bars(ax, vals.index, vals.to_numpy(), groups.max().max() * 1.2, color=BLUE if i else GRAY)
        ax.tick_params(axis='y', labelsize=9)
        ax.set_title(f'CatBoost {i+1}  ·  udział w ważności cech')
    plt.show()


def evolution(report, split, index):
    data = report.evolution(split, index)
    gt = data['gt']
    n = len(report.classes)

    def panel(key, name):
        p = data[key]
        pairs = (gt.astype(int) - 1) * n + p - 1
        matrix = np.bincount(pairs.ravel(), minlength=n*n).reshape(n, n)
        return (name + '  ·  ' + _number(miou(matrix), 2) + '%', p)

    _grid([[(f'{split.capitalize()} [{index}]  ·  RGB', data['image']), ('Maska GT', gt),
            panel('cb1', 'CatBoost 1')],
           [panel('cb2', 'CatBoost 2 + AC'), panel('graph', 'Po grafie'),
            panel('final', 'Po mnożnikach')]], report.classes, max_height=4.4)


def stage_scores(scores):
    """Długie słupki dają kontekst, liczby wskazują też niewielkie przyrosty."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 2.9), layout='constrained')
    for i, split in enumerate(['Val', 'Test']):
        ax = axes[i]
        values = scores[split]
        pos = np.arange(len(values))
        ax.barh(pos, values, height=.54, color=[LIGHT] * 3 + [BLUE])
        ax.set_yticks(pos, labels=scores.index)
        ax.set(xlim=(0, max(66, values.max() * 1.46)), ylim=(3.55, -.55), xticks=[])
        for j, v in enumerate(values):
            ax.text(v + 1, j, _number(v, 2) + '%', color=INK, va='center', fontsize=10)
            if j:
                delta = values.diff().iloc[j]
                ax.text(ax.get_xlim()[1], j, f'{delta:+.2f}'.replace('.', ','), va='center',
                        ha='right', color=BLUE, fontsize=10)
        ax.set_title(f'{split}  ·  mIoU')
        ax.text(1, 1.06, 'Zmiana [p.p.]', transform=ax.transAxes, ha='right', fontsize=9, color=GRAY)
    plt.show()


def multipliers(report):
    values = np.asarray(report.correction['factors'])
    order = np.argsort(values)[::-1]
    fig, ax = plt.subplots(figsize=(11.8, 3.4), layout='constrained')
    ax.axvline(1, color=LIGHT, lw=1.1)
    for i, v in enumerate(values[order]):
        color = BLUE if v > 1 else GRAY
        sign = 1 if v >= 1 else -1
        ax.hlines(i, 1, v, color=color, lw=2)
        ax.scatter(v, i, s=35, color=color, zorder=3)
        ax.text(v + sign * .018, i, _number(v, 3), color=color, va='center',
                ha='left' if sign == 1 else 'right')
    ax.set_yticks(range(len(order)), labels=np.asarray(report.classes)[order])
    ax.set(xlim=(min(.35, min(values) - .1), max(1.45, max(values) + .1)),
           ylim=(len(order) - .45, -.55), xticks=[])
    ax.set_title('Mnożniki po wygładzeniu  ·  1,000 zachowuje wynik klasy')
    plt.show()


def overall(report):
    keys = ['pixel_accuracy', 'miou', 'miou_minority', 'miou_majority', 'miou_no_bg']
    values = report.scores.loc[['train', 'val', 'test'], keys] * 100
    labels = ['Pixel accuracy', 'mIoU', 'mIoU klas rzadszych', 'mIoU klas częstszych', 'mIoU bez tła']
    fig, ax = plt.subplots(figsize=(12, 2.25), layout='constrained')
    ax.set(xlim=(-1.5, 4.6), ylim=(-.55, 3.25))
    ax.axis('off')
    for x, name in enumerate(labels):
        ax.text(x, 2.86, name, ha='center', color=GRAY, fontsize=10)
    ax.hlines(2.56, -1.5, 4.6, color=GRID)
    for i, name in enumerate(['Train', 'Val', 'Test']):
        y = 2 - i
        color = BLUE if i == 2 else INK
        weight = 'bold' if i == 2 else 'normal'
        ax.text(-1.45, y, name, va='center', color=color, weight=weight, size=12)
        for x, value in enumerate(values.iloc[i]):
            ax.text(x, y, _number(value, 2) + '%', va='center', ha='center',
                    color=color, weight=weight, size=12)
    plt.show()

    table = report.iou.sort_values('test', ascending=False) * 100
    fig, ax = plt.subplots(figsize=(11.8, 4.2), layout='constrained')
    y = np.arange(len(table))
    ax.hlines(y, 0, table['test'], color=GRID, lw=1.4)
    ax.scatter(table['val'], y, facecolors='white', edgecolors=GRAY, lw=1.2, s=90, label='Val')
    ax.scatter(table['test'], y, color=BLUE, s=34, zorder=4, label='Test')
    for i, (_, pair) in enumerate(table.iterrows()):
        ax.text(max(pair['val'], pair['test']) + 1.6, i, _number(pair['test'], 2) + '%',
                color=BLUE, va='center')
    ax.set_yticks(y, labels=table.index)
    ax.set(xlim=(0, 80), ylim=(len(table) - .45, -.55))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis='x', color=GRID, lw=.6)
    ax.set_title('IoU według klasy  ·  wartości dla testu')
    ax.legend(ncol=2, loc='lower right', fontsize=10)
    plt.show()


def confusion(report):
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.2), layout='constrained')
    for ax, split in zip(axes, ['train', 'val', 'test']):
        matrix = report.final[split]
        sums = matrix.sum(axis=1, keepdims=True)
        pct = np.divide(100 * matrix, sums, out=np.zeros_like(matrix, dtype=float), where=sums != 0)
        ax.imshow(pct, cmap=HEAT, vmin=0, vmax=100)
        ticks = np.arange(len(report.classes))
        ax.set_xticks(ticks, labels=report.classes, rotation=52, ha='right', fontsize=9)
        ax.set_yticks(ticks, labels=report.classes, fontsize=9)
        ax.set_title(split.capitalize() + '  ·  % klasy GT')
        for (i, j), value in np.ndenumerate(pct):
            ax.text(j, i, _number(value, 1), color='white' if value > 53 else INK,
                    ha='center', va='center', size=8.3, weight='bold' if i == j else 'normal')
    plt.show()


def cases(report):
    ranking = report.ranking()
    positions = [0, len(ranking) // 2, len(ranking) - 1]
    fig, ax = plt.subplots(figsize=(11.8, 2.5), layout='constrained')
    x = np.arange(len(ranking))
    ax.scatter(x, ranking.values, s=20, color=LIGHT)
    for pos, align, dy in zip(positions, ['left', 'center', 'right'], [11, 12, 11]):
        v = ranking.iloc[pos]
        ax.scatter(pos, v, color=BLUE, s=45)
        ax.annotate(f'test [{ranking.index[pos]}]  ·  {_number(v, 1)}%', (pos, v),
                    xytext=(0, dy), textcoords='offset points', ha=align, color=BLUE)
    ax.set(ylim=(0, max(80, ranking.max() + 14)), xticks=[])
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis='y', color=GRID, lw=.7)
    ax.set_title(f'mIoU pojedynczych zdjęć  ·  {len(ranking)} zdjęć testowych od najniższego wyniku')
    plt.show()
    rows = []
    for pos, name in zip(positions[::-1], ['Najwyższy', 'Mediana', 'Najniższy']):
        index = ranking.index[pos]
        data = report.sample('test', index)
        rows.append([(f'{name}  ·  test [{index}]', data['image']), ('Maska GT', data['gt']),
                     ('Predykcja  ·  ' + _number(ranking.iloc[pos], 2) + '%', data['final']),
                     ('Błędne piksele', data['gt'] != data['final'])])
    _grid(rows, report.classes, error=True, max_height=3.45)


def photo(image, mask, classes, title):
    _grid([[(title, image), ('Predykcja wariantu D', mask)]], classes, width=11, max_height=5.1)
