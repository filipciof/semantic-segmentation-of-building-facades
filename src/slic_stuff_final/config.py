"""Ustawienia finalnego treningu. Każde wywołanie tworzy niezależny słownik."""

from src.dataloader import get_labels


def make_config(
    seed=42, n_folds=10, oracle_images=100, minority_threshold=0.05,
    depth_1=8, depths_2=(6, 8), seeds_2=(42, 123),
    learning_rate=0.02, iterations=10_000, patience=300, check_every=100,
):
    """Zbiera ustawienia obu etapów i korekty końcowej."""
    return {
        'data': {
            'groups': ['base', 'extended'], 'seed': seed,
            'val_size': 0.15, 'test_size': 0.15, 'classes': get_labels(),
        },
        'evaluation': {
            'oracle_images': oracle_images, 'minority_threshold': minority_threshold,
            'purity_thresholds': [0.75, 0.90], 'top_features': 30,
        },
        'slic': {
            'variant': 'Lab + bilateral + Sobel', 'sqrt_lightness': True,
            'n_segments': 6000, 'compactness': 0.175, 'sobel_weight': 1.0,
            'sigma_color': 10, 'sigma_space': 3,
        },
        'features': {
            'blocks': [
                'lab_stats', 'geometry', 'sobel', 'contrast', 'directional_sobel',
                'local_std', 'log', 'gabor', 'lbp', 'region_shape', 'neighbors',
                'context_strips', 'neighbor_boundary_weights', 'neighbor_sobel_2hop',
            ],
            'contrast_scales': [1, 2], 'edge_sigmas': [1, 2, 4], 'neighbor_sobel_sigma': 2,
            'context_strip_span': 3, 'context_strip_depth': 2,
            'local_std_windows': [7, 15, 31], 'gabor_wavelengths': [4, 8, 16],
            'gabor_angles': [0, 45, 90, 135], 'lbp_radii': [1, 3], 'vertical_scales': [3, 7],
        },
        'training': {
            'sample_weight': 'purity', 'eval_split': 'val', 'check_every': check_every,
            'params': {
                'loss_function': 'MultiClass', 'eval_metric': 'TotalF1:average=Macro;use_weights=false',
                'learning_rate': learning_rate, 'iterations': iterations,
                'od_type': 'Iter', 'od_wait': patience, 'use_best_model': False,
                'auto_class_weights': 'SqrtBalanced', 'task_type': 'GPU', 'devices': '0',
                'verbose': 100, 'allow_writing_files': False,
            },
        },
        'catboost_1': {'folds': n_folds, 'depth': depth_1, 'random_seed': seed},
        'auto_context': {
            'box_settings': {
                'levels': [0.35, 0.55], 'min_contrast': 0.12, 'min_side_support': 0.35,
            },
            'row_settings': {'min_windows': 3, 'tolerance_height': 0.3, 'max_slope': 0.12},
            'neighbor_hops': [1, 2],
            'strips': {'classes': ['door', 'shop', 'window', 'facade'], 'length': 8, 'thickness': 2},
            'scales': [3, 7, 15],
            'structure': {
                'sigma': 1.0, 'min_distance': 3.0, 'min_height': 0.10,
                'prominence': 0.05, 'radius': 1.0,
            },
        },
        'catboost_2': {
            'members': [{'depth': depth, 'random_seed': s} for depth in depths_2 for s in seeds_2],
        },
        'postprocessing': {
            'seed': seed, 'folds': 5, 'graph_trials': 500, 'factor_trials': 500,
            'alpha': [0., 0.95], 'color_sigma': [5., 40.], 'edge_sigma': [0.02, 0.20],
            'passes': [1, 3], 'limits': [0.35, 1.8], 'anchor': 'facade',
            'default': {'alpha': 0.70, 'color_sigma': 15., 'edge_sigma': 0.08,
                        'passes': 1, 'adaptive': False},
            'powers': [i * 0.025 for i in range(21)],
        },
    }


def model_plan(config):
    """Zwraca parametry CatBoosta, nazwę pliku i odłożony fold każdego modelu."""
    shared = config['training']['params']
    first = config['catboost_1'].copy()
    folds = first.pop('folds')
    plan = []
    for fold in range(1, folds + 1):
        plan.append(dict(stage='catboost_1', name=f'fold_{fold:02d}', held_fold=fold,
                         params={**shared, **first}))
    for member in config['catboost_2']['members']:
        name = f"depth_{member['depth']}_seed_{member['random_seed']}"
        plan.append(dict(stage='catboost_2', name=name, held_fold=None,
                         params={**shared, **member}))
    return plan
