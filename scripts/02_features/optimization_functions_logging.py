"""Optuna hyperparameter search for the models used in feature selection.

feature_building_and_selection.ipynb uses optimize_xgb, optimize_rf and optimize_svm (SVR was not used
for the R&R) with the default search spaces below. The other optimizers are kept for completeness.

XGBoost runs on the device named in the XGB_DEVICE environment variable: "cpu" (default) or "cuda".
The R&R runs used "cuda"; CPU runs give the same results up to floating-point differences.
"""
import os
import pandas as pd
import numpy as np
import optuna
import datetime
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.linear_model import BayesianRidge, ElasticNet
from catboost import CatBoostRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, KFold
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, ExpSineSquared, WhiteKernel


### Default Spaces ###

default_xgb_space = {
    'max_depth': (2, 10),  # Narrowed range based on Optuna results
    'min_child_weight': (1, 10),  # Narrowed range
    'subsample': (0.5, 1.0),
    'colsample_bytree': (0.5, 1.0),
    'learning_rate': (0.01, 0.4),
    'gamma': (1e-8, 0.3),
    'n_estimators': (100, 1000),  # Added this parameter
    'reg_alpha': (1e-8, 3.0),  # Added regularization parameter
    'reg_lambda': (1e-8, 3.0),  # Added regularization parameter
    'objective': 'reg:squarederror',
    'tree_method': 'hist',
    'device': os.environ.get('XGB_DEVICE', 'cpu'),
    'random_state': None,
    'eval_metric': 'rmse',
    'direction': 'minimize'
}

default_rf_space = {
    'n_estimators': (100, 1000),
    'max_depth': (2, 10),
    'min_samples_split': (2, 10),
    # The R&R runs searched min_samples_leaf over 2-10: the code drew it from the max_depth range.
    # Kept as run so results reproduce; (1, 5) was the intended range.
    'min_samples_leaf': (2, 10),
    'max_features': ('sqrt', 'log2', 0.3, 0.5, 0.7, 1.0),  # if you want categorical+fraction search
    'objective': 'reg:squarederror',
    'random_state': None
}

default_svm_space = {
    'C': (0.1, 100.0),
    'epsilon': (0.0001, 0.002), # The user really should define this, as it depends on the scale of the data input(s)
    'kernel': ['linear', 'rbf', 'poly'],
    'degree': (2, 5),
    'gamma': ['scale', 'auto'],
    'random_state': None
}

default_bayesian_ridge_space = {
    'alpha_1': (1e-6, 1e-3),
    'alpha_2': (1e-6, 1e-3),
    'lambda_1': (1e-6, 1e-3),
    'lambda_2': (1e-6, 1e-3),
    'random_state': None
}

default_catboost_space = {
    'iterations': (100, 1000),
    'learning_rate': (0.01, 0.1),
    'depth': (2, 8),
    'l2_leaf_reg': (1, 10),
    'random_state': None
}

default_gpr_space = {
    'kernel': ['RBF', 'Matern', 'RationalQuadratic', 'ExpSineSquared', 'RBF+White'],
    'alpha': (1e-10, 1e-5),
    'optimizer': ['fmin_l_bfgs_b'],
    'n_restarts_optimizer': (0, 10),
    'normalize_y': [True, False],
    'ard': False,  # True to use ARD kernels
    'random_state': None
}

default_elastic_net_space = {
    'alpha': (0.01, 1.0),
    'l1_ratio': (0.1, 0.9),
    'max_iter': (100, 1000),
    'tol': (1e-5, 1e-3),
    'random_state': None
}

default_knn_space = {
    'n_neighbors': (1, 50),  
    'weights': ['uniform', 'distance'],
    'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'],
    'leaf_size': (10, 50),  
    'p': [1, 2],
    'random_state': None
}

default_pls_space = {
    'n_components': [2, 4, 8, 16],
    'scale': [True, False],
    'max_iter': [200, 500, 1000],
    'random_state': None
}

default_adaboost_space = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 1.0],
    'loss': ['linear', 'square', 'exponential'],
    'random_state': None
}

# Optuna requires integers for a categorical distribution, so the MLP space needs to have a dictionary that relates integers to layers, as optuna can't directly interpret multiple layers, since they're tuples
hidden_layer_choices = {
    1: (50,),
    2: (100,),
    3: (50, 50),
    4: (100, 100)
}

default_mlp_space = {
    'hidden_layer_sizes': list(hidden_layer_choices.keys()),
    'activation': ['identity', 'logistic', 'tanh', 'relu'],
    'solver': ['lbfgs', 'sgd', 'adam'],
    'alpha': (1e-5, 1e-1),
    'learning_rate': ['constant', 'invscaling', 'adaptive'],
    'max_iter': [1000],
    'random_state': None
}


def get_cv(cv_type, n_splits, test_size=None):
    if cv_type == "Time Series":
        return TimeSeriesSplit(n_splits=n_splits)
    else:
        return KFold(n_splits=n_splits, shuffle=True, random_state=42)

def ensure_consistent_columns(trials_data, all_possible_params):
    for d in trials_data:
        for param in all_possible_params:
            if param not in d:
                d[param] = None
    return trials_data
    
def run_optuna_study(objective, direction, n_trials, random_state, metric, model_type=None, fips=None):
    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)

    # Collect all possible param names across trials
    all_possible_params = set()
    for trial in study.trials:
        all_possible_params.update(trial.params.keys())
    all_possible_params.update(['value', 'metric', 'timestamp', 'model', 'FIPS'])

    # Build consistent trial dicts
    trials_data = []
    timestamp = datetime.datetime.utcnow().isoformat()

    for trial in study.trials:
        trial_dict = trial.params.copy()
        trial_dict['value'] = trial.value
        trial_dict['metric'] = metric
        trial_dict['timestamp'] = timestamp
        trial_dict['model'] = model_type
        trial_dict['FIPS'] = fips if fips is not None else 'UNKNOWN'
        trials_data.append(trial_dict)

    # Pad missing keys consistently
    trials_data = ensure_consistent_columns(trials_data, all_possible_params)

    trials_df = pd.DataFrame(trials_data)

    return {
        'best_params': study.best_params,
        'trials_df': trials_df
    }



def optimize_xgb(X, y, random_state, scorer_dict, metric='neg_mean_squared_error', cv_type="regular", n_splits=5, test_size=None, n_trials=10, xgb_space=default_xgb_space, fips=None, direction='minimize', use_early_stopping=False):
    def objective(trial):
        params = {
            'max_depth': trial.suggest_int('max_depth', *xgb_space['max_depth']),
            'learning_rate': trial.suggest_float('learning_rate', *xgb_space['learning_rate'], log=True),
            'n_estimators': trial.suggest_int('n_estimators', *xgb_space['n_estimators']),
            'min_child_weight': trial.suggest_int('min_child_weight', *xgb_space['min_child_weight']),
            'subsample': trial.suggest_float('subsample', *xgb_space['subsample']),
            'colsample_bytree': trial.suggest_float('colsample_bytree', *xgb_space['colsample_bytree']),
            'gamma': trial.suggest_float('gamma', *xgb_space['gamma'], log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', *xgb_space['reg_alpha'], log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', *xgb_space['reg_lambda'], log=True),
            'random_state': xgb_space['random_state'],
            'objective': xgb_space['objective'],
        }
        
        # Early stopping
        if use_early_stopping:
            params['early_stopping_rounds'] = 50
            params['n_estimators'] = 1000  # Set high, let early stopping handle it
        
        model = XGBRegressor(**params, tree_method=xgb_space['tree_method'], eval_metric=xgb_space['eval_metric'], device=xgb_space['device'])
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
        cv = get_cv(cv_type, n_splits, test_size)
        score = -cross_val_score(pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1).mean()
        return score

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='xgb',
        fips=fips
    )


def optimize_rf(X, y, random_state, scorer_dict, metric='neg_mean_squared_error', cv_type="regular", n_splits=5, test_size=None, n_trials=10, rf_space=default_rf_space, fips=None, direction='minimize'):
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', *rf_space['n_estimators']),
            'max_depth': trial.suggest_int('max_depth', *rf_space['max_depth']),
            'min_samples_split': trial.suggest_int('min_samples_split', *rf_space['min_samples_split']),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', *rf_space['min_samples_leaf']),
            'max_features': trial.suggest_categorical('max_features', rf_space['max_features']),
            #'objective': rf_space['objective'],
            'random_state': rf_space['random_state']
        }
        model = RandomForestRegressor(**params)
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
        cv = get_cv(cv_type, n_splits, test_size)
        score = -cross_val_score(pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1).mean()
        return score

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='rf',
        fips=fips
    )



def optimize_svm(X, y, random_state, scorer_dict, metric='r2', cv_type='regular', n_splits=5, test_size=None, n_trials=10, svm_space=default_svm_space, fips=None, direction='maximize'):
    def objective(trial):
        kernel_options = svm_space['kernel']

        # If only one option is provided, use it directly
        if isinstance(kernel_options, list) and len(kernel_options) == 1:
            kernel = kernel_options[0]
        else:
            kernel = trial.suggest_categorical('kernel', kernel_options)

        # Set degree only if kernel is 'poly'
        if kernel == 'poly':
            degree = trial.suggest_int('degree', *svm_space['degree'])
        else:
            degree = 3  # default used by sklearn SVM

        params = {
            'C': trial.suggest_float('C', *svm_space['C'], log=True),
            'epsilon': trial.suggest_float('epsilon', *svm_space['epsilon'], log=True),
            'kernel': kernel,
            'degree': degree,
            'gamma': trial.suggest_categorical('gamma', svm_space['gamma']),
            'random_state': svm_space['random_state']
        }

        base_model = SVR(
            C=params['C'],
            epsilon=params['epsilon'],
            kernel=params['kernel'],
            degree=params['degree'],
            gamma=params['gamma']
        )

        model = TransformedTargetRegressor(
            regressor=base_model,
            transformer=StandardScaler()
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        cv = get_cv(cv_type, n_splits, test_size)
        mean_r2 = np.mean(
            cross_val_score(pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1)
        )
        return mean_r2

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='svm',
        fips=fips
    )

def optimize_bayesian_ridge(X, y, random_state, scorer_dict, metric='r2', cv_type='regular', n_splits=5, test_size=None, n_trials=10, bayesian_ridge_space=default_bayesian_ridge_space, fips=None, direction='maximize'):
    def objective(trial):
        params = {
            'alpha_1': trial.suggest_float('alpha_1', *bayesian_ridge_space['alpha_1'], log=True),
            'alpha_2': trial.suggest_float('alpha_2', *bayesian_ridge_space['alpha_2'], log=True),
            'lambda_1': trial.suggest_float('lambda_1', *bayesian_ridge_space['lambda_1'], log=True),
            'lambda_2': trial.suggest_float('lambda_2', *bayesian_ridge_space['lambda_2'], log=True)
        }

        base_model = BayesianRidge(
            alpha_1=params['alpha_1'],
            alpha_2=params['alpha_2'],
            lambda_1=params['lambda_1'],
            lambda_2=params['lambda_2'],
            fit_intercept=True
        )

        model = TransformedTargetRegressor(
            regressor=base_model,
            transformer=StandardScaler()
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        cv = get_cv(cv_type, n_splits, test_size)

        cv_scores = cross_val_score(
            pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1
        )

        mean_r2 = np.mean(cv_scores)

        return mean_r2

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='bayesian_ridge',
        fips=fips
    )

def optimize_catboost(X, y, random_state, scorer_dict, metric='neg_mean_squared_error', cv_type="regular", n_splits=5, test_size=None, n_trials=10, catboost_space=default_catboost_space, fips=None, direction='minimize'):
    def objective(trial):
        params = {
            'iterations': trial.suggest_int('iterations', *catboost_space['iterations']),
            'learning_rate': trial.suggest_float('learning_rate', *catboost_space['learning_rate'], log=True),
            'depth': trial.suggest_int('depth', *catboost_space['depth']),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', *catboost_space['l2_leaf_reg']),
            'random_state': catboost_space['random_state']
        }
        model = CatBoostRegressor(**params, verbose=0)
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
        cv = get_cv(cv_type, n_splits, test_size)
        # Note: cross_val_score with CatBoost and GPU may require additional configuration.
        score = -cross_val_score(
            pipeline, X, y, scoring=metric, cv=cv
        ).mean()
        return score

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='catboost',
        fips=fips
    )

def optimize_gpr(X, y, random_state, scorer_dict, metric='r2', cv_type='regular',
                 n_splits=5, test_size=None, n_trials=10, fips=None, direction='maximize',
                 gpr_space=default_gpr_space):
    def objective(trial):
        n_features = X.shape[1]
        ard = gpr_space.get('ard', False)

        # Kernel selection
        kernel_options = gpr_space['kernel']
        if isinstance(kernel_options, list) and len(kernel_options) == 1:
            kernel_choice = kernel_options[0]
        else:
            kernel_choice = trial.suggest_categorical('kernel', kernel_options)

        # ARD length_scale
        if ard:
            length_scale = np.exp(trial.suggest_float('log_length_scale', -2, 2, log=True)) * np.ones(n_features)
        else:
            length_scale = trial.suggest_float('length_scale', 1e-2, 1e2, log=True)

        # Build kernel with conditionals and combined kernels
        if kernel_choice == 'RBF':
            kernel = RBF(length_scale=length_scale, length_scale_bounds=(1e-2, 1e3))
        elif kernel_choice == 'Matern':
            nu = trial.suggest_categorical('nu', [0.5, 1.5, 2.5])
            kernel = Matern(length_scale=length_scale, nu=nu, length_scale_bounds=(1e-2, 1e3))
        elif kernel_choice == 'RationalQuadratic':
            alpha = trial.suggest_float('alpha', 1e-2, 1e1, log=True)
            kernel = RationalQuadratic(length_scale=length_scale, alpha=alpha, length_scale_bounds=(1e-2, 1e3))
        elif kernel_choice == 'ExpSineSquared':
            periodicity = trial.suggest_float('periodicity', 1e-2, 1e1, log=True)
            kernel = ExpSineSquared(length_scale=length_scale, periodicity=periodicity,
                                    length_scale_bounds=(1e-2, 1e3), periodicity_bounds=(1e-2, 1e3))
        elif kernel_choice == 'RBF+White':
            kernel = RBF(length_scale=length_scale, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(noise_level=1.0)
        else:
            raise ValueError(f"Unsupported kernel: {kernel_choice}")

        # Other GPR hyperparameters
        alpha = trial.suggest_float('alpha', *gpr_space['alpha'], log=True)
        optimizer = trial.suggest_categorical('optimizer', gpr_space['optimizer'])
        n_restarts_optimizer = trial.suggest_int('n_restarts_optimizer', *gpr_space['n_restarts_optimizer'])
        normalize_y = trial.suggest_categorical('normalize_y', gpr_space['normalize_y'])

        # Build model
        base_model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            optimizer=optimizer,
            n_restarts_optimizer=n_restarts_optimizer,
            normalize_y=normalize_y,
            random_state=gpr_space.get('random_state', random_state)
        )

        model = TransformedTargetRegressor(
            regressor=base_model,
            transformer=StandardScaler()
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        cv = get_cv(cv_type, n_splits, test_size)

        cv_scores = cross_val_score(
            pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1
        )

        return np.mean(cv_scores)

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='gpr',
        fips=fips
    )

def optimize_elastic_net(X, y, random_state, scorer_dict, metric='r2', cv_type='regular', n_splits=5, test_size=None, n_trials=10, elastic_net_space=default_elastic_net_space, fips=None, direction='maximize'):
    def objective(trial):
        params = {
            'alpha': trial.suggest_float('alpha', *elastic_net_space['alpha'], log=True),
            'l1_ratio': trial.suggest_float('l1_ratio', *elastic_net_space['l1_ratio']),
            'max_iter': trial.suggest_int('max_iter', *elastic_net_space['max_iter']),
            'tol': trial.suggest_float('tol', *elastic_net_space['tol'], log=True),
            'random_state': elastic_net_space['random_state']
        }

        base_model = ElasticNet(
            alpha=params['alpha'],
            l1_ratio=params['l1_ratio'],
            max_iter=params['max_iter'],
            tol=params['tol'],
            random_state=elastic_net_space.get('random_state', None)
        )

        model = TransformedTargetRegressor(
            regressor=base_model,
            transformer=StandardScaler()
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        cv = get_cv(cv_type, n_splits, test_size)

        cv_scores = cross_val_score(
            pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1
        )

        mean_r2 = np.mean(cv_scores)

        return mean_r2

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='elastic_net',
        fips=fips
    )


def optimize_knn(X, y, random_state, scorer_dict, metric='r2', cv_type='regular', n_splits=5, test_size=None,
                 n_trials=10, knn_space=default_knn_space, fips=None, direction='maximize'):
    def objective(trial):
        # Sample n_neighbors
        if isinstance(knn_space['n_neighbors'], tuple):
            n_neighbors = trial.suggest_int('n_neighbors', *knn_space['n_neighbors'])
        elif isinstance(knn_space['n_neighbors'], list) and len(knn_space['n_neighbors']) == 1:
            n_neighbors = knn_space['n_neighbors'][0]
        else:
            n_neighbors = trial.suggest_categorical('n_neighbors', knn_space['n_neighbors'])

        # Sample weights
        weights_options = knn_space['weights']
        if isinstance(weights_options, list) and len(weights_options) == 1:
            weights = weights_options[0]
        else:
            weights = trial.suggest_categorical('weights', weights_options)

        # Sample algorithm
        algorithm_options = knn_space['algorithm']
        if isinstance(algorithm_options, list) and len(algorithm_options) == 1:
            algorithm = algorithm_options[0]
        else:
            algorithm = trial.suggest_categorical('algorithm', algorithm_options)

        # Sample leaf_size
        if isinstance(knn_space['leaf_size'], tuple):
            leaf_size = trial.suggest_int('leaf_size', *knn_space['leaf_size'])
        elif isinstance(knn_space['leaf_size'], list) and len(knn_space['leaf_size']) == 1:
            leaf_size = knn_space['leaf_size'][0]
        else:
            leaf_size = trial.suggest_categorical('leaf_size', knn_space['leaf_size'])

        # Sample p
        p_options = knn_space['p']
        if isinstance(p_options, list) and len(p_options) == 1:
            p = p_options[0]
        else:
            p = trial.suggest_categorical('p', p_options)

        base_model = KNeighborsRegressor(
            n_neighbors=n_neighbors,
            weights=weights,
            algorithm=algorithm,
            leaf_size=leaf_size,
            p=p
        )

        model = TransformedTargetRegressor(
            regressor=base_model,
            transformer=StandardScaler()
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        cv = get_cv(cv_type, n_splits, test_size)

        cv_scores = cross_val_score(
            pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1
        )

        return np.mean(cv_scores)

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='knn',
        fips=fips
    )

def optimize_pls(X, y, random_state, scorer_dict, metric='r2', cv_type='regular', n_splits=5, test_size=None,
                 n_trials=10, pls_space=default_pls_space, fips=None, direction='maximize'):
    def objective(trial):
        # n_components
        n_components_options = pls_space['n_components']
        if isinstance(n_components_options, list) and len(n_components_options) == 1:
            n_components = n_components_options[0]
        else:
            max_components = min(X.shape[1], max(n_components_options))
            n_components = trial.suggest_categorical('n_components',
                                                     [i for i in n_components_options if i <= max_components])

        # scale
        scale_options = pls_space['scale']
        if isinstance(scale_options, list) and len(scale_options) == 1:
            scale = scale_options[0]
        else:
            scale = trial.suggest_categorical('scale', scale_options)

        # max_iter
        max_iter_options = pls_space['max_iter']
        if isinstance(max_iter_options, list) and len(max_iter_options) == 1:
            max_iter = max_iter_options[0]
        else:
            max_iter = trial.suggest_categorical('max_iter', max_iter_options)

        # Build model
        base_model = PLSRegression(
            n_components=n_components,
            scale=scale,
            max_iter=max_iter
        )

        model = TransformedTargetRegressor(
            regressor=base_model,
            transformer=StandardScaler()
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        cv = get_cv(cv_type, n_splits, test_size)

        cv_scores = cross_val_score(
            pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1
        )

        return np.mean(cv_scores)

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='pls',
        fips=fips
    )

def optimize_adaboost(X, y, random_state, scorer_dict, metric='neg_mean_squared_error',
                      cv_type="regular", n_splits=5, test_size=None, n_trials=10,
                      adaboost_space=default_adaboost_space, fips=None, direction='minimize'):
    def objective(trial):
        # n_estimators
        n_estimators_options = adaboost_space['n_estimators']
        if isinstance(n_estimators_options, list) and len(n_estimators_options) == 1:
            n_estimators = n_estimators_options[0]
        else:
            n_estimators = trial.suggest_categorical('n_estimators', n_estimators_options)

        # learning_rate
        lr_options = adaboost_space['learning_rate']
        if isinstance(lr_options, list) and len(lr_options) == 1:
            learning_rate = lr_options[0]
        else:
            learning_rate = trial.suggest_categorical('learning_rate', lr_options)

        # loss
        loss_options = adaboost_space['loss']
        if isinstance(loss_options, list) and len(loss_options) == 1:
            loss = loss_options[0]
        else:
            loss = trial.suggest_categorical('loss', loss_options)

        params = {
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'loss': loss,
            'random_state': adaboost_space.get('random_state', None)
        }

        model = AdaBoostRegressor(**params)

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        cv = get_cv(cv_type, n_splits, test_size)
        cv_scores = cross_val_score(
            pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1
        )

        # neg_mean_squared_error is negative; return MSE so that direction='minimize' is correct
        return -cv_scores.mean()

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='adaboost',
        fips=fips
    )

def optimize_mlp(X, y, random_state, scorer_dict, metric='r2', cv_type='regular',
                 n_splits=5, test_size=None, n_trials=10, mlp_space=default_mlp_space,
                 fips=None, direction='maximize'):
    def objective(trial):
        # Sample hidden_layer_sizes key
        hidden_layer_key = trial.suggest_categorical('hidden_layer_sizes', mlp_space['hidden_layer_sizes'])
        hidden_layer_sizes = hidden_layer_choices[hidden_layer_key]

        # Sample activation
        activation_options = mlp_space['activation']
        if len(activation_options) == 1:
            activation = activation_options[0]
        else:
            activation = trial.suggest_categorical('activation', activation_options)

        # Sample solver
        solver_options = mlp_space['solver']
        if len(solver_options) == 1:
            solver = solver_options[0]
        else:
            solver = trial.suggest_categorical('solver', solver_options)

        # Sample alpha
        alpha = trial.suggest_float('alpha', *mlp_space['alpha'], log=True)

        # Sample learning_rate
        lr_options = mlp_space['learning_rate']
        if len(lr_options) == 1:
            learning_rate = lr_options[0]
        else:
            learning_rate = trial.suggest_categorical('learning_rate', lr_options)

        # Sample max_iter
        max_iter_options = mlp_space['max_iter']
        if len(max_iter_options) == 1:
            max_iter = max_iter_options[0]
        else:
            max_iter = trial.suggest_categorical('max_iter', max_iter_options)

        base_model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            learning_rate=learning_rate,
            max_iter=max_iter,
            random_state=random_state
        )

        model = TransformedTargetRegressor(
            regressor=base_model,
            transformer=StandardScaler()
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        cv = get_cv(cv_type, n_splits, test_size)

        cv_scores = cross_val_score(
            pipeline, X, y, scoring=metric, cv=cv, n_jobs=-1
        )

        return np.mean(cv_scores)

    return run_optuna_study(
        objective,
        metric=metric,
        direction=direction,
        n_trials=n_trials,
        random_state=random_state,
        model_type='mlp',
        fips=fips
    )

def optimize_model(model_type, X, y, random_state, scorer_dict=None, cv_type="regular", n_splits=5,
                   test_size=None, n_trials=10, fips=None, xgb_space=None):
    optimization_funcs = {
        'xgb': optimize_xgb,
        'rf': optimize_rf,
        'svm': optimize_svm,
        'bayesian_ridge': optimize_bayesian_ridge,
        'catboost': optimize_catboost,
        'gpr': optimize_gpr,
        'elastic_net': optimize_elastic_net,
        'knn': optimize_knn,
        'pls': optimize_pls,
        'adaboost': optimize_adaboost,
        'mlp': optimize_mlp
    }
    if model_type not in optimization_funcs:
        raise ValueError(f"Unknown model type: {model_type}")
    kwargs = dict(scorer_dict=scorer_dict, cv_type=cv_type, n_splits=n_splits, test_size=test_size,
                  n_trials=n_trials, fips=fips)
    if model_type == 'xgb' and xgb_space is not None:
        kwargs['xgb_space'] = xgb_space
    return optimization_funcs[model_type](X, y, random_state, **kwargs)
