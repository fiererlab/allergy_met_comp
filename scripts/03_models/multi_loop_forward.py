"""
multi_loop_forward.py -- per-county ensemble training for the R&R.

The settings below are defaults. run_paper.py sets them for each batch behind the paper and calls run_batch().
Paths are relative to scripts/03_models/. Inputs: the modelling files written by
02_features/build_final_modeling_dfs.py.

Replaces the training loop of multi_loop_megachonker2.py. What is different:
  * One fixed, forward-only split by date (train 2017-2020, test 2021, holdout 2022 by default).
    The ten rotated ("wrapped") runs are gone: they trained on data after the test period.
  * Each input set picks which predictor groups go into the model, from one modelling file:
        H = annual harmonics (sin_annual, cos_annual)
        L = lagged / smoothed Intensity terms
        M = meteorological features
        X = interaction terms (any column with '_x_')
    e.g. 'H', 'H+L', 'H+M', 'H+L+M', 'H+M+X'.
  * Ensemble weights are set on the test year only (inverse test MSE, in the target's own units)
    and the same weights are applied to the holdout year, so the holdout stays out of sample.
  * Persistence (lag 1 and lag 7) and day-of-year climatology are scored on the same days.
  * Fixed seeds; each predictions file keeps its dates, so components can be recombined later.
  * Each county uses its own list of meteorological features (final_features_by_fips_*.csv),
    filtered to the groups in the input set. Time spent tuning and fitting each model is printed.
  * Models: RF, XGBoost, CatBoost, ElasticNet, MLP, LightGBM (tuned like the others), TabPFN-TS
    (a pretrained foundation model: no tuning, one fit per county, fed the same predictors), and two fast
    non-tree models added 18 Nov 2026:
        'svr'           support vector regression, RBF kernel (a kernel method)
        'spline_ridge'  cubic splines of each predictor + ridge: an additive smooth model, like a GAM
    Deterministic models (ElasticNet, SVR, spline ridge) are fitted once, not ENSEMBLE_COPIES times.
  * SCALES: 'local' fits one model per county; 'regional' pools the counties of each level II ecoregion
    and 'national' pools all counties into one model. Every scale is scored county by county on the
    same days, so the scales can be compared per county. TabPFN-TS is local only (it forecasts each
    series on its own), so it is left out of the pooled ensembles; SVR is left out of any model with more
    than SVR_MAX_ROWS training rows (exact SVR scales with the square of the rows).
  * MODELS_BY_TARGET (optional): a different model set per target, e.g. LightGBM for the seasonal component and
    CatBoost for the residual; with one model per target, the 'ensemble' is that model.
  * Adding or removing models in a finished run (18 Nov 2026). Re-running with the same RUN_SUFFIX:
      - a county whose models are all fitted and whose ensemble has exactly MODELS_TO_USE is skipped;
      - a model in MODELS_TO_USE that a finished county does not have yet is fitted, and nothing else is refitted
        (each model is tuned and fitted on its own with fixed seeds, so the result is the same as fitting all
        models together);
      - the ensemble is rebuilt from MODELS_TO_USE: inverse-MSE weights on the test year, as before.
        A model dropped from MODELS_TO_USE keeps its prediction column and scores, but leaves the ensemble.
    Settings that change what a model learns (split, trials, folds, copies, seed, quantiles, LightGBM loss, sample
    weights, pollen settings) are recorded per run; if they differ from the run's record, the script stops and asks
    for a new RUN_SUFFIX instead of mixing models fitted under different settings. So does a change in a county's
    predictors (e.g. rebuilt modelling files).
    For a subset ensemble without touching the run folders (e.g. LightGBM + CatBoost from a bigger run), use
    ENSEMBLE_MODELS in make_rnr_figures.py instead: it rebuilds the ensemble in memory from the stored columns.
  * TARGET_TRANSFORM / QUANTILE_POINT (added 18 Nov 2026, OFF by default; to examine if time allows): an increasing
    transform of the raw target (log(y + c), sqrt, Yeo-Johnson) for the quantile models, so intervals fit a skewed target
    and convert back exactly; and Swanson's mean approximation (0.3 q10 + 0.4 q50 + 0.3 q90) as the quantile models'
    point forecast instead of the median, which costs MSE skill on a skewed target. With both off, runs are unchanged.
  * POLLEN_MODE (the pollen comparison, Reviewer 1 Major 4): only counties with enough pollen data; adds the
    input group P (square-root pollen, lags 0-7 and a 7-day trailing mean); and fits and scores every input set
    on the same days, the days whose pollen features are complete. Output folders get '_pollen_wk' added ('_pollen' for the older daily pollen features).
  * QUANTILES: optional quantile forecasts (prediction intervals) from LightGBM, CatBoost and TabPFN-TS, with an
    ensemble of quantiles; pinball loss, coverage and interval coverage/width are added to the summaries.
  * Skill scores against the reference forecasts, for every model and set:
        {model}_{set}_ss_clim   = 1 - MSE_model / MSE_climatology
        {model}_{set}_ss_pers1  = 1 - MSE_model / MSE_persistence_lag1   (and _ss_pers7)
    Climatology is the day-of-year mean of the training years, smoothed with a 31-day circular window.
    Comparing ss_clim across input sets gives the uplift from each group of inputs over climatology.

One cell does everything: edit the settings below and run it. It runs every combination of
RUN_TARGETS x INPUT_SETS x SCALES in turn (one combination = lists of length one), skips anything already
finished, and at the end writes all_runs_summary{RUN_SUFFIX}.csv with medians printed by run.
From the command line:
    python multi_loop_forward.py --targets raw,residual --inputs H,H+M --scales local,regional
"""
import argparse
import gc
import itertools
import traceback
import json
import os
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import optuna
from optuna import logging as optuna_logging
from scipy.stats import pearsonr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVR
import xgboost as xgb
import catboost as cb

try:
    import lightgbm as lgb
except ImportError:
    lgb = None                                   # only needed if 'lightgbm' is in MODELS_TO_USE

try:  # optional speed-up for scikit-learn models, as in the original script
    from sklearnex import patch_sklearn
    patch_sklearn()
except ImportError:
    pass

warnings.filterwarnings('ignore', category=UserWarning)
optuna_logging.set_verbosity(optuna_logging.WARNING)

# =============================================================================
# Settings
# =============================================================================
# What to run: every combination of these three lists, one after another
RUN_TARGETS = ['raw', 'residual', 'seasonal']        # any of 'raw', 'residual', 'seasonal'
INPUT_SETS = ['H', 'H+M', 'H+M+X']                   # any '+'-joined combination of H, L, M, X
SCALES = ['local']           # any of 'local' (one model per county), 'regional' (one per level II
                             # ecoregion) and 'national' (one for all counties)
RUN_SUFFIX = '_rnr_old_stl'          # added to every output folder name; change it to start fresh instead of resuming
LOOP_ORDER = ('target', 'scale', 'inputs')   # first key changes slowest: all raw runs finish first
SKIP = []                    # combinations to leave out, e.g. [('seasonal', 'H', 'local')]
CONTINUE_ON_ERROR = True     # a failed run is reported and the batch moves on
RUN_WHEN_EXECUTED = True     # False: running the cell only defines things; then call run_batch() yourself
REGION_COLUMN = 'NA_L2CODE'  # grouping for the regional scale

# Pollen comparison. With POLLEN_MODE = True use e.g. RUN_TARGETS = ['raw'] and
# INPUT_SETS = ['H', 'H+P', 'H+M', 'H+M+P'] (optionally 'H+L+M', 'H+L+M+P'); '_pollen_wk' ('_pollen' with POLLEN_FEATURES = 'daily') is added to RUN_SUFFIX.
POLLEN_MODE = False
POLLEN_FILE = '../../data/pollen_daily.csv'   # daily NAB counts (datetime, FIPS, count): NOT included in the repo;
                                   # build it from your own NAB data with build_pollen_daily.py
POLLEN_COLUMN = None               # name of the count column; None = the one column besides datetime and FIPS
POLLEN_MAX_GAP = 3                 # gaps up to this many days (e.g. weekends) are filled by linear interpolation
POLLEN_FEATURES = 'weekly'         # 'weekly' (default): two terms, the mean square-root count of this week (the
                                   #   target's own window, days t-6..t) and of the week before (t-13..t-7);
                                   # 'daily': square-root pollen at POLLEN_LAGS plus this week's mean (9 terms, as
                                   #   used before 24 Nov 2026)
POLLEN_LAGS = range(0, 8)          # used only with POLLEN_FEATURES = 'daily'
POLLEN_MIN_COVERAGE = 0.5          # a county is used only if its station has observed counts on at least this
                                   # share of days in EVERY year from TRAIN_START to the end of the holdout

RNR_DIR = '../../outputs/ACF_RnR'   # INPUT: folder with final_modeling_df_* and final_features_by_fips_*
OUTPUT_DIR = '../../outputs/ACF_RnR'     # OUTPUT: results go to OUTPUT_DIR/outputs_forward/ (relative to where you run this)
RUN_OPTIONS = {
    'seasonal': {'target': 'Intensity_seasonal', 'file': 'final_modeling_df_SEASONAL_RnR.csv',
                 'features': 'final_features_by_fips_SEASONAL_RnR.csv'},
    'residual': {'target': 'Intensity_residual', 'file': 'final_modeling_df_RESIDUAL_RnR.csv',
                 'features': 'final_features_by_fips_RESIDUAL_RnR.csv'},
    'raw':      {'target': 'Intensity',          'file': 'final_modeling_df_RAW_RnR.csv',
                 'features': 'final_features_by_fips_RAW_RnR.csv'},
    # The decomposition's trend (Intensity - seasonal - residual), modelled like the other components so the
    # recombined forecast can use a PREDICTED trend instead of the trend held at its end-of-training value.
    # Uses the raw target's modelling file and feature lists; the column is built on the fly if absent.
    'trend':    {'target': 'Intensity_trend',    'file': 'final_modeling_df_RAW_RnR.csv',
                 'features': 'final_features_by_fips_RAW_RnR.csv'},
}
# Each county uses its own feature list from the 'features' file (written by build_final_modeling_dfs.py).
# Set to False to give every county all the columns of the modelling file instead.
PER_COUNTY_FEATURES = True
ALL_TARGET_COLUMNS = ['Intensity', 'Intensity_seasonal', 'Intensity_residual', 'Intensity_trend']
META_COLUMNS = ['datetime', 'latitude', 'longitude', 'FIPS', 'NA_L2CODE', 'NA_L2NAME', 'NA_L1CODE', 'NA_L1NAME']

# Forward split by date (inclusive). 2016 is the feature-selection year and is left out of training
# to match the Methods; set TRAIN_START = '2016-01-01' to train on it as well.
TRAIN_START = '2017-01-01'
TRAIN_END = '2020-12-31'
TEST_END = '2021-12-31'      # holdout = everything after TEST_END

# A subset of counties: None = all; a list, e.g. [6037, 4013, 17031]; or the path of a CSV with a FIPS column,
# e.g. 'pilot_fips.csv' written by select_pilot_counties.py (relative paths are looked for in RNR_DIR too).
PILOT_FIPS = None

MODELS_TO_USE = ['lightgbm', 'catboost', 'elastic_net']
# Available: 'rf', 'xgb', 'catboost', 'elastic_net', 'mlp', 'lightgbm', 'tabpfn_ts', 'svr', 'spline_ridge'.
# Models can be added to (or removed from) this list later with the same RUN_SUFFIX: see the docstring.
# Optional: a different model set per target, e.g. the best single-model pairing found so far:
#   MODELS_BY_TARGET = {'seasonal': ['lightgbm'], 'residual': ['catboost']}
# Targets not listed use MODELS_TO_USE. With one model, that model is the 'ensemble' (weight 1), so the figures
# script's seasonal + residual recombination uses exactly these models. Use a new RUN_SUFFIX for such runs.
MODELS_BY_TARGET = None
N_TRIALS = 10                # Optuna trials per model
CV_SPLITS = 10               # expanding-window time-series CV within the training years, for tuning
ENSEMBLE_COPIES = 7          # fits per model type with the tuned settings (different seeds); 3 is faster
DETERMINISTIC = {'elastic_net', 'svr', 'spline_ridge'}   # same result for every seed: fitted once
SVR_MAX_ROWS = 10000         # SVR is left out of models with more training rows than this (pooled scales)
RANDOM_STATE = 42
XGB_DEVICE = os.environ.get('XGB_DEVICE', 'cpu')   # 'cuda' for a GPU; XGBoost is not in the paper's model set
LGBM_DEVICE = 'cpu'          # 'gpu' only if LightGBM was built with GPU support; 'cpu' is usually fast enough
LGBM_OBJECTIVE = 'regression'  # LightGBM loss: 'regression' (squared error, the default), 'huber' or 'quantile'
LGBM_HUBER_ALPHA = 1.0         # Huber threshold. The target is standardised before fitting, so this is in SDs of
                               # the training target: errors under 1 SD are squared, larger ones count linearly.
                               # None = let Optuna tune it in LGBM_HUBER_ALPHA_RANGE.
LGBM_HUBER_ALPHA_RANGE = (0.3, 3.0)
# Several quantiles at once (prediction intervals). None = off. E.g. [0.1, 0.5, 0.9]: each model in
# QUANTILE_MODELS then predicts all of them (LightGBM: one model per quantile, tuned on the middle one;
# CatBoost: one MultiQuantile model; TabPFN-TS: its own quantile output). The middle quantile (the median if listed)
# is that model's point forecast in the ensemble. Every other model is unchanged. Outputs: columns
# {model}_q10, ... and ensemble_q10, ... in the predictions files, and pinball loss, coverage and interval
# coverage/width in the summaries. Use a new RUN_SUFFIX. Not combined with LGBM_OBJECTIVE 'huber' or 'quantile'.
QUANTILES = [0.1, 0.5, 0.9]
QUANTILE_MODELS = ['lightgbm', 'catboost']
# Point forecast of a quantile model: 'median' (the middle quantile, as before) or 'swanson'
# (0.3*q10 + 0.4*q50 + 0.3*q90, Swanson's mean approximation; needs 0.1, 0.5 and 0.9 in QUANTILES). On a skewed
# target the median sits below the mean and costs MSE skill; Swanson moves it towards the mean.
QUANTILE_POINT = 'median'

# Target transform (added 18 Nov 2026; OFF by default, to examine if time allows). An increasing transform of the
# target before fitting, undone on the predictions:
#   None, 'log' (log(y + c), c = LOG_OFFSET), 'sqrt' (needs target >= 0) or 'yeojohnson' (any sign; fitted on the
#   training rows). Not log1p: Intensity is ~0.01-0.1, where log(1 + y) is almost y, so it would change nothing.
# Quantiles pass exactly through an increasing transform, so quantile forecasts and intervals convert back without
# bias (and come out narrow on quiet days, wide in season). A MEAN does not: a mean model fitted on log(y) and
# converted back predicts roughly the median of y, which costs MSE skill on a skewed target. So by default the
# transform applies only to the quantile models; use TRANSFORM_MODELS = 'all' to apply it to every model.
TARGET_TRANSFORM = None
TRANSFORM_TARGETS = ['raw']         # targets it applies to: the raw target is the skewed one; residual and seasonal
                                    # are roughly symmetric or smooth
TRANSFORM_MODELS = 'quantile'       # 'quantile' (QUANTILE_MODELS, when QUANTILES is set) or 'all'
LOG_OFFSET = None                   # c in log(y + c); None = 0.1 x the median of the training target (log-like above
                                    # ~c, near-linear below, so near-zero days do not dominate)
LGBM_QUANTILE = 0.5            # with 'quantile': the quantile LightGBM predicts (0.5 = median, 0.9 = upper decile).
                               # Its tuning is scored by pinball loss at this quantile, and the summary gains
                               # pinball loss and coverage (share of days at or below the forecast) for every forecast.
                               # Above or below 0.5 it is not a best-guess forecast: run it with
                               # MODELS_TO_USE = ['lightgbm'] so the 'ensemble' is that quantile, not a mixture.

# TabPFN-TS (pip install tabpfn-time-series; written against version 1.4.0)
#   'local'  runs on this machine (needs a GPU; accept the model licence at ux.priorlabs.ai once)
#   'client' runs on Prior Labs' cloud API: needs a token, and SENDS THE DATA TO PRIOR LABS
TABPFN_MODE = 'local'
TABPFN_CALENDAR_FEATURES = None    # None = add TabPFN-TS's own calendar/seasonal/lag features only when
                                   # INPUT_SET has H, so an 'L+M'-style run gets no seasonal terms by the back door
TABPFN_MAX_CONTEXT = 4096          # training rows used as context (4 years of daily data is ~1,460)

# Sample weights in the loss (like model.fit(X, y, sample_weight=w)). None = unweighted, as in the original.
# Otherwise a function of the training target values and dates that returns one weight per training day, e.g.
#   SAMPLE_WEIGHTS = lambda y, dates: np.where(y > np.quantile(y, 0.9), 3.0, 1.0)   # top 10% of days count 3x
# Used by every model except TabPFN-TS (which takes no weights). Use a new RUN_SUFFIX for weighted runs.
SAMPLE_WEIGHTS = None
WEIGHTED_TUNING_SCORE = True  # with weights: also score the Optuna folds and the ensemble weights by weighted MSE
                              # (the reported metrics are always unweighted)

CLIM_SMOOTH_DAYS = 31        # circular window for the climatology baseline; 1 = raw day-of-year means

# =============================================================================
# Hyperparameter spaces (unchanged from multi_loop_megachonker2.py, plus the new models)
# =============================================================================
XGB_SPACE = {'max_depth': (2, 10), 'min_child_weight': (1, 10), 'subsample': (0.5, 1.0),
             'colsample_bytree': (0.5, 1.0), 'learning_rate': (0.01, 0.4), 'gamma': (1e-8, 0.3),
             'n_estimators': (100, 1000), 'reg_alpha': (1e-8, 3.0), 'reg_lambda': (1e-8, 3.0)}
RF_SPACE = {'n_estimators': (100, 1000), 'max_depth': (2, 10), 'min_samples_split': (2, 10),
            'min_samples_leaf': (1, 5)}
CATBOOST_SPACE = {'iterations': (100, 1000), 'learning_rate': (0.01, 0.1), 'depth': (2, 8),
                  'l2_leaf_reg': (1, 10)}
ELASTIC_NET_SPACE = {'alpha': (0.01, 1.0), 'l1_ratio': (0.1, 0.9), 'max_iter': (100, 1000),
                     'tol': (1e-5, 1e-3)}
HIDDEN_LAYER_CHOICES = {1: (50,), 2: (100,), 3: (50, 50), 4: (100, 100)}
MLP_SPACE = {'hidden_layer_sizes': list(HIDDEN_LAYER_CHOICES), 'activation': ['relu', 'tanh'],
             'solver': ['adam', 'sgd'], 'alpha': [0.0001, 0.001, 0.01],
             'learning_rate': ['constant', 'adaptive'], 'max_iter': [1000]}
# New for the R&R. Sized for ~1,450 training rows per county: LightGBM grows trees leaf by leaf, so with
# many leaves and small leaves it overfits small data much faster than XGBoost's depth-limited trees.
LGBM_SPACE = {'num_leaves': (7, 63), 'max_depth': (3, 8), 'learning_rate': (0.01, 0.1),
              'n_estimators': (100, 1000), 'min_child_samples': (10, 60), 'subsample': (0.5, 1.0),
              'colsample_bytree': (0.5, 1.0), 'reg_alpha': (1e-8, 3.0), 'reg_lambda': (1e-8, 3.0)}
# Predictors and target are standardised, so these ranges are in standard units. gamma: the RBF width
# (1 / number of predictors, ~0.03, is near the middle); epsilon: the error tolerated without loss, in SDs.
SVR_SPACE = {'C': (0.01, 100.0), 'epsilon': (0.01, 0.5), 'gamma': (1e-4, 1.0)}
# Spline ridge: each predictor becomes a cubic spline basis with n_knots knots (straight-line extrapolation
# outside the training range); ridge alpha keeps the curves smooth. No interactions, except the X columns.
SPLINE_SPACE = {'n_knots': (4, 12), 'alpha': (1e-3, 1e3)}
NOT_TUNED = {'tabpfn_ts'}    # models fitted once, without Optuna or ensemble copies


# =============================================================================
# Predictor groups
# =============================================================================
def add_harmonics(df):
    """Annual harmonics, same formula as the feature notebook (day of year / 365)."""
    doy = pd.to_datetime(df['datetime']).dt.dayofyear
    df['sin_annual'] = np.sin(2 * np.pi * doy / 365)
    df['cos_annual'] = np.cos(2 * np.pi * doy / 365)
    return df


def predictor_groups(columns):
    """Split the predictor columns of a modelling file into H, L, M, X (and P, the pollen features)."""
    groups = {'H': [], 'L': [], 'M': [], 'X': [], 'P': []}
    for c in columns:
        if c in META_COLUMNS or c in ALL_TARGET_COLUMNS or c == 'pollen_ok':
            continue
        if c.startswith('pollen_'):
            groups['P'].append(c)
        elif c in ('sin_annual', 'cos_annual'):
            groups['H'].append(c)
        elif '_x_' in c:
            groups['X'].append(c)
        elif c.startswith('Intensity'):
            groups['L'].append(c)
        else:
            groups['M'].append(c)
    return groups


def describe_decomposition(df):
    """Says which decomposition the modelling file holds. The clean decomposition's Intensity_seasonal is a fixed
    day-of-year profile (the same value on the same date every year); full-series STL's changes from year to year."""
    if 'Intensity_seasonal' not in df.columns:
        return
    d = df[['datetime', 'FIPS', 'Intensity_seasonal']].copy()
    d['datetime'] = pd.to_datetime(d['datetime'])
    d = d[d['datetime'].dt.year.between(2017, 2022)]
    d['md'] = d['datetime'].dt.strftime('%m-%d')
    spread = d.groupby(['FIPS', 'md'])['Intensity_seasonal'].agg(lambda v: v.max() - v.min()).median()
    scale = d['Intensity_seasonal'].abs().median()
    kind = 'CLEAN (fixed seasonal profile)' if spread <= 1e-6 * max(scale, 1e-12) else 'STL (seasonal varies by year)'
    print(f"Decomposition in this file: {kind}; median year-to-year spread of the seasonal on the same date "
          f"{spread:.3g} (typical size {scale:.3g})")


def select_predictors(columns, input_set):
    tokens = [t.strip().upper() for t in input_set.split('+') if t.strip()]
    unknown = set(tokens) - {'H', 'L', 'M', 'X', 'P'}
    if unknown:
        raise ValueError(f"input set {input_set!r}: unknown group(s) {sorted(unknown)}; use H, L, M, X, P")
    groups = predictor_groups(columns)
    for t in tokens:
        if t == 'P' and not groups['P']:
            raise ValueError(f"input set {input_set!r} uses P (pollen): set POLLEN_MODE = True")
        if not groups[t]:
            raise ValueError(
                f"INPUT_SET {input_set!r} asks for group {t}, but the modelling file has no such columns. "
                "Rebuild the modelling files with build_final_modeling_dfs.py, which adds the harmonics, "
                "Intensity lags/EWMA and interaction terms to every target.")
    chosen = [c for t in tokens for c in groups[t]]
    return chosen, {t: len(groups[t]) for t in tokens}


# =============================================================================
# Models
# =============================================================================
def suggest_params(trial, model_name, seed):
    if model_name == 'rf':
        return {'n_estimators': trial.suggest_int('n_estimators', *RF_SPACE['n_estimators']),
                'max_depth': trial.suggest_int('max_depth', *RF_SPACE['max_depth']),
                'min_samples_split': trial.suggest_int('min_samples_split', *RF_SPACE['min_samples_split']),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', *RF_SPACE['min_samples_leaf'])}
    if model_name == 'xgb':
        s = XGB_SPACE
        return {'max_depth': trial.suggest_int('max_depth', *s['max_depth']),
                'min_child_weight': trial.suggest_int('min_child_weight', *s['min_child_weight']),
                'subsample': trial.suggest_float('subsample', *s['subsample']),
                'colsample_bytree': trial.suggest_float('colsample_bytree', *s['colsample_bytree']),
                'learning_rate': trial.suggest_float('learning_rate', *s['learning_rate'], log=True),
                'gamma': trial.suggest_float('gamma', *s['gamma'], log=True),
                'n_estimators': trial.suggest_int('n_estimators', *s['n_estimators']),
                'reg_alpha': trial.suggest_float('reg_alpha', *s['reg_alpha'], log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', *s['reg_lambda'], log=True)}
    if model_name == 'catboost':
        s = CATBOOST_SPACE
        return {'iterations': trial.suggest_int('iterations', *s['iterations']),
                'learning_rate': trial.suggest_float('learning_rate', *s['learning_rate'], log=True),
                'depth': trial.suggest_int('depth', *s['depth']),
                'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', *s['l2_leaf_reg'])}
    if model_name == 'elastic_net':
        s = ELASTIC_NET_SPACE
        return {'alpha': trial.suggest_float('alpha', *s['alpha'], log=True),
                'l1_ratio': trial.suggest_float('l1_ratio', *s['l1_ratio']),
                'max_iter': trial.suggest_int('max_iter', *s['max_iter']),
                'tol': trial.suggest_float('tol', *s['tol'], log=True)}
    if model_name == 'mlp':
        s = MLP_SPACE
        return {'hidden_layer_sizes': trial.suggest_categorical('hidden_layer_sizes', s['hidden_layer_sizes']),
                'activation': trial.suggest_categorical('activation', s['activation']),
                'solver': trial.suggest_categorical('solver', s['solver']),
                'alpha': trial.suggest_categorical('alpha', s['alpha']),
                'learning_rate': trial.suggest_categorical('learning_rate', s['learning_rate']),
                'max_iter': trial.suggest_categorical('max_iter', s['max_iter'])}
    if model_name == 'lightgbm':
        s = LGBM_SPACE
        return {'num_leaves': trial.suggest_int('num_leaves', *s['num_leaves']),
                'max_depth': trial.suggest_int('max_depth', *s['max_depth']),
                'learning_rate': trial.suggest_float('learning_rate', *s['learning_rate'], log=True),
                'n_estimators': trial.suggest_int('n_estimators', *s['n_estimators']),
                'min_child_samples': trial.suggest_int('min_child_samples', *s['min_child_samples']),
                'subsample': trial.suggest_float('subsample', *s['subsample']),
                'colsample_bytree': trial.suggest_float('colsample_bytree', *s['colsample_bytree']),
                'reg_alpha': trial.suggest_float('reg_alpha', *s['reg_alpha'], log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', *s['reg_lambda'], log=True),
                **({'huber_alpha': trial.suggest_float('huber_alpha', *LGBM_HUBER_ALPHA_RANGE, log=True)}
                   if LGBM_OBJECTIVE == 'huber' and LGBM_HUBER_ALPHA is None else {})}
    if model_name == 'svr':
        s = SVR_SPACE
        return {'C': trial.suggest_float('C', *s['C'], log=True),
                'epsilon': trial.suggest_float('epsilon', *s['epsilon'], log=True),
                'gamma': trial.suggest_float('gamma', *s['gamma'], log=True)}
    if model_name == 'spline_ridge':
        s = SPLINE_SPACE
        return {'n_knots': trial.suggest_int('n_knots', *s['n_knots']),
                'alpha': trial.suggest_float('alpha', *s['alpha'], log=True)}
    raise ValueError(f"unknown model {model_name}")


def qtag(q):
    """Column tag for a quantile: 0.1 -> 'q10', 0.025 -> 'q2p5'."""
    return 'q' + f'{q * 100:g}'.replace('.', 'p')


def quantile_mid(quantiles):
    """Index of the quantile used as the point forecast: the median if listed, else the middle one."""
    qs = list(quantiles)
    return qs.index(0.5) if 0.5 in qs else len(qs) // 2


class QuantileModel:
    """Scaler + quantile model(s). The target is standardised by hand (quantiles survive a positive linear
    rescaling), because TransformedTargetRegressor cannot undo the scaling on several output columns.
    predict() returns an (n, len(quantiles)) array in the target's own units, sorted so quantiles never cross."""

    def __init__(self, model_name, params, seed, quantiles):
        self.model_name, self.params, self.seed, self.quantiles = model_name, dict(params), seed, list(quantiles)

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y, float)
        self.mu_, self.sd_ = y.mean(), (y.std() if y.std() > 0 else 1.0)
        z = (y - self.mu_) / self.sd_
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        w = None if sample_weight is None else np.asarray(sample_weight, float)
        p = dict(self.params)
        if self.model_name == 'lightgbm':
            p.pop('huber_alpha', None)
            self.models_ = [lgb.LGBMRegressor(**p, objective='quantile', alpha=q, subsample_freq=1,
                                              device_type=LGBM_DEVICE, random_state=self.seed, n_jobs=-1,
                                              verbose=-1).fit(Xs, z, sample_weight=w) for q in self.quantiles]
        elif self.model_name == 'catboost':
            qs = ','.join(f'{q:g}' for q in self.quantiles)
            loss = f'MultiQuantile:alpha={qs}' if len(self.quantiles) > 1 else f'Quantile:alpha={qs}'
            self.models_ = [cb.CatBoostRegressor(**p, loss_function=loss, random_state=self.seed,
                                                 verbose=False).fit(Xs, z, sample_weight=w)]
        else:
            raise ValueError(f"{self.model_name} has no quantile version here; QUANTILE_MODELS supports "
                             "lightgbm, catboost and tabpfn_ts")
        return self

    def predict(self, X):
        Xs = self.scaler_.transform(X)
        if self.model_name == 'lightgbm':
            z = np.column_stack([m.predict(Xs) for m in self.models_])
        else:
            z = np.asarray(self.models_[0].predict(Xs), float).reshape(len(Xs), -1)
        return np.sort(z, axis=1) * self.sd_ + self.mu_


def is_quantile_model(model_name):
    return QUANTILES is not None and model_name in QUANTILE_MODELS


_ACTIVE_TRANSFORM = None      # TARGET_TRANSFORM for the target being run (set in main), else None


class TargetTransformModel:
    """Wraps a model: fits it on f(y) and returns f^-1(prediction) (element-wise, so quantile arrays work too).
    f is increasing, so quantiles convert back exactly. Predictions on the transformed scale are clipped to the
    training range +- 3 SD before converting back, so an extrapolating model cannot blow up through expm1."""

    def __init__(self, inner, kind):
        self.inner, self.kind = inner, kind

    def _f(self, y):
        if self.kind == 'log':
            return np.log(np.asarray(y, float) + self.c_)
        if self.kind == 'sqrt':
            return np.sqrt(y)
        return self.pt_.transform(np.asarray(y, float).reshape(-1, 1)).ravel()

    def _finv(self, z):
        shape = np.shape(z)
        z = np.clip(np.asarray(z, float), self.lo_, self.hi_)
        if self.kind == 'log':
            return np.exp(z) - self.c_
        if self.kind == 'sqrt':
            return np.clip(z, 0, None) ** 2          # z < 0 would square back to a positive value
        out = self.pt_.inverse_transform(z.reshape(-1, 1)).reshape(shape)
        bad = ~np.isfinite(out)                      # Yeo-Johnson's inverse is undefined past a bound for some lambdas:
        if bad.any():                                # fall back to the training range there
            zb = np.clip(z[bad], self.zmin_, self.zmax_)
            out[bad] = self.pt_.inverse_transform(zb.reshape(-1, 1)).ravel()
        return out

    def fit(self, X, y, **kw):
        y = np.asarray(y, float)
        if self.kind == 'log':
            self.c_ = LOG_OFFSET if LOG_OFFSET is not None else 0.1 * np.median(y)
            if self.c_ <= 0 or (y + self.c_ <= 0).any():
                raise ValueError(f"TARGET_TRANSFORM 'log': y + c must be > 0 (c = {self.c_:g}); set LOG_OFFSET or "
                                 "use 'yeojohnson'")
        if self.kind == 'sqrt' and (y < 0).any():
            raise ValueError("TARGET_TRANSFORM 'sqrt' needs target >= 0; use 'yeojohnson'")
        if self.kind == 'yeojohnson':
            from sklearn.preprocessing import PowerTransformer
            self.pt_ = PowerTransformer(method='yeo-johnson', standardize=False).fit(y.reshape(-1, 1))
        z = self._f(y)
        self.zmin_, self.zmax_ = z.min(), z.max()
        self.lo_, self.hi_ = z.min() - 3 * z.std(), z.max() + 3 * z.std()
        self.inner.fit(X, z, **kw)
        return self

    def predict(self, X):
        return self._finv(self.inner.predict(X))


def transform_applies(model_name):
    if _ACTIVE_TRANSFORM is None:
        return False
    return TRANSFORM_MODELS == 'all' or is_quantile_model(model_name)


def build_model(model_name, params, seed, quantiles=None):
    if quantiles is not None:
        m = QuantileModel(model_name, params, seed, quantiles)
    else:
        m = _build_point_model(model_name, params, seed)
    return TargetTransformModel(m, _ACTIVE_TRANSFORM) if transform_applies(model_name) else m


def quantile_point(q):
    """Point forecast from an (n, len(QUANTILES)) array: the middle quantile, or Swanson's mean approximation."""
    if QUANTILE_POINT == 'swanson':
        k = {v: i for i, v in enumerate(QUANTILES)}
        return 0.3 * q[:, k[0.1]] + 0.4 * q[:, k[0.5]] + 0.3 * q[:, k[0.9]]
    return q[:, quantile_mid(QUANTILES)]


def _build_point_model(model_name, params, seed):
    """Scaler + model, with the target standardised on the training rows of each fit and predictions
    returned in the target's own units (the same scaling the original script applied by hand)."""
    p = dict(params)
    steps = [('scaler', StandardScaler())]
    if model_name == 'rf':
        model = RandomForestRegressor(**p, random_state=seed, n_jobs=-1)
    elif model_name == 'xgb':
        model = xgb.XGBRegressor(**p, objective='reg:squarederror', tree_method='hist',
                                 device=XGB_DEVICE, random_state=seed)
    elif model_name == 'catboost':
        model = cb.CatBoostRegressor(**p, random_state=seed, verbose=False)
    elif model_name == 'elastic_net':
        model = ElasticNet(**p, random_state=seed)
    elif model_name == 'mlp':
        p['hidden_layer_sizes'] = HIDDEN_LAYER_CHOICES[p['hidden_layer_sizes']]   # key -> layer sizes
        model = MLPRegressor(**p, random_state=seed)
    elif model_name == 'lightgbm':
        if lgb is None:
            raise ImportError("'lightgbm' is in MODELS_TO_USE but LightGBM is not installed: pip install lightgbm")
        loss = {}
        if LGBM_OBJECTIVE == 'huber':
            loss = {'objective': 'huber', 'alpha': p.pop('huber_alpha', LGBM_HUBER_ALPHA)}
        elif LGBM_OBJECTIVE == 'quantile':
            loss = {'objective': 'quantile', 'alpha': LGBM_QUANTILE}
        elif LGBM_OBJECTIVE != 'regression':
            raise ValueError(f"LGBM_OBJECTIVE {LGBM_OBJECTIVE!r}: use 'regression', 'huber' or 'quantile'")
        model = lgb.LGBMRegressor(**p, **loss, subsample_freq=1, device_type=LGBM_DEVICE, random_state=seed,
                                  n_jobs=-1, verbose=-1)
    elif model_name == 'svr':
        model = SVR(kernel='rbf', cache_size=1000, **p)
    elif model_name == 'spline_ridge':
        steps.append(('spline', SplineTransformer(n_knots=p['n_knots'], degree=3, extrapolation='linear')))
        model = Ridge(alpha=p['alpha'])
    else:
        raise ValueError(f"unknown model {model_name}")
    return TransformedTargetRegressor(regressor=Pipeline(steps + [('model', model)]),
                                      transformer=StandardScaler())


def fit_model(m, model_name, X, y, w=None):
    """Fit, passing sample weights through the scaler pipeline to the model when given."""
    inner = m.inner if isinstance(m, TargetTransformModel) else m
    if isinstance(inner, QuantileModel):
        return m.fit(X, y, sample_weight=w)
    if w is None:
        return m.fit(X, y)
    try:
        return m.fit(X, y, model__sample_weight=np.asarray(w, float))
    except TypeError as e:
        raise TypeError(f"{model_name} does not accept sample weights here ({e}); drop it from MODELS_TO_USE "
                        "or set SAMPLE_WEIGHTS = None") from None


def tune(model_name, X_train, y_train, seed, w=None):
    """Optuna search scored by mean MSE over expanding-window folds of the training years
    (weighted MSE when sample weights are used and WEIGHTED_TUNING_SCORE is True)."""
    folds = list(TimeSeriesSplit(n_splits=CV_SPLITS).split(X_train))
    # Quantile models are scored by mean pinball loss over their quantiles. LightGBM fits one model per quantile,
    # so it is tuned on the middle quantile only and those settings are reused for the others.
    tune_q = None
    if is_quantile_model(model_name):
        tune_q = [QUANTILES[quantile_mid(QUANTILES)]] if model_name == 'lightgbm' else list(QUANTILES)

    def objective(trial):
        params = suggest_params(trial, model_name, seed)
        scores = []
        for tr, va in folds:
            m = build_model(model_name, params, seed, tune_q)
            fit_model(m, model_name, X_train.iloc[tr], y_train.iloc[tr], None if w is None else w[tr])
            pred = m.predict(X_train.iloc[va])
            if not np.all(np.isfinite(pred)):
                return 1e10                                  # diverged (e.g. MLP with sgd)
            sw = w[va] if (w is not None and WEIGHTED_TUNING_SCORE) else None
            if tune_q is not None:
                scores.append(np.mean([mean_pinball_loss(y_train.iloc[va], pred[:, k], alpha=q, sample_weight=sw)
                                       for k, q in enumerate(tune_q)]))
            elif model_name == 'lightgbm' and LGBM_OBJECTIVE == 'quantile':   # score a quantile by its own loss
                scores.append(mean_pinball_loss(y_train.iloc[va], pred, alpha=LGBM_QUANTILE, sample_weight=sw))
            else:
                scores.append(mean_squared_error(y_train.iloc[va], pred, sample_weight=sw))
        return float(np.mean(scores))

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=N_TRIALS)
    return study.best_trial.params


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) < 3:
        return {'r2': np.nan, 'pearson': np.nan, 'mae': np.nan, 'rmse': np.nan, 'n': int(len(y_true))}
    r = pearsonr(y_true, y_pred)[0] if np.std(y_pred) > 0 else np.nan
    return {'r2': r2_score(y_true, y_pred), 'pearson': r, 'mae': mean_absolute_error(y_true, y_pred),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))), 'n': int(len(y_true))}


def baselines(dates, y, train_mask):
    """Persistence (yesterday, and the same day last week) and day-of-year climatology from the
    training rows (smoothed over CLIM_SMOOTH_DAYS), for every row of one county (series sorted by date)."""
    s = pd.Series(np.asarray(y, float), index=pd.DatetimeIndex(dates))
    lag1 = s.shift(1, freq='D').reindex(s.index)          # by calendar date, so gaps are not bridged
    lag7 = s.shift(7, freq='D').reindex(s.index)
    doy = np.minimum(s.index.dayofyear, 365)            # 31 Dec of leap years shares day 365
    clim_table = s[train_mask].groupby(doy[train_mask]).mean().reindex(range(1, 366))
    if CLIM_SMOOTH_DAYS > 1:                             # circular moving mean over day of year
        half = CLIM_SMOOTH_DAYS // 2
        wrapped = pd.concat([clim_table.iloc[-half:], clim_table, clim_table.iloc[:half]])
        smooth = wrapped.rolling(CLIM_SMOOTH_DAYS, center=True, min_periods=1).mean()
        clim_table = smooth.iloc[half:half + 365]
    clim = pd.Series(doy, index=s.index).map(clim_table)
    return {'persistence_lag1': lag1.values, 'persistence_lag7': lag7.values, 'climatology': clim.values}


_TABPFN_PIPELINE = {}


def tabpfn_ts_predict(dates, X, y, train_mask, seed, use_calendar, quantiles=None):
    """TabPFN-TS: training rows are the context, every later row is forecast from its predictors.
    Returns predictions for all rows (NaN for the training rows, which are not forecast); with `quantiles`,
    returns (median, (n, len(quantiles)) array)."""
    try:
        from tabpfn_time_series import (TabPFNTSPipeline, TabPFNMode, TABPFN_TS_DEFAULT_FEATURES)
    except ImportError as e:
        raise ImportError("'tabpfn_ts' is in MODELS_TO_USE but tabpfn-time-series is not installed: "
                          "pip install tabpfn-time-series") from e
    key = (use_calendar, seed)
    if key not in _TABPFN_PIPELINE:          # built once per run (local mode compiles the model, ~1 min)
        _TABPFN_PIPELINE[key] = TabPFNTSPipeline(
            max_context_length=TABPFN_MAX_CONTEXT,
            temporal_features=TABPFN_TS_DEFAULT_FEATURES if use_calendar else [],
            tabpfn_mode=TabPFNMode.CLIENT if TABPFN_MODE == 'client' else TabPFNMode.LOCAL,
            tabpfn_model_config={'random_state': seed})
    pipe = _TABPFN_PIPELINE[key]

    cov = X.reset_index(drop=True).copy()
    cov.columns = [f'cov_{i}' for i in range(cov.shape[1])]    # plain names; the pipeline adds its own
    ts = pd.Series(pd.DatetimeIndex(dates).normalize())
    y = pd.Series(np.asarray(y, float))
    ctx_rows = np.asarray(train_mask) & y.notna().values
    fut_rows = ~np.asarray(train_mask) & (ts > ts[np.asarray(train_mask)].max()).values
    context = pd.concat([ts[ctx_rows].rename('timestamp'), y[ctx_rows].rename('target'), cov[ctx_rows]], axis=1)
    future = pd.concat([ts[fut_rows].rename('timestamp'), cov[fut_rows]], axis=1)
    qs = sorted(set([0.5] + list(quantiles or [])))
    pred = pipe.predict_df(context.reset_index(drop=True), future_df=future.reset_index(drop=True), quantiles=qs)
    pred = pred.reset_index().set_index('timestamp')
    out = np.full(len(ts), np.nan)
    out[fut_rows] = ts[fut_rows].map(pred['target']).values
    if not quantiles:
        return out
    qout = np.full((len(ts), len(quantiles)), np.nan)
    for k, q in enumerate(quantiles):
        col = next((c for c in pred.columns if c == q or str(c) == str(q) or str(c) == f'{q:g}'), None)
        if col is None:
            raise KeyError(f"TabPFN-TS returned no column for quantile {q}: {list(pred.columns)}")
        qout[fut_rows, k] = ts[fut_rows].map(pred[col]).values
    qout[fut_rows] = np.sort(qout[fut_rows], axis=1)
    return out, qout


def skill(y_true, y_pred, y_ref):
    """MSE skill score 1 - MSE_model / MSE_reference, on the days where all three are available."""
    y_true, y_pred, y_ref = (np.asarray(a, float) for a in (y_true, y_pred, y_ref))
    ok = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(y_ref)
    if ok.sum() < 3:
        return np.nan
    ref = np.mean((y_true[ok] - y_ref[ok]) ** 2)
    return float(1 - np.mean((y_true[ok] - y_pred[ok]) ** 2) / ref) if ref > 0 else np.nan


# =============================================================================
# Pollen
# =============================================================================
def add_pollen(df):
    """Merge the daily pollen counts, keep the counties with enough coverage, add the P features and the
    'pollen_ok' row mask (True where every pollen feature is available). Returns (df, coverage table)."""
    path = POLLEN_FILE if os.path.isabs(POLLEN_FILE) or os.path.exists(POLLEN_FILE) else os.path.join(RNR_DIR, POLLEN_FILE)
    pol = pd.read_csv(path)
    col = POLLEN_COLUMN
    if col is None:
        others = [c for c in pol.columns if c not in ('datetime', 'FIPS') and c not in META_COLUMNS]
        if len(others) != 1:
            raise ValueError(f"{path}: set POLLEN_COLUMN; candidate columns {others}")
        col = others[0]
    pol = pol[['datetime', 'FIPS', col]].rename(columns={col: 'count'})
    pol['datetime'] = pd.to_datetime(pol['datetime'])
    pol = pol.dropna(subset=['count']).groupby(['FIPS', 'datetime'], as_index=False)['count'].mean()

    # Coverage: observed (not interpolated) days per county and year
    end = pd.to_datetime(df['datetime']).max()
    years = range(pd.Timestamp(TRAIN_START).year, end.year + 1)
    obs = pol[pol['datetime'].dt.year.isin(years)]
    cov = (obs.groupby(['FIPS', obs['datetime'].dt.year]).size()
           .unstack(fill_value=0).reindex(columns=list(years), fill_value=0))
    days = pd.Series({y: pd.Timestamp(f'{y}-12-31').dayofyear for y in years})
    cov = cov / days
    keep = cov.index[(cov >= POLLEN_MIN_COVERAGE).all(axis=1)]
    keep = sorted(set(keep) & set(df['FIPS']))
    if not keep:
        raise ValueError(f"no county has pollen on >= {POLLEN_MIN_COVERAGE:.0%} of days in every year {years.start}-"
                         f"{years.stop - 1}; lower POLLEN_MIN_COVERAGE")

    feats = []
    for f in keep:
        p = pol[pol['FIPS'] == f].set_index('datetime')['count'].sort_index()
        p = p.reindex(pd.date_range(p.index.min(), p.index.max(), freq='D'))
        p = np.sqrt(p.clip(lower=0).interpolate(limit=POLLEN_MAX_GAP, limit_area='inside'))
        out = pd.DataFrame(index=p.index)
        if POLLEN_FEATURES == 'daily':
            for lag in POLLEN_LAGS:
                out[f'pollen_sqrt_lag{lag}'] = p.shift(lag)
        out['pollen_sqrt_mean7'] = p.rolling(7, min_periods=7).mean()       # same window as the target
        if POLLEN_FEATURES == 'weekly':
            out['pollen_sqrt_mean7_prev'] = out['pollen_sqrt_mean7'].shift(7)  # the week before
        out['pollen_ok'] = out.notna().all(axis=1)
        out['FIPS'] = f
        feats.append(out.rename_axis('datetime').reset_index())
    feats = pd.concat(feats, ignore_index=True)
    df = df[df['FIPS'].isin(keep)].copy()
    df['_dt'] = pd.to_datetime(df['datetime'])
    df = df.merge(feats.rename(columns={'datetime': '_dt'}), on=['FIPS', '_dt'], how='left').drop(columns='_dt')
    df['pollen_ok'] = df['pollen_ok'].fillna(False).astype(bool)
    cov.columns = [f'coverage_{y}' for y in cov.columns]
    cov['used'] = cov.index.isin(keep)
    return df, cov


# =============================================================================
# One group of counties (a single county at the local scale)
# =============================================================================
def split_sets(dates):
    return np.select([(dates >= TRAIN_START) & (dates <= TRAIN_END),
                      (dates > TRAIN_END) & (dates <= TEST_END),
                      dates > TEST_END], ['train', 'test', 'holdout'], default='unused')


def county_summary(dates, y, sets, preds, weights, best_params, timing, predictors, use_rows=None, qpreds=None):
    """Predictions table and summary for one county; baselines are always that county's own.
    use_rows: optional mask of the days that count (the pollen comparison); others are not scored."""
    train, test, hold = sets == 'train', sets == 'test', sets == 'holdout'
    base = baselines(dates, y, train)
    out = pd.DataFrame({'datetime': dates.dt.strftime('%Y-%m-%d'), 'set': sets, 'y_true': y.values})
    if use_rows is not None:
        out['scored'] = use_rows
        test, hold = test & use_rows, hold & use_rows
    for name, p in {**preds, **base}.items():
        out[name] = p
    for name, q in (qpreds or {}).items():
        for k, qq in enumerate(QUANTILES):
            out[f'{name}_{qtag(qq)}'] = q[:, k]
    summary = {'weights': weights, 'best_params': best_params, 'timing': timing, 'predictors': list(predictors),
               'n_train': int((train if use_rows is None else train & use_rows).sum()),
               'n_test': int(test.sum()), 'n_holdout': int(hold.sum())}
    for name in list(preds) + list(base):
        for set_name, mask in [('test', test), ('holdout', hold)]:
            for k, v in metrics(y[mask], out.loc[mask, name]).items():
                summary[f'{name}_{set_name}_{k}'] = v
            for ref, tag in [('climatology', 'clim'), ('persistence_lag1', 'pers1'), ('persistence_lag7', 'pers7')]:
                if name != ref:
                    summary[f'{name}_{set_name}_ss_{tag}'] = skill(y[mask], out.loc[mask, name], out.loc[mask, ref])
            if 'lightgbm' in MODELS_TO_USE and LGBM_OBJECTIVE == 'quantile':
                yt, yp = np.asarray(y[mask], float), np.asarray(out.loc[mask, name], float)
                ok = np.isfinite(yt) & np.isfinite(yp)
                if ok.sum() >= 3:
                    summary[f'{name}_{set_name}_pinball'] = mean_pinball_loss(yt[ok], yp[ok], alpha=LGBM_QUANTILE)
                    summary[f'{name}_{set_name}_coverage'] = float(np.mean(yt[ok] <= yp[ok]))
    # Quantile forecasts: pinball loss and coverage per quantile; coverage and width of the outer interval
    for name, q in (qpreds or {}).items():
        for set_name, mask in [('test', test), ('holdout', hold)]:
            yt, qp = np.asarray(y[mask], float), q[np.asarray(mask)]
            ok = np.isfinite(yt) & np.isfinite(qp).all(axis=1)
            if ok.sum() < 3:
                continue
            yt, qp = yt[ok], qp[ok]
            losses = []
            for k, qq in enumerate(QUANTILES):
                losses.append(mean_pinball_loss(yt, qp[:, k], alpha=qq))
                summary[f'{name}_{set_name}_pinball_{qtag(qq)}'] = losses[-1]
                summary[f'{name}_{set_name}_coverage_{qtag(qq)}'] = float(np.mean(yt <= qp[:, k]))
            summary[f'{name}_{set_name}_pinball_mean'] = float(np.mean(losses))
            if len(QUANTILES) > 1:
                summary[f'{name}_{set_name}_interval_coverage'] = float(np.mean((yt >= qp[:, 0]) & (yt <= qp[:, -1])))
                summary[f'{name}_{set_name}_interval_width'] = float(np.mean(qp[:, -1] - qp[:, 0]))
    if qpreds:
        summary['interval_nominal'] = QUANTILES[-1] - QUANTILES[0]
    return out, summary


def prepare_group(df_group, target):
    """Sort the group's rows as the models see them and work out the training-row mask.
    Returns (sorted df, dates, sets, fit mask, use_rows)."""
    df_group = df_group.sort_values(['datetime', 'FIPS']).reset_index(drop=True)   # time order for the CV folds
    dates = pd.to_datetime(df_group['datetime'])
    sets = split_sets(dates)
    fit = (sets == 'train') & df_group[target].notna().values   # days with a missing target are not fitted
    use_rows = df_group['pollen_ok'].values.astype(bool) if POLLEN_MODE else None
    if use_rows is not None:                   # pollen comparison: every input set uses the same days
        fit = fit & use_rows
    return df_group, dates, sets, fit, use_rows


def group_models(df_group, target, verbose=False):
    """The models this group's ensemble uses: MODELS_TO_USE, minus TabPFN-TS in pooled models and minus SVR
    in models with more than SVR_MAX_ROWS training rows."""
    pooled = df_group['FIPS'].nunique() > 1
    n_fit = int(prepare_group(df_group, target)[3].sum())
    out = []
    for m in MODELS_TO_USE:
        if pooled and m in NOT_TUNED:
            continue
        if m == 'svr' and n_fit > SVR_MAX_ROWS:
            if verbose:
                print(f"    svr left out: {n_fit} training rows > SVR_MAX_ROWS ({SVR_MAX_ROWS})")
            continue
        out.append(m)
    if not out:
        raise ValueError(f"no model left for this group (MODELS_TO_USE {MODELS_TO_USE})")
    return out


def run_group(df_group, target, predictors, seed, use_calendar=True, existing=None):
    """Fit the group's models on its pooled rows (one county at the local scale), then score each county on its
    own rows. `existing` (from load_existing): models already fitted for this group, which are reused rather
    than refitted. The ensemble always uses group_models(): MODELS_TO_USE, with the pooled-scale exclusions.
    Returns {FIPS: (predictions table, summary)}."""
    models = group_models(df_group, target, verbose=True)
    df_group, dates, sets, fit, use_rows = prepare_group(df_group, target)
    train, test = sets == 'train', sets == 'test'
    fips = df_group['FIPS'].values
    counties = list(pd.unique(fips))
    if train.sum() < 100 or test.sum() == 0 or (sets == 'holdout').sum() == 0:
        raise ValueError(f"too few rows: train {train.sum()}, test {test.sum()}, holdout {(sets == 'holdout').sum()}")
    if fit.sum() < 100:
        raise ValueError(f"only {fit.sum()} training days to fit on")

    X = df_group[predictors].fillna(0)          # remaining gaps -> 0, as in the original script
    y = df_group[target]

    w_fit = None
    if SAMPLE_WEIGHTS is not None:
        w_fit = np.asarray(SAMPLE_WEIGHTS(y[fit].values, dates[fit].values), float)
        if w_fit.shape != (fit.sum(),) or not np.all(np.isfinite(w_fit)) or (w_fit < 0).any():
            raise ValueError('SAMPLE_WEIGHTS must return one finite, non-negative weight per training day')

    existing = existing or {}
    preds = dict(existing.get('preds', {}))
    qpreds = dict(existing.get('qpreds', {}))
    best_params = dict(existing.get('best_params', {}))
    timing = dict(existing.get('timing', {}))
    to_fit = [m for m in models if m not in preds]
    if existing:
        print(f"    reusing {sorted(preds)}; fitting {to_fit if to_fit else 'nothing'}; ensemble of {models}",
              flush=True)
    for model_name in to_fit:
        t0 = time.time()
        if model_name in NOT_TUNED:
            if is_quantile_model(model_name):
                preds[model_name], qpreds[model_name] = tabpfn_ts_predict(dates, X, y, fit, seed, use_calendar,
                                                                          QUANTILES)
                if QUANTILE_POINT != 'median':        # (TARGET_TRANSFORM is not applied to TabPFN-TS)
                    preds[model_name] = quantile_point(qpreds[model_name])
            else:
                preds[model_name] = tabpfn_ts_predict(dates, X, y, fit, seed, use_calendar)
            best_params[model_name] = {'mode': TABPFN_MODE, 'calendar_features': use_calendar}
            t_fit = time.time() - t0
            timing[model_name] = {'tune_s': 0.0, 'fit_s': round(t_fit, 1)}
            print(f"    {model_name:<12} no tuning{'':>36} | fit {t_fit:6.1f} s (1 fit)      | "
                  f"total {t_fit:7.1f} s", flush=True)
            continue
        params = tune(model_name, X[fit], y[fit], seed, w_fit)
        t_tune = time.time() - t0
        best_params[model_name] = params
        copies = []
        quants = list(QUANTILES) if is_quantile_model(model_name) else None
        n_copies = 1 if model_name in DETERMINISTIC else ENSEMBLE_COPIES
        for k in range(n_copies):
            m = build_model(model_name, params, seed + k, quants)
            fit_model(m, model_name, X[fit], y[fit], w_fit)
            copies.append(m.predict(X))
        if quants is not None:                       # (n, K): average the copies, then the point forecast
            qpreds[model_name] = np.sort(np.mean(copies, axis=0), axis=1)
            preds[model_name] = quantile_point(qpreds[model_name])
        else:
            preds[model_name] = np.mean(copies, axis=0)
        t_fit = time.time() - t0 - t_tune
        timing[model_name] = {'tune_s': round(t_tune, 1), 'fit_s': round(t_fit, 1)}
        print(f"    {model_name:<12} tune {t_tune:7.1f} s ({N_TRIALS} trials x {CV_SPLITS} folds) | "
              f"fit {t_fit:6.1f} s ({n_copies} cop{'y' if n_copies == 1 else 'ies'}) | total {t_tune + t_fit:7.1f} s",
              flush=True)

    # Ensemble weights from the test year only (inverse MSE over all rows of the group); the same weights are
    # used for the holdout. Only the models in `models` take part; other stored models are scored but not used.
    scored = test & y.notna().values
    if use_rows is not None:
        scored = scored & use_rows
    w_test = None
    if SAMPLE_WEIGHTS is not None and WEIGHTED_TUNING_SCORE:
        w_test = np.asarray(SAMPLE_WEIGHTS(y[scored].values, dates[scored].values), float)
    test_mse = {m: mean_squared_error(y[scored], preds[m][scored], sample_weight=w_test)
                if np.all(np.isfinite(preds[m][scored])) else np.inf for m in models}
    inv = {m: (1 / v if np.isfinite(v) and v > 0 else 0.0) for m, v in test_mse.items()}
    total = sum(inv.values())
    weights = {m: (w / total if total > 0 else 1 / len(inv)) for m, w in inv.items()}
    # Weighted mean over the models with a prediction on each row (TabPFN-TS has none for training rows)
    P = np.column_stack([preds[m] for m in models])
    W = np.where(np.isfinite(P), np.array([weights[m] for m in models]), 0.0)
    wsum = W.sum(axis=1)
    preds['ensemble'] = np.where(wsum > 0, (W * np.nan_to_num(P)).sum(axis=1) / np.where(wsum > 0, wsum, 1),
                                 np.nan)

    # Ensemble quantiles: for each quantile, a weighted mean of the quantile models' forecasts, weights = inverse
    # pinball loss on the test year (as the point ensemble uses inverse MSE); rows sorted so quantiles never cross.
    q_weights = {}
    qm = [m for m in qpreds if m in models]
    if qm:
        ens_q = np.full((len(y), len(QUANTILES)), np.nan)
        for k, q in enumerate(QUANTILES):
            loss = {}
            for m in qm:
                pk = qpreds[m][scored, k]
                ok = np.isfinite(pk)
                loss[m] = mean_pinball_loss(y[scored][ok], pk[ok], alpha=q) if ok.sum() >= 3 else np.inf
            inv_q = {m: (1 / v if np.isfinite(v) and v > 0 else 0.0) for m, v in loss.items()}
            tot = sum(inv_q.values())
            q_weights[qtag(q)] = {m: (v / tot if tot > 0 else 1 / len(qm)) for m, v in inv_q.items()}
            Pk = np.column_stack([qpreds[m][:, k] for m in qm])
            Wk = np.where(np.isfinite(Pk), np.array([q_weights[qtag(q)][m] for m in qm]), 0.0)
            ws = Wk.sum(axis=1)
            ens_q[:, k] = np.where(ws > 0, (Wk * np.nan_to_num(Pk)).sum(axis=1) / np.where(ws > 0, ws, 1), np.nan)
        okr = np.isfinite(ens_q).all(axis=1)
        ens_q[okr] = np.sort(ens_q[okr], axis=1)
        qpreds['ensemble'] = ens_q

    results = {}
    for f in counties:
        rows = np.flatnonzero(fips == f)
        out, summary = county_summary(dates.iloc[rows].reset_index(drop=True), y.iloc[rows].reset_index(drop=True),
                                      sets[rows], {m: p[rows] for m, p in preds.items()}, weights, best_params,
                                      timing, predictors, None if use_rows is None else use_rows[rows],
                                      {m: q[rows] for m, q in qpreds.items()})
        if q_weights:
            summary['quantile_weights'] = q_weights
        summary['ensemble_models'] = list(models)
        summary['models_fitted'] = sorted(m for m in preds if m != 'ensemble')
        summary['n_counties_in_model'] = len(counties)
        for m, t in timing.items():                  # this county's share of the group's time
            summary[f'time_{m}_s'] = (t['tune_s'] + t['fit_s']) / len(counties)
        results[f] = (out, summary)
    return results


# =============================================================================
# Resuming: reuse fitted models, add new ones, rebuild the ensemble
# =============================================================================
def settings_fingerprint(target_key, input_set, scale):
    """Everything that changes what a fitted model learns. A finished run is only extended when this matches."""
    return {'target': target_key, 'input_set': input_set, 'scale': scale,
            'split': [TRAIN_START, TRAIN_END, TEST_END], 'n_trials': N_TRIALS, 'cv_splits': CV_SPLITS,
            'ensemble_copies': ENSEMBLE_COPIES, 'random_state': RANDOM_STATE,
            'quantiles': None if QUANTILES is None else list(QUANTILES),
            'quantile_models': list(QUANTILE_MODELS) if QUANTILES is not None else None,
            'lightgbm_loss': [LGBM_OBJECTIVE, LGBM_HUBER_ALPHA, LGBM_QUANTILE],
            'sample_weights': None if SAMPLE_WEIGHTS is None else _describe(SAMPLE_WEIGHTS),
            'weighted_tuning_score': WEIGHTED_TUNING_SCORE if SAMPLE_WEIGHTS is not None else None,
            'pollen': [POLLEN_FILE, POLLEN_COLUMN, POLLEN_MAX_GAP, POLLEN_FEATURES,
                       list(POLLEN_LAGS) if POLLEN_FEATURES == 'daily' else None, POLLEN_MIN_COVERAGE]
                      if POLLEN_MODE else None,
            'target_transform': None if not (TARGET_TRANSFORM and target_key in TRANSFORM_TARGETS)
                                else [TARGET_TRANSFORM, TRANSFORM_MODELS, LOG_OFFSET],
            'quantile_point': None if QUANTILE_POINT == 'median' else QUANTILE_POINT,
            'per_county_features': PER_COUNTY_FEATURES, 'tabpfn': [TABPFN_MODE, TABPFN_CALENDAR_FEATURES,
                                                                   TABPFN_MAX_CONTEXT]}


def check_fingerprint(meta, fp, run_name):
    old = meta.get('fingerprint')
    if old is None:
        print(f"NOTE: {run_name} was started before settings were recorded; assuming they are unchanged.")
        return
    old, new = json.loads(json.dumps(old, default=str)), json.loads(json.dumps(fp, default=str))
    diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    if diff:
        raise ValueError(f"{run_name}: settings differ from the finished run ({', '.join(diff)}): "
                         + '; '.join(f"{k}: run {old.get(k)!r} vs now {new.get(k)!r}" for k in diff)
                         + ". Restore them, or use a new RUN_SUFFIX.")


def load_existing(df_group, target, members, fips_dir, summaries):
    """Stored predictions of the models already fitted for this group, aligned to the rows run_group uses."""
    df_sorted = prepare_group(df_group, target)[0]
    keys = df_sorted['FIPS'].astype(str) + '|' + pd.to_datetime(df_sorted['datetime']).dt.strftime('%Y-%m-%d')
    fitted = set.intersection(*(set(s.get('best_params', {})) for s in summaries.values()))
    preds, qpreds = {}, {}
    tables = []
    for f in members:
        d = pd.read_csv(os.path.join(fips_dir, f'{f}_predictions.csv'))
        d.index = str(f) + '|' + pd.to_datetime(d['datetime']).dt.strftime('%Y-%m-%d')
        tables.append(d)
    d = pd.concat(tables).reindex(keys.values)
    for m in fitted:
        if m not in d:
            continue                                     # listed but no column: refit it
        preds[m] = d[m].to_numpy(float)
        if QUANTILES is not None:
            qcols = [f'{m}_{qtag(q)}' for q in QUANTILES]
            if all(c in d for c in qcols):
                qpreds[m] = d[qcols].to_numpy(float)
    first = next(iter(summaries.values()))
    return {'preds': preds, 'qpreds': qpreds,
            'best_params': {m: first['best_params'][m] for m in preds},
            'timing': {m: first.get('timing', {}).get(m, {'tune_s': 0.0, 'fit_s': 0.0}) for m in preds}}


# =============================================================================
# Main
# =============================================================================
VALID_SCALES = ('local', 'regional', 'national')


def _describe(fn):
    import inspect
    try:
        return inspect.getsource(fn).strip()
    except (OSError, TypeError):
        return repr(fn)


def effective_suffix(suffix):
    """Pollen-mode runs always get '_pollen' in their folder names, so they never mix with the main runs."""
    if not POLLEN_MODE:
        return suffix
    tag = '_pollen' if POLLEN_FEATURES == 'daily' else '_pollen_wk'      # new folders: earlier runs are kept
    return suffix if suffix.endswith(tag) else suffix + tag


def models_for(target_key):
    """The model set for a target: MODELS_BY_TARGET[target_key] if given, else MODELS_TO_USE."""
    if MODELS_BY_TARGET and target_key in MODELS_BY_TARGET:
        models = list(MODELS_BY_TARGET[target_key])
        if not models:
            raise ValueError(f"MODELS_BY_TARGET[{target_key!r}] is empty")
        return models
    return list(MODELS_TO_USE)


def pilot_list():
    """PILOT_FIPS as a set of ints (None = all counties)."""
    if PILOT_FIPS is None:
        return None
    if isinstance(PILOT_FIPS, str):
        path = PILOT_FIPS if os.path.exists(PILOT_FIPS) else os.path.join(RNR_DIR, PILOT_FIPS)
        return set(pd.read_csv(path)['FIPS'].astype(int))
    return set(int(f) for f in PILOT_FIPS)


def main(target_key, input_set, suffix=None, scale='local'):
    """Run one target x input set x scale, with that target's model set (see MODELS_BY_TARGET)."""
    global MODELS_TO_USE, _ACTIVE_TRANSFORM
    if TARGET_TRANSFORM not in (None, 'log', 'sqrt', 'yeojohnson'):
        raise ValueError(f"TARGET_TRANSFORM {TARGET_TRANSFORM!r}: use None, 'log', 'sqrt' or 'yeojohnson'")
    if TRANSFORM_MODELS not in ('quantile', 'all'):
        raise ValueError("TRANSFORM_MODELS: use 'quantile' or 'all'")
    if QUANTILE_POINT not in ('median', 'swanson'):
        raise ValueError("QUANTILE_POINT: use 'median' or 'swanson'")
    if MODELS_BY_TARGET:
        unknown = set(MODELS_BY_TARGET) - set(RUN_OPTIONS)
        if unknown:
            raise ValueError(f"MODELS_BY_TARGET has unknown target(s) {sorted(unknown)}; use {list(RUN_OPTIONS)}")
    saved = MODELS_TO_USE
    MODELS_TO_USE = models_for(target_key)       # every function below reads MODELS_TO_USE
    _ACTIVE_TRANSFORM = TARGET_TRANSFORM if target_key in TRANSFORM_TARGETS else None
    try:
        if MODELS_TO_USE != saved:
            print(f"Models for target {target_key!r} (MODELS_BY_TARGET): {MODELS_TO_USE}")
        if _ACTIVE_TRANSFORM:
            print(f"Target transform {_ACTIVE_TRANSFORM!r} for {target_key!r}, applied to "
                  f"{'all models' if TRANSFORM_MODELS == 'all' else 'the quantile models'}")
            if TRANSFORM_MODELS == 'quantile' and QUANTILES is None:
                print("WARNING: TRANSFORM_MODELS = 'quantile' but QUANTILES is None, so no model is transformed")
        return _main_one(target_key, input_set, suffix, scale)
    finally:
        MODELS_TO_USE = saved
        _ACTIVE_TRANSFORM = None


def _main_one(target_key, input_set, suffix=None, scale='local'):
    """scale: 'local' = one model per county, 'regional' = one per level II ecoregion (REGION_COLUMN),
    'national' = one for all counties. Every scale writes the same per-county files, so they can be compared
    county by county."""
    suffix = effective_suffix(RUN_SUFFIX if suffix is None else suffix)
    unknown_models = set(MODELS_TO_USE) - {'rf', 'xgb', 'catboost', 'elastic_net', 'mlp', 'lightgbm', 'tabpfn_ts',
                                           'svr', 'spline_ridge'}
    if unknown_models:
        raise ValueError(f"unknown model(s) {sorted(unknown_models)} in MODELS_TO_USE")
    if QUANTILES is not None:
        if list(QUANTILES) != sorted(set(QUANTILES)) or not all(0 < q < 1 for q in QUANTILES):
            raise ValueError(f"QUANTILES {QUANTILES}: distinct values between 0 and 1, in increasing order")
        if 'lightgbm' in QUANTILE_MODELS and 'lightgbm' in MODELS_TO_USE and LGBM_OBJECTIVE != 'regression':
            raise ValueError("QUANTILES makes LightGBM a quantile model; set LGBM_OBJECTIVE = 'regression'")
        bad = [m for m in QUANTILE_MODELS if m not in ('lightgbm', 'catboost', 'tabpfn_ts')]
        if bad:
            raise ValueError(f"QUANTILE_MODELS {bad}: only lightgbm, catboost and tabpfn_ts have quantile versions")
        if not any(m in MODELS_TO_USE for m in QUANTILE_MODELS):
            raise ValueError("QUANTILES is set but none of QUANTILE_MODELS is in MODELS_TO_USE")
        if QUANTILE_POINT == 'swanson' and not {0.1, 0.5, 0.9} <= set(QUANTILES):
            raise ValueError("QUANTILE_POINT 'swanson' needs 0.1, 0.5 and 0.9 in QUANTILES")
        if 0.5 not in QUANTILES:
            print(f"WARNING: 0.5 is not in QUANTILES {QUANTILES}: the quantile models' point forecast is the "
                  f"{QUANTILES[quantile_mid(QUANTILES)]} quantile, not the median")
    if ('lightgbm' in MODELS_TO_USE and LGBM_OBJECTIVE == 'quantile' and LGBM_QUANTILE != 0.5
            and len(MODELS_TO_USE) > 1):
        print(f"WARNING: LightGBM predicts the {LGBM_QUANTILE} quantile but is averaged with mean forecasts in the "
              "ensemble; set MODELS_TO_USE = ['lightgbm'] for a pure quantile forecast.")
    if scale not in VALID_SCALES:
        raise ValueError(f"scale {scale!r}: use one of {VALID_SCALES}")
    opts = RUN_OPTIONS[target_key]
    target, path = opts['target'], f"{RNR_DIR}/{opts['file']}"
    scale_tag = '' if scale == 'local' else f'_{scale}'     # local runs keep their old folder names
    run_name = f"{target_key}_{input_set.replace('+', '')}{scale_tag}_forward{suffix}"
    out_dir = os.path.join(OUTPUT_DIR, 'outputs_forward', run_name)
    fips_dir = os.path.join(out_dir, 'fips_results')
    os.makedirs(fips_dir, exist_ok=True)
    fingerprint = settings_fingerprint(target_key, input_set, scale)
    meta_path = os.path.join(out_dir, 'run_metadata.json')
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            check_fingerprint(json.load(fh), fingerprint, run_name)

    df = pd.read_csv(path)
    if target == 'Intensity_trend' and target not in df.columns:
        df[target] = df['Intensity'] - df['Intensity_seasonal'] - df['Intensity_residual']
    assert target in df.columns, f"{target} is not a column of {path}"
    print(f"Reading {os.path.abspath(path)}")
    describe_decomposition(df)
    if 'sin_annual' not in df.columns or 'cos_annual' not in df.columns:
        df = add_harmonics(df)                 # deterministic from the date, so safe to add here
    if POLLEN_MODE:
        df, coverage = add_pollen(df)
        coverage.to_csv(os.path.join(out_dir, 'pollen_coverage.csv'))
        print(f"Pollen mode: {coverage['used'].sum()} of {len(coverage)} counties with pollen data have >= "
              f"{POLLEN_MIN_COVERAGE:.0%} coverage in every year (pollen_coverage.csv)")
    predictors, group_sizes = select_predictors(df.columns, input_set)
    use_calendar = ('H' in group_sizes) if TABPFN_CALENDAR_FEATURES is None else bool(TABPFN_CALENDAR_FEATURES)
    # Same-day Intensity columns are targets, never predictors
    assert not set(predictors) & set(ALL_TARGET_COLUMNS)

    fips_list = sorted(df['FIPS'].unique())
    pilot = pilot_list()
    if pilot is not None:
        fips_list = [f for f in fips_list if f in pilot]

    # Per-county predictors: the county's own list, filtered to the input set's groups
    county_predictors = {f: predictors for f in fips_list}
    feature_mode = 'all columns of the modelling file'
    if PER_COUNTY_FEATURES:
        fpath = f"{RNR_DIR}/{opts['features']}"
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"{fpath} not found: run build_final_modeling_dfs.py, "
                                    "or set PER_COUNTY_FEATURES = False")
        lists = pd.read_csv(fpath).groupby('FIPS')['feature'].apply(set)
        missing = [f for f in fips_list if f not in lists.index]
        if missing:
            raise ValueError(f"no feature list for {len(missing)} counties, e.g. {missing[:5]}")
        # Pollen features are not in the selection lists: every county gets all of them
        county_predictors = {f: [c for c in predictors if c in lists[f] or c.startswith('pollen_')]
                             for f in fips_list}
        feature_mode = f'per county, from {opts["features"]}'

    # Groups of counties that share one model; a pooled model uses the union of its counties' lists
    if scale == 'local':
        groups = {f: [f] for f in fips_list}
    elif scale == 'regional':
        region = df.drop_duplicates('FIPS').set_index('FIPS')[REGION_COLUMN]
        groups = {}
        for f in fips_list:
            groups.setdefault(region[f], []).append(f)
    else:
        groups = {'national': list(fips_list)}
    group_predictors = {g: [c for c in predictors if any(c in county_predictors[f] for f in members)]
                        for g, members in groups.items()}
    sizes = pd.Series({g: len(v) for g, v in group_predictors.items()})
    group_sizes['predictors_per_model'] = f'{sizes.min()}-{sizes.max()}'

    if not os.path.exists(meta_path):
        with open(meta_path, 'w') as f:
            json.dump({'run_name': run_name, 'started': datetime.now().isoformat(timespec='seconds'),
                       'input_file': path, 'target': target, 'input_set': input_set, 'scale': scale,
                       'pollen': {'file': POLLEN_FILE, 'max_gap': POLLEN_MAX_GAP, 'lags': list(POLLEN_LAGS),
                                  'min_coverage': POLLEN_MIN_COVERAGE} if POLLEN_MODE else None,
                       'region_column': REGION_COLUMN if scale == 'regional' else None,
                       'groups': {str(g): [int(x) for x in m] for g, m in groups.items()},
                       'group_sizes': group_sizes, 'feature_lists': feature_mode,
                       'predictors_union': predictors,
                       'split': {'train': [TRAIN_START, TRAIN_END], 'test_end': TEST_END},
                       'models': MODELS_TO_USE, 'models_by_target': MODELS_BY_TARGET,
                       'n_trials': N_TRIALS, 'cv_splits': CV_SPLITS,
                       'tabpfn': {'mode': TABPFN_MODE, 'calendar_features': use_calendar,
                                  'max_context': TABPFN_MAX_CONTEXT,
                                  'note': 'local scale only'} if 'tabpfn_ts' in MODELS_TO_USE else None,
                       'climatology_smoothing_days': CLIM_SMOOTH_DAYS,
                       'quantiles': {'quantiles': list(QUANTILES),
                                     'models': [m for m in QUANTILE_MODELS if m in MODELS_TO_USE],
                                     'point_forecast': QUANTILES[quantile_mid(QUANTILES)]}
                                    if QUANTILES is not None else None,
                       'lightgbm_loss': {'objective': LGBM_OBJECTIVE,
                                         'huber_alpha': ('tuned' if LGBM_HUBER_ALPHA is None else LGBM_HUBER_ALPHA)
                                         if LGBM_OBJECTIVE == 'huber' else None,
                                         'quantile': LGBM_QUANTILE if LGBM_OBJECTIVE == 'quantile' else None}
                                         if 'lightgbm' in MODELS_TO_USE else None,
                       'sample_weights': None if SAMPLE_WEIGHTS is None else _describe(SAMPLE_WEIGHTS),
                       'weighted_tuning_score': WEIGHTED_TUNING_SCORE if SAMPLE_WEIGHTS is not None else None,
                       'target_transform': {'transform': _ACTIVE_TRANSFORM, 'models': TRANSFORM_MODELS}
                                           if _ACTIVE_TRANSFORM else None,
                       'quantile_point': QUANTILE_POINT if QUANTILES is not None else None,
                       'ensemble_copies': ENSEMBLE_COPIES, 'random_state': RANDOM_STATE,
                       'n_counties': len(fips_list), 'fingerprint': fingerprint}, f, indent=2, default=str)

    print(f"{run_name}: target {target}, scale {scale}, {len(fips_list)} counties in {len(groups)} model(s), "
          f"feature lists {feature_mode}")
    print(f"Predictors available {group_sizes}")
    print(f"Writing to {out_dir}")

    rows, failed, changed = [], [], False
    for i, (g, members) in enumerate(groups.items(), 1):
        paths = {f: os.path.join(fips_dir, f'{f}_summary.json') for f in members}
        label = f"[{i}/{len(groups)}] {g}" + ('' if scale == 'local' else f" ({len(members)} counties)")
        df_g = df[df['FIPS'].isin(members)]
        existing = None
        if all(os.path.exists(p) for p in paths.values()):
            olds = {}
            for f, p in paths.items():
                with open(p) as fh:
                    olds[f] = json.load(fh)
            wanted = group_models(df_g, target)
            fitted = set.intersection(*(set(s.get('best_params', {})) for s in olds.values()))
            first = next(iter(olds.values()))
            in_ensemble = first.get('ensemble_models') or list(first.get('weights', {}))
            if set(wanted) <= fitted and set(in_ensemble) == set(wanted):
                rows.extend(olds.values())               # finished with exactly these models: nothing to do
                continue
            if any(s.get('predictors') != group_predictors[g] for s in olds.values()):
                raise ValueError(f"{run_name}, group {g}: the predictors differ from the finished run (rebuilt "
                                 "modelling files or feature lists?). Use a new RUN_SUFFIX.")
            existing = load_existing(df_g, target, members, fips_dir, olds)
        t0 = time.time()
        print(f"{label}: {len(group_predictors[g])} predictors", flush=True)
        try:
            results = run_group(df_g, target, group_predictors[g], RANDOM_STATE, use_calendar, existing)
            for f, (out, summary) in results.items():
                summary['FIPS'] = int(f)
                summary['scale'] = scale
                summary['model_group'] = str(g)
                out.to_csv(os.path.join(fips_dir, f'{f}_predictions.csv'), index=False)
                with open(paths[f], 'w') as fh:
                    json.dump(summary, fh, indent=2, default=float)
                rows.append(summary)
            changed = True
            sub = pd.DataFrame([r for f, (o, r) in results.items()])
            print(f"{label}: holdout R2 ensemble {sub['ensemble_holdout_r2'].median():.3f} | "
                  f"persistence {sub['persistence_lag1_holdout_r2'].median():.3f} | "
                  f"climatology {sub['climatology_holdout_r2'].median():.3f} | "
                  f"skill vs climatology {sub['ensemble_holdout_ss_clim'].median():.3f}"
                  f"{'' if scale == 'local' else ' (medians over counties)'} ({(time.time() - t0) / 60:.1f} min)")
        except Exception as e:
            failed.append((g, str(e)))
            print(f"{label}: FAILED - {e}")
        gc.collect()

    if changed:                                          # record which models the run now has
        with open(meta_path) as fh:
            meta = json.load(fh)
        fitted_all = sorted({m for r in rows for m in r.get('models_fitted', r.get('best_params', {}))})
        meta.setdefault('fingerprint', fingerprint)
        meta['models_fitted'] = fitted_all
        meta['ensemble_models'] = list(MODELS_TO_USE)
        meta.setdefault('history', []).append({'time': datetime.now().isoformat(timespec='seconds'),
                                               'ensemble_models': list(MODELS_TO_USE),
                                               'models_fitted': fitted_all})
        with open(meta_path, 'w') as fh:
            json.dump(meta, fh, indent=2, default=str)

    flat = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows])
    flat.to_csv(os.path.join(out_dir, 'overall_summary.csv'), index=False)
    if len(flat):
        cols = [c for c in flat.columns if c.endswith('_r2')]
        print('\nMean R2 across counties:')
        print(flat[cols].mean().round(3).to_string())
        cols = [c for c in flat.columns if c.endswith('_holdout_ss_clim')]
        print('\nHoldout skill vs climatology (1 - MSE/MSE_clim), median across counties:')
        print(flat[cols].median().round(3).to_string())
        tcols = [c for c in flat.columns if c.startswith('time_')]
        print('\nMean minutes per county, by model:')
        print((flat[tcols].mean() / 60).round(2).to_string())
    if failed:
        print('\nFailed:', failed)
    return flat


# =============================================================================
# Batch: every combination of RUN_TARGETS x INPUT_SETS x SCALES
# =============================================================================
def run_folder(target, inputs, scale, suffix):
    scale_tag = '' if scale == 'local' else f'_{scale}'
    return os.path.join(OUTPUT_DIR, 'outputs_forward', f"{target}_{inputs.replace('+', '')}{scale_tag}_forward{suffix}")


def collect(suffix):
    """One long table: one row per county and run, for every finished run with this suffix (not only the
    runs of the current batch), from each run's overall_summary.csv and run_metadata.json."""
    base = os.path.join(OUTPUT_DIR, 'outputs_forward')
    key_of = {o['target']: k for k, o in RUN_OPTIONS.items()}
    frames = []
    for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        folder = os.path.join(base, name)
        meta_path, summ_path = os.path.join(folder, 'run_metadata.json'), os.path.join(folder, 'overall_summary.csv')
        if not (name.endswith(f'_forward{suffix}') and os.path.exists(meta_path) and os.path.exists(summ_path)):
            continue
        with open(meta_path) as fh:
            meta = json.load(fh)
        d = pd.read_csv(summ_path).drop(columns=['scale', 'model_group'], errors='ignore')
        if d.empty:
            continue
        run = pd.DataFrame({'target': key_of.get(meta['target'], meta['target']), 'inputs': meta['input_set'],
                            'scale': meta.get('scale', 'local')}, index=d.index)
        frames.append(pd.concat([run, d], axis=1))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_batch(targets=None, input_sets=None, scales=None, suffix=None):
    targets = RUN_TARGETS if targets is None else targets
    input_sets = INPUT_SETS if input_sets is None else input_sets
    scales = SCALES if scales is None else scales
    suffix = effective_suffix(RUN_SUFFIX if suffix is None else suffix)
    for t in targets:
        if t not in RUN_OPTIONS:
            raise ValueError(f"unknown target {t!r}; use {list(RUN_OPTIONS)}")
    for sc in scales:
        if sc not in VALID_SCALES:
            raise ValueError(f"unknown scale {sc!r}; use {VALID_SCALES}")
    values = {'target': targets, 'inputs': input_sets, 'scale': scales}
    combos = []
    for c in itertools.product(*(values[k] for k in LOOP_ORDER)):
        d = dict(zip(LOOP_ORDER, c))
        combo = (d['target'], d['inputs'], d['scale'])
        if combo not in SKIP:
            combos.append(combo)

    print(f"{len(combos)} run(s), suffix {suffix!r}:")
    for c in combos:
        print('   ', c)
    log, t_batch = [], time.time()
    for n, (target, inputs, scale) in enumerate(combos, 1):
        print(f"\n{'=' * 100}\nRun {n}/{len(combos)}: target {target} | inputs {inputs} | scale {scale}"
              f" | {(time.time() - t_batch) / 3600:.1f} h so far\n{'=' * 100}", flush=True)
        t0 = time.time()
        try:
            flat = main(target, inputs, suffix, scale)
            status = 'ok' if len(flat) else 'no results'
        except Exception as e:
            status = f'FAILED: {e}'
            traceback.print_exc()
            if not CONTINUE_ON_ERROR:
                raise
        log.append({'target': target, 'inputs': inputs, 'scale': scale, 'status': status,
                    'minutes': round((time.time() - t0) / 60, 1)})

    print(f"\n{'=' * 100}\nBatch finished in {(time.time() - t_batch) / 3600:.1f} h")
    print(pd.DataFrame(log).to_string(index=False))
    allres = collect(suffix)
    if len(allres):
        out = os.path.join(OUTPUT_DIR, 'outputs_forward', f'all_runs_summary{suffix}.csv')
        allres.to_csv(out, index=False)
        print(f"\nAll results ({len(allres)} county x run rows) written to {out}")
        for col, label in [('ensemble_holdout_ss_clim', 'Ensemble holdout skill vs climatology'),
                           ('ensemble_holdout_ss_pers7', 'Ensemble holdout skill vs persistence (lag 7)'),
                           ('ensemble_holdout_r2', 'Ensemble holdout R2')]:
            if col in allres:
                table = allres.pivot_table(index=['target', 'scale'], columns='inputs', values=col, aggfunc='median')
                order = [c for c in input_sets if c in table.columns]
                table = table[order + [c for c in table.columns if c not in order]]
                print(f"\n{label}, median across counties:")
                print(table.round(3).to_string())
    return allres


if __name__ == '__main__' and RUN_WHEN_EXECUTED:
    parser = argparse.ArgumentParser()
    parser.add_argument('--targets', default=None, help='comma-separated, e.g. raw,residual')
    parser.add_argument('--inputs', default=None, help='comma-separated, e.g. H,H+M,H+L+M')
    parser.add_argument('--scales', default=None, help='comma-separated, e.g. local,regional')
    parser.add_argument('--suffix', default=None)
    args, _ = parser.parse_known_args()        # ignores Jupyter's own arguments
    split = lambda v: None if v is None else [x.strip() for x in v.split(',') if x.strip()]
    all_results = run_batch(split(args.targets), split(args.inputs), split(args.scales), args.suffix)
