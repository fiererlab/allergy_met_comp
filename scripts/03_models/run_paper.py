"""
run_paper.py -- reruns every model batch behind the paper's results, with the settings recorded in each run's
run_metadata.json (suffix '_rnr_old_stl').

Run from scripts/03_models/ after 02_features/ (needs outputs/ACF_RnR/final_modeling_df_*_RnR.csv and
final_features_by_fips_*_RnR.csv):
    python run_paper.py                  # every batch, in order
    python run_paper.py local regional   # only the named batches

Batches (all 143 counties unless stated):
    local      raw, residual, seasonal x H, H+M, H+M+X                  (main results, Fig. 3, Online Resources 2-6)
    regional   raw, residual, seasonal x H+M, one model per level II ecoregion   (Online Resource 8)
    national   raw, residual, seasonal x H+M, one model for all counties          (Online Resource 8)
    trend      trend x H+M: the modelled-trend check (Reviewer 1, Major 2)
    pollen     raw, residual, seasonal x H, H+P, H+M, H+M+P on the four counties with >90% daily pollen coverage
               (Fig. 4, Online Resource 10). Needs data/pollen_daily.csv, built from NAB counts, which are not
               included in this repository (see README).

Settings shared by every batch: LightGBM, CatBoost and Elastic Net; LightGBM and CatBoost as quantile models
(0.1, 0.5, 0.9; the median is the point forecast); 10 Optuna trials x 10 expanding-window folds; 7 seeded copies
of each tree model; seed 42; train 2017-2020, test 2021, holdout 2022; each county's own feature list.
Which model each component uses in the paper (LightGBM seasonal, CatBoost residual, the full ensemble for raw
intensity) is chosen afterwards from the stored predictions (04_figures), so every run fits all three models.

Each batch writes to ../../outputs/ACF_RnR/outputs_forward/<target>_<inputs>[_<scale>]_forward_rnr_old_stl[_pollen_wk]/
and skips counties that are already finished, so an interrupted batch can be restarted.

The original local runs were started on 7 counties and then resumed on all 143; each county's models are seeded
and fitted independently, so this gives the same result as one run over all counties.
"""
import sys

import multi_loop_forward as mlf

COMMON = dict(
    RUN_SUFFIX='_rnr_old_stl',
    MODELS_TO_USE=['lightgbm', 'catboost', 'elastic_net'],
    MODELS_BY_TARGET=None,
    QUANTILES=[0.1, 0.5, 0.9],
    QUANTILE_MODELS=['lightgbm', 'catboost'],
    QUANTILE_POINT='median',
    LGBM_OBJECTIVE='regression',
    TARGET_TRANSFORM=None,
    SAMPLE_WEIGHTS=None,
    N_TRIALS=10,
    CV_SPLITS=10,
    ENSEMBLE_COPIES=7,
    RANDOM_STATE=42,
    TRAIN_START='2017-01-01',
    TRAIN_END='2020-12-31',
    TEST_END='2021-12-31',
    PER_COUNTY_FEATURES=True,
    CLIM_SMOOTH_DAYS=31,
    REGION_COLUMN='NA_L2CODE',
    POLLEN_MODE=False,
    PILOT_FIPS=None,
)

TARGETS = ['raw', 'residual', 'seasonal']
BATCHES = {
    'local':    dict(targets=TARGETS, inputs=['H', 'H+M', 'H+M+X'], scales=['local'], settings={}),
    'regional': dict(targets=TARGETS, inputs=['H+M'], scales=['regional'], settings={}),
    'national': dict(targets=TARGETS, inputs=['H+M'], scales=['national'], settings={}),
    'trend':    dict(targets=['trend'], inputs=['H+M'], scales=['local'], settings={}),
    'pollen':   dict(targets=TARGETS, inputs=['H', 'H+P', 'H+M', 'H+M+P'], scales=['local'],
                     settings=dict(POLLEN_MODE=True,                  # adds '_pollen_wk' to the folder names
                                   POLLEN_FEATURES='weekly',
                                   POLLEN_MAX_GAP=3,
                                   POLLEN_MIN_COVERAGE=0.57,
                                   PILOT_FIPS=[48029, 48121, 21111, 32003])),   # Bexar, Denton, Jefferson, Clark
}


def run(name):
    b = BATCHES[name]
    for k, v in {**COMMON, **b['settings']}.items():
        setattr(mlf, k, v)
    print(f"\n######## batch {name} ########")
    return mlf.run_batch(b['targets'], b['inputs'], b['scales'])


if __name__ == '__main__':
    names = sys.argv[1:] or list(BATCHES)
    unknown = [n for n in names if n not in BATCHES]
    if unknown:
        sys.exit(f"unknown batch(es) {unknown}; choose from {list(BATCHES)}")
    for n in names:
        run(n)
