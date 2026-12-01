"""
run_results_stl.py -- results figures and statistics for the STL fork (runbook step 5), every setting stated here.

Run from the outputs/ folder of the repo, once per year:
    python ../scripts/04_results/run_results_stl.py --year 2022     (holdout, all 143 counties)
    python ../scripts/04_results/run_results_stl.py --year 2021     (test year, the 19 pilot counties left out -> 124)
Model choice (before the two runs above): --pilot ensemble and --pilot pair, then compare_pilot_models.py.
Output: ./figures_stl_<year>/ (figures as png, svg and pdf) and ./figures_stl_<year>/stats/stats_report.md.

It runs make_rnr_figures.py (same folder as this file) unchanged, with the settings below put in place of the
defaults in that file, so nothing depends on notebook state or on what the defaults happen to be.
"""
import argparse
import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')     # no plot windows: make_rnr_figures calls plt.show()

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument('--year', choices=['2021', '2022'])
ap.add_argument('--pilot', choices=['ensemble', 'pair'],
                help='model choice: the 19 pilot counties in 2021, full ensemble or LightGBM seasonal + CatBoost residual')
args = ap.parse_args()
if bool(args.year) == bool(args.pilot):
    ap.error('give --year or --pilot')
YEAR = args.year or '2021'

SETTINGS = {
    'RNR_DIR': './ACF_RnR',
    'RESULTS_DIR': './ACF_RnR',
    'SUFFIX': '_rnr_old_stl',
    'POLLEN_SUFFIX': '_rnr_old_stl_pollen_wk',        # pollen runs with two weekly terms (24 Nov)
    'OUT_DIR': f'./figures_stl_{YEAR}',
    'FORMATS': ('png', 'svg', 'pdf'),
    'ENSEMBLE_MODELS': {'seasonal': ['lightgbm'], 'residual': ['catboost']},   # raw: full ensemble
    'PILOT_FILE': '../data/pilot_fips.csv',
    'PILOT_COUNTIES': 'auto',                       # 2021: pilots excluded; 2022: all counties
    'EVAL_SET': {'2021': 'test', '2022': 'holdout'}[YEAR],
    'POLLEN_FIPS': [48029, 48121, 21111, 32003],     # pollen comparison: the four >90% counties of Fig. 4
    'POLLEN_FILE': '../data/pollen_daily.csv',
}
if args.pilot:                                     # runbook step 4: decides the model set, on the pilot counties only
    SETTINGS.update(OUT_DIR=f'./figures_stl_pilot_{args.pilot}', PILOT_COUNTIES='only', EVAL_SET='test',
                    ENSEMBLE_MODELS=None if args.pilot == 'ensemble'
                    else {'seasonal': ['lightgbm'], 'residual': ['catboost']})

src = open(os.path.join(HERE, 'make_rnr_figures.py')).read()
anchor = 'def violin_panel('
assert anchor in src, 'make_rnr_figures.py has changed: settings anchor not found'
overrides = '\n'.join(f'{k} = {v!r}' for k, v in SETTINGS.items()) + '\n\n'
src = src.replace(anchor, '# --- settings from run_results_stl.py ---\n' + overrides + anchor, 1)

print(f'run_results_stl: {YEAR} ({SETTINGS["EVAL_SET"]}), output {os.path.abspath(SETTINGS["OUT_DIR"])}')
sys.path.insert(0, HERE)
code = compile(src, os.path.join(HERE, 'make_rnr_figures.py'), 'exec')
glb = {'__name__': '__main__', '__file__': os.path.join(HERE, 'make_rnr_figures.py')}
exec(code, glb)