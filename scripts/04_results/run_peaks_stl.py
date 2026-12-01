"""
run_peaks_stl.py -- peak/trough timing of the STL-fork forecasts (runbook step 7), with every setting stated here.

Run from the outputs/ folder of the repo, once per year:
    python ../scripts/04_results/run_peaks_stl.py --year 2022     (holdout, all counties)
    python ../scripts/04_results/run_peaks_stl.py --year 2021     (test year, pilot counties left out)
    add --recombined-hmx-only to score only the combined H+M+X forecast, into ./figures_stl_<year>/peaks_recombined_HMX/
    (for adding it to runs already finished without redoing them)
It sets make_rnr_figures (which peak_trough uses to read the runs) and peak_trough explicitly, then runs it, so
nothing depends on the defaults in either file. Output: ./figures_stl_<year>/peaks/ (summary_models_<set>.csv,
per_county_models_<set>.csv, confusion_3class_models_<set>.csv, offsets_models_<set>.csv, tolerance curves), where
<set> is holdout (2022) or test (2021).
Takes roughly 20-40 minutes (the full prominence x separation grid with chance shifts, every county and forecast).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_rnr_figures as F                       # noqa: E402

# ---- which runs, which models ---------------------------------------------------------------------------------
F.RNR_DIR = F.RESULTS_DIR = './ACF_RnR'
F.SUFFIX = '_rnr_old_stl'
F.ENSEMBLE_MODELS = {'seasonal': ['lightgbm'], 'residual': ['catboost']}   # raw: every model (full ensemble)
F.PILOT_FILE = '../data/pilot_fips.csv'
F.PILOT = F.pilot_set()

import peak_trough as P                            # noqa: E402

# ---- timing settings (fixed from the ceiling run, 23 Nov) ----------------------------------------------------
P.MODE = 'models'
_ap = argparse.ArgumentParser()
_ap.add_argument('--year', choices=['2021', '2022'], default='2022')
_ap.add_argument('--recombined-hmx-only', action='store_true')
_ARGS = _ap.parse_known_args()[0]
_YEAR = _ARGS.year
P.EVAL_SET = {'2021': 'test', '2022': 'holdout'}[_YEAR]
P.COUNTIES = 'auto'                                # 2021: pilot counties left out; 2022: every county
P.HEADLINE = {'prominence_sd': 0.5, 'min_separation': 7}
P.HEADLINE_TOLERANCE = 6
P.PROMINENCE_WLEN = None
P.OUT_DIR = f'./figures_stl_{_YEAR}/peaks'
P.RECOMBINED = [('Seasonal + residual, H+M', 'H+M'), ('Seasonal + residual, H+M+X', 'H+M+X')]
if _ARGS.recombined_hmx_only:
    P.FORECASTS = []
    P.RECOMBINED = [('Seasonal + residual, H+M+X', 'H+M+X')]
    P.OUT_DIR = f'./figures_stl_{_YEAR}/peaks_recombined_HMX'

if __name__ == '__main__':
    print(f'runs: {F.RESULTS_DIR} {F.SUFFIX}; ensemble {F.ENSEMBLE_MODELS}; {len(F.PILOT)} pilots; '
          f'{P.EVAL_SET}; tolerance +-{P.HEADLINE_TOLERANCE}; output {os.path.abspath(P.OUT_DIR)}')
    P.main()