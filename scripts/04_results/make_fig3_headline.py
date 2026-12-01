"""
make_fig3_headline.py -- Fig. 3, two panels with the same forecasts, one violin per forecast across counties:
  (a) skill over climatology (magnitude)       (b) timing skill for peaks and troughs (±6 days, headline rules)
Forecasts: direct H, H+M, H+M+X (raw ensemble), combined (LightGBM seasonal + CatBoost residual + trend frozen at the
end of training, H+M), lag-7 persistence. Same style as the paper's other violin figures.

Run from the outputs/ folder of the repo, after run_results_stl.py and the peak runs (merge_peaks.py) for the year:
    python ../scripts/04_results/make_fig3_headline.py               (2022, all 143 counties)
    python ../scripts/04_results/make_fig3_headline.py --year 2021   (124 counties, pilots excluded)
Inputs (all already written by earlier steps):
  ./ACF_RnR/outputs_forward/all_runs_summary_rnr_old_stl.csv          direct models and persistence, per county
  ./figures_stl_<year>/stats/decomposed_vs_direct_per_county_HM.csv   combined forecast, per county
  ./figures_stl_<year>/peaks_all/per_county_models_<set>.csv          timing skill, per county
Output: ./figures_stl_<year>/fig3_headline.png/.svg/.pdf and fig3_headline_values.csv
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--year', choices=['2021', '2022'], default='2022')
YEAR = ap.parse_args().year
SET = {'2021': 'test', '2022': 'holdout'}[YEAR]
FIG_DIR = f'./figures_stl_{YEAR}'
SUMMARY = './ACF_RnR/outputs_forward/all_runs_summary_rnr_old_stl.csv'
DECOMP = os.path.join(FIG_DIR, 'stats', 'decomposed_vs_direct_per_county_HM.csv')
PEAKS = [os.path.join(FIG_DIR, 'peaks_all', f'per_county_models_{SET}.csv'),
         os.path.join(FIG_DIR, 'peaks', f'per_county_models_{SET}.csv')]
TOL, PROM, SEP = 6, 0.5, 7

# violin_panel and colours from make_rnr_figures (imported from a temporary folder, so its import-time folder
# creation does not litter this one)
sys.path.insert(0, HERE)
_cwd = os.getcwd()
os.chdir(tempfile.mkdtemp())
import make_rnr_figures as F  # noqa: E402
os.chdir(_cwd)

# label, colour, (summary column or source), peak-file forecast label
ITEMS = [('Direct\nH', F.INPUT_COLORS['H'], ('raw', 'H', 'ensemble'), 'H only'),
         ('Direct\nH+M', F.INPUT_COLORS['H+M'], ('raw', 'H+M', 'ensemble'), 'H+M'),
         ('Direct\nH+M+X', F.INPUT_COLORS['H+M+X'], ('raw', 'H+M+X', 'ensemble'), 'H+M+X'),
         ('Combined\nH+M', '#CC79A7', 'combined', 'Seasonal + residual, H+M'),
         ('Persistence\n(lag 7)', F.REFERENCE_COLOR, ('raw', 'H+M', 'persistence_lag7'), 'Persistence (lag 7)')]

dec = pd.read_csv(DECOMP).set_index('FIPS')
counties = dec.index                                   # already follows the pilot rule for this year
summ = pd.read_csv(SUMMARY)
summ = summ[(summ['scale'] == 'local') & summ['FIPS'].isin(counties)]
peaks = next((pd.read_csv(p) for p in PEAKS if os.path.exists(p)), None)
if peaks is None:
    sys.exit(f'no per_county_models_{SET}.csv in {PEAKS}')
peaks = peaks[peaks['headline_rules'] & (peaks['event'] == 'both') & (peaks['tolerance'] == TOL)
              & (peaks['prominence_sd'] == PROM) & (peaks['min_separation'] == SEP)]

mag, tim = {}, {}
for lab, _, src, plab in ITEMS:
    if src == 'combined':
        mag[lab] = dec['recomb_frozen_trend_ss_clim']
    else:
        t, inp, col = src
        g = summ[(summ['target'] == t) & (summ['inputs'] == inp)].set_index('FIPS')
        mag[lab] = g[f'{col}_{SET}_ss_clim']
    tim[lab] = peaks[peaks['forecast'] == plab].set_index('county')['timing_skill_circular'].reindex(counties)

labels = [x[0] for x in ITEMS]
colors = [x[1] for x in ITEMS]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.9))
F.violin_panel(ax1, [mag[l] for l in labels], labels, colors, f'Skill over climatology ({YEAR})', 'Forecast',
               floor=-1.0)
F.violin_panel(ax2, [tim[l] for l in labels], labels, colors, f'Timing skill, peaks and troughs ({YEAR})',
               'Forecast', floor=-1.0)
ax1.set_title('a   Magnitude', loc='left', fontsize=11, fontweight='bold')
ax2.set_title(f'b   Timing (±{TOL} days)', loc='left', fontsize=11, fontweight='bold')
fig.tight_layout()
for fmt in ('png', 'svg', 'pdf'):
    fig.savefig(os.path.join(FIG_DIR, f'fig3_headline.{fmt}'), dpi=300, bbox_inches='tight')
vals = pd.concat({**{f'magnitude: {l}': mag[l] for l in labels}, **{f'timing: {l}': tim[l] for l in labels}}, axis=1)
vals.to_csv(os.path.join(FIG_DIR, 'fig3_headline_values.csv'))
print(vals.median().round(3).to_string())
print(f'n = {len(counties)} counties; saved {os.path.abspath(FIG_DIR)}/fig3_headline.(png, svg, pdf)')