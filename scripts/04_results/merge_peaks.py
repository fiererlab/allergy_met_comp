"""
merge_peaks.py -- put the combined H+M+X timing results (run separately with --recombined-hmx-only) together with the
main timing run, as if they had been one run.

Run from the outputs/ folder of the repo, once per year:
    python ../scripts/04_results/merge_peaks.py --year 2022
    python ../scripts/04_results/merge_peaks.py --year 2021
Reads ./figures_stl_<year>/peaks/ and ./figures_stl_<year>/peaks_recombined_HMX/, writes ./figures_stl_<year>/peaks_all/:
per_county, offsets, confusion_3class and summary CSVs plus the tolerance curve, with every forecast.
Merging is exact: chance comparisons, p-values and the Benjamini-Hochberg correction are all computed within each
forecast, so no number changes by being in the same table.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import peak_trough as P                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--year', choices=['2021', '2022'], default='2022')
year = ap.parse_args().year
tag = 'models_' + {'2021': 'test', '2022': 'holdout'}[year]
base = f'./figures_stl_{year}'
parts = [os.path.join(base, 'peaks'), os.path.join(base, 'peaks_recombined_HMX')]
out = os.path.join(base, 'peaks_all')
os.makedirs(out, exist_ok=True)

tables = {}
for kind in ('per_county', 'offsets', 'confusion_3class'):
    frames = []
    for d in parts:
        f = os.path.join(d, f'{kind}_{tag}.csv')
        if os.path.exists(f):
            frames.append(pd.read_csv(f))
        else:
            print(f'  missing: {f}')
    keep = [frames[0]]                                     # a forecast in both folders: the main run's copy is kept
    for fr in frames[1:]:
        seen = set().union(*(set(k['forecast']) for k in keep if 'forecast' in k))
        keep.append(fr[~fr['forecast'].isin(seen)] if 'forecast' in fr else fr)
    t = pd.concat(keep, ignore_index=True)
    t.to_csv(os.path.join(out, f'{kind}_{tag}.csv'), index=False)
    tables[kind] = t

per = tables['per_county']
for nm in P.NULLS:                                         # chance false alarm ratio, if an older run lacks it
    if f'null_{nm}_far' not in per:
        per[f'null_{nm}_far'] = 1 - per[f'null_{nm}_hit_rate'] * per['n_obs'] / per['n_fc']
summ = P.summarise(per)
summ.to_csv(os.path.join(out, f'summary_{tag}.csv'), index=False)
P.OUT_DIR, P.HEADLINE_TOLERANCE = out, 6
P.tolerance_figure(per, f'tolerance_curve_{tag}', f'Forecasts, {year}: prominence 0.5 SD, separation 7 days')
h = summ[summ['headline_rules'] & (summ['event'] == 'both') & (summ['tolerance'] == 6)]
print(h[['forecast', 'counties', 'hit_rate_median', 'null_circular_hit_rate_median', 'far_median',
         'timing_skill_circular_median', 'counties_sig_circular_BH']].round(3).to_string(index=False))
print(f'\nforecasts: {sorted(per["forecast"].unique())}\nwritten to {os.path.abspath(out)}')