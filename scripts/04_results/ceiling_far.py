"""
ceiling_far.py -- false alarm ratio for a ceiling run that has already finished (no rerun needed).

Run from the outputs/ folder of the repo:
    python ../scripts/04_results/ceiling_far.py                         (reads ./ceiling_results/)
    python ../scripts/04_results/ceiling_far.py ceiling_results_wlen31

False alarm ratio = share of proxy peaks/troughs with no ICD peak/trough within the tolerance (lower is better).
Chance false alarm ratio = the same after a random shift; it is recovered from the saved per-county table as
1 - null_hit_rate * n_obs / n_fc (the null's mean hits divided by the number of proxy events).
Writes <folder>/false_alarm.txt and prints it. Headline counting rules, peaks and troughs together.
"""
import os
import sys

import pandas as pd

folder = sys.argv[1] if len(sys.argv) > 1 else './ceiling_results'
per = pd.read_csv(os.path.join(folder, 'per_county_ceiling.csv'))
nulls = [c[len('null_'):-len('_hit_rate')] for c in per.columns if c.startswith('null_') and c.endswith('_hit_rate')]
for nm in nulls:
    if f'null_{nm}_far' not in per:
        per[f'null_{nm}_far'] = 1 - per[f'null_{nm}_hit_rate'] * per['n_obs'] / per['n_fc']

h = per[per['headline_rules'] & (per['event'] == 'both')]
rows = []
for t, g in h.groupby('tolerance'):
    r = {'tolerance': t, 'proxy_events_median': g['n_fc'].median(),
         'false_alarm_ratio_median': g['false_alarm_ratio'].median()}
    for nm in nulls:
        r[f'null_{nm}_far_median'] = g[f'null_{nm}_far'].median()
        r[f'below_{nm}_chance_counties'] = int((g['false_alarm_ratio'] < g[f'null_{nm}_far']).sum())
    r['counties'] = g['county'].nunique()
    rows.append(r)
tab = pd.DataFrame(rows)

# The same at each grid setting, at +-3, +-7 and +-14
g = per[per['event'] == 'both']
grid = (g[g['tolerance'].isin([3, 7, 14])]
        .groupby(['prominence_sd', 'min_separation', 'tolerance'])['false_alarm_ratio'].median()
        .unstack('tolerance').add_prefix('far_at_').reset_index())

text = '\n'.join([f'False alarm ratio, proxy vs ICD ({folder}); headline rules, peaks and troughs together',
                  '(median over counties; below_*_chance_counties = counties where the proxy beats its own chance)',
                  '', tab.round(3).to_string(index=False), '',
                  'False alarm ratio across the grid (median over counties):', grid.round(3).to_string(index=False)])
print(text)
with open(os.path.join(folder, 'false_alarm.txt'), 'w') as fh:
    fh.write(text + '\n')