"""
select_pilot_counties.py -- choose the pilot counties for the R&R model selection (agreed 18 November 2026).

The pilot counties are used to choose the model pairing on 2021. That choice is then reported on 2021 for the
other counties and on 2022 for all counties, so no data is used both to choose and to report.

Rules, per level II ecoregion (size = number of study counties in the ecoregion):
    1-2 counties  -> no pilot county
    3-5 counties  -> 1 pilot county
    6 or more     -> 2 pilot counties
  The four pollen-comparison counties are never pilots, so no part of the pollen analysis loses data:
    48029 Bexar (San Antonio), 32003 Clark (Las Vegas), 21111 Jefferson (Louisville), 48121 Denton (DFW).
  They still count towards their ecoregion's size; the pilots are drawn from the other counties.
  The draw is random with a fixed seed, so it can be repeated exactly.

Writes data/pilot_fips.csv (FIPS, ecoregion, ecoregion size; the file used for the paper is in the repository) and
prints the rule applied per ecoregion. Run from the outputs/ folder of the repo, after 02_features:
    python ../scripts/04_results/select_pilot_counties.py
"""
import os

import numpy as np
import pandas as pd

RNR_DIR = './ACF_RnR'
SOURCE = 'final_modeling_df_RAW_RnR.csv'          # any modelling file with FIPS and NA_L2CODE / NA_L2NAME
OUT = '../data/pilot_fips.csv'
EXCLUDE = {48029: 'Bexar County, TX (San Antonio)', 32003: 'Clark County, NV (Las Vegas)',
           21111: 'Jefferson County, KY (Louisville)', 48121: 'Denton County, TX (Dallas-Fort Worth)'}
SEED = 20261118                                  # fixed: the date the rule was agreed


def n_pilots(size):
    if size <= 2:
        return 0
    if size <= 5:
        return 1
    return 2


def select(eco, seed=SEED):
    """eco: one row per county with FIPS, NA_L2CODE (and optionally NA_L2NAME). Returns (pilots, per-ecoregion log)."""
    rng = np.random.default_rng(seed)
    eco = eco.drop_duplicates('FIPS').copy()
    eco['NA_L2CODE'] = eco['NA_L2CODE'].astype(str)
    if 'NA_L2NAME' not in eco:
        eco['NA_L2NAME'] = ''
    picks, log = [], []
    # Sorted ecoregions and sorted counties within each, so the draw depends only on the seed and the county list
    for code in sorted(eco['NA_L2CODE'].unique(), key=lambda c: tuple(float(x) for x in c.split('.'))):
        g = eco[eco['NA_L2CODE'] == code].sort_values('FIPS')
        size, k = len(g), n_pilots(len(g))
        eligible = g[~g['FIPS'].isin(EXCLUDE)]
        k_used = min(k, len(eligible))
        chosen = sorted(rng.choice(eligible['FIPS'].to_numpy(), size=k_used, replace=False).tolist()) if k_used else []
        picks += [{'FIPS': int(f), 'NA_L2CODE': code, 'NA_L2NAME': g['NA_L2NAME'].iloc[0], 'ecoregion_size': size}
                  for f in chosen]
        log.append({'NA_L2CODE': code, 'NA_L2NAME': g['NA_L2NAME'].iloc[0], 'counties': size,
                    'pollen_counties_here': int(g['FIPS'].isin(EXCLUDE).sum()), 'rule_pilots': k,
                    'pilots': ', '.join(map(str, chosen))})
    return pd.DataFrame(picks), pd.DataFrame(log)


if __name__ == '__main__':
    src = os.path.join(RNR_DIR, SOURCE)
    cols = [c for c in ['FIPS', 'NA_L2CODE', 'NA_L2NAME'] if c in pd.read_csv(src, nrows=0).columns]
    eco = pd.read_csv(src, usecols=cols)
    missing = [f for f in EXCLUDE if f not in set(eco['FIPS'])]
    if missing:
        print(f'NOTE: pollen counties not in {SOURCE}: {missing}')
    pilots, log = select(eco)
    pilots.to_csv(OUT, index=False)
    print(log.to_string(index=False))
    print(f'\n{len(pilots)} pilot counties from {eco["FIPS"].nunique()} (seed {SEED}); written to '
          f'{OUT}')