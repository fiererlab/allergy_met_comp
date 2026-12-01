"""
table_or1_counts.py -- numbers for runbook step 12 that come from files already on disk (no retraining):

  1. Feature Selection, the two \\pending{n}: how many predictors the final seasonal, residual and raw models use per
     county (harmonics + meteorological; + interaction terms in H+M+X), from final_features_by_fips_*_RnR.csv.
  2. Table OR1 'Selected' column: which of the 26 candidate variables appear (a) in Fig. 2 (the features shown, from
     stats/fig2_importance_features.csv) and (b) among the final models' meteorological predictors, with the share
     of counties whose model uses each.

Run from the outputs/ folder of the repo:
    python ../scripts/04_results/table_or1_counts.py
Writes OUT_DIR/table_or1_counts.md (send it) and OUT_DIR/table_or1_selected.csv. Python 3.8 / pandas 1.5.
"""
import os
import re

import pandas as pd

# =============================================================================
# Settings (STL fork, run from the outputs/ folder of the repo)
# =============================================================================
RNR_DIR = './ACF_RnR'                                                       # final_features_by_fips_*_RnR.csv
FIG2_FEATURES = './figures_stl/stats/fig2_importance_features.csv'         # from make_fig2_importance.py
OUT_DIR = './figures_stl/stats'
TARGETS = ['SEASONAL', 'RESIDUAL', 'RAW']
EXCLUDE_FIPS = []                                                           # none
# The 26 candidate variables of Table OR1, in table order. Matched to feature names case-insensitively by the
# longest name the feature starts with (so 'soiltemp10_seasonal_lag' -> soiltemp10, 'temp_ewma' -> temp).
CANDIDATES = ['tempmax', 'tempmin', 'temp', 'dew', 'humidity', 'precip', 'precipcover', 'snow', 'windspeed',
              'winddir', 'pressure', 'cloudcover', 'moonphase', 'soiltemp01', 'soiltemp04', 'soiltemp10',
              'soilmoisture01', 'soilmoisture04', 'soilmoisture10', 'soilmoisturevol01', 'soilmoisturevol04',
              'soilmoisturevol10', 'evapotranspiration', 'PAR', 'shortwave_radiation', 'gdd']
# Other spellings that may occur in the data (left: as in the data, lower case; right: Table OR1 name)
ALIASES = {'sealevelpressure': 'pressure', 'solarradiation': 'shortwave_radiation', 'growing_degree_days': 'gdd',
           'et': 'evapotranspiration', 'allsky_sfc_par_tot': 'PAR'}


def base_variable(feature):
    """Table OR1 variable a feature is built from, or None. Interaction terms: the non-Intensity side."""
    f = str(feature)
    if '_x_' in f:
        parts = [p for p in f.split('_x_') if not p.startswith('Intensity')]
        if not parts:
            return None
        f = parts[0]
    low = f.lower()
    names = {c.lower(): c for c in CANDIDATES}
    names.update(ALIASES)
    best = None
    for key, var in names.items():
        if low == key or re.match(re.escape(key) + r'(_|$)', low):
            if best is None or len(key) > len(best[0]):
                best = (key, var)
    return best[1] if best else None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = ['# Table OR1 and feature counts', '']

    # ---- 1. Predictors per county -------------------------------------------------------------------------
    lines += ['## Predictors per county in the final models', '',
              '| Target | counties | meteorological: median (min-max) | H+M total: median | H+M+X total: median '
              '| counties on pooled (fallback) ranking |',
              '|---|---|---|---|---|---|']
    use_share = {}
    for t in TARGETS:
        path = os.path.join(RNR_DIR, f'final_features_by_fips_{t}_RnR.csv')
        if not os.path.exists(path):
            lines.append(f'| {t} | (missing {path}) | | | |')
            continue
        d = pd.read_csv(path)
        d = d[~d['FIPS'].isin(EXCLUDE_FIPS)]
        n_c = d['FIPS'].nunique()
        per = d.groupby(['FIPS', 'group']).size().unstack(fill_value=0)
        for g in ['H', 'M', 'X', 'L']:
            if g not in per:
                per[g] = 0
        hm = per['H'] + per['M']
        hmx = hm + per['X']
        n_fb = 0
        if 'ranking_from' in d:
            n_fb = d.loc[d['ranking_from'].astype(str).str.contains('fallback'), 'FIPS'].nunique()
        lines.append(f"| {t} | {n_c} | {per['M'].median():.0f} ({per['M'].min()}-{per['M'].max()}) | "
                     f"{hm.median():.0f} | {hmx.median():.0f} | {n_fb} |")
        m = d[d['group'] == 'M'].copy()
        m['variable'] = m['feature'].map(base_variable)
        unmatched = sorted(m.loc[m['variable'].isna(), 'feature'].unique())
        if unmatched:
            print(f'{t}: features not matched to a Table OR1 variable (add to ALIASES):', unmatched[:20])
        use_share[t] = m.dropna(subset=['variable']).groupby('variable')['FIPS'].nunique() / n_c
    lines += ['', 'H = 2 harmonics; X = interaction terms (lag-7 intensity side); intensity lags (L) are not used.', '']

    # ---- 2. Selected column -------------------------------------------------------------------------------
    sel = pd.DataFrame({'variable': CANDIDATES})
    if os.path.exists(FIG2_FEATURES):
        f2 = pd.read_csv(FIG2_FEATURES)
        f2['variable'] = f2['feature'].map(base_variable)
        for comp in ['Seasonal', 'Residual']:
            vs = set(f2.loc[f2['component'] == comp, 'variable'].dropna())
            sel[f'fig2_{comp.lower()}'] = sel['variable'].isin(vs)
        unmatched = sorted(f2.loc[f2['variable'].isna(), 'feature'].unique())
        if unmatched:
            print('Fig. 2 features not matched to a Table OR1 variable:', unmatched)
    else:
        print(f'(no {FIG2_FEATURES}; Fig. 2 columns left out)')
    for t, s in use_share.items():
        sel[f'share_{t.lower()}'] = sel['variable'].map(s).fillna(0).round(2)
    sel.to_csv(os.path.join(OUT_DIR, 'table_or1_selected.csv'), index=False)

    lines += ['## Table OR1: Selected', '',
              'fig2_*: variable appears in Fig. 2 for that component. share_*: share of counties whose final model '
              'uses the variable (any form: lag, EWMA, seasonal or residual component).', '',
              '| ' + ' | '.join(sel.columns) + ' |', '|' + '---|' * len(sel.columns)]
    for _, r in sel.iterrows():
        lines.append('| ' + ' | '.join(str(v) for v in r.values) + ' |')
    out = os.path.join(OUT_DIR, 'table_or1_counts.md')
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nWrote {out}')


if __name__ == '__main__':
    main()