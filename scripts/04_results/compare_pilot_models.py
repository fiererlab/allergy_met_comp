"""
compare_pilot_models.py -- step 4 of the runbook: full ensemble vs LightGBM (seasonal) + CatBoost (residual), on the
pilot counties in 2021, from the two make_rnr_figures output folders.

Run from the folder that holds the two output folders:
    python ../scripts/04_results/compare_pilot_models.py   (figures_stl_pilot_ensemble, figures_stl_pilot_pair,
                                                            from run_results_stl.py --pilot ensemble / pair)
    python compare_pilot_models.py --ensemble DIR_A --pair DIR_B    (any two folders)

Compares
  1. headline.csv: every target x scale x input set, side by side (pair minus ensemble). Only targets whose model set
     changed can differ (with the default pair, seasonal and residual; raw is the same in both).
  2. decomposed_vs_direct_per_county_*.csv: the recombined forecast (seasonal + residual + trend frozen at the end of
     training) from each version, paired by county (Wilcoxon signed-rank), each also against the direct raw model.
     This is the comparison that decides the model set.
  3. ensemble_vs_models_*.csv (from the ensemble folder): does the full ensemble beat its best single model?
Writes compare_pilot_models_<fork>.md (and .csv tables) next to the two folders, and prints the same.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PRACTICAL_DIFF = 0.01      # skill differences smaller than this are treated as negligible in the summary lines


def med(v):
    """'0.123 [0.100, 0.200]' -> 0.123 (numbers pass through)."""
    if isinstance(v, str):
        m = re.match(r'\s*(-?[\d.]+(?:e-?\d+)?)', v)
        return float(m.group(1)) if m else np.nan
    return v


def paired(a, b):
    """b - a over counties with both: n, median difference, share b > a, Wilcoxon p."""
    d = (b - a).dropna()
    if len(d) < 5 or np.allclose(d, 0):
        return {'n': len(d), 'median_diff': d.median() if len(d) else np.nan,
                'share_b_better': (d > 0).mean() if len(d) else np.nan, 'p': np.nan}
    return {'n': len(d), 'median_diff': d.median(), 'share_b_better': (d > 0).mean(), 'p': wilcoxon(d).pvalue}


def fmt(t):
    return t.to_string(index=False, float_format=lambda v: f'{v:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fork', default='stl')
    ap.add_argument('--ensemble')
    ap.add_argument('--pair')
    a = ap.parse_args()
    ens_dir = a.ensemble or f'./figures_{a.fork}_pilot_ensemble'
    pair_dir = a.pair or f'./figures_{a.fork}_pilot_pair'
    for d in (ens_dir, pair_dir):
        if not os.path.isdir(os.path.join(d, 'stats')):
            raise SystemExit(f'{d}/stats not found: run make_rnr_figures with that OUT_DIR first')
    se, sp = os.path.join(ens_dir, 'stats'), os.path.join(pair_dir, 'stats')
    out, lines = {}, [f'# Pilot model choice ({a.fork}): full ensemble vs pair', '',
                      f'- ensemble: `{ens_dir}`', f'- pair: `{pair_dir}`', '']

    # 1. Headline, side by side --------------------------------------------------------------------------------
    keys = ['target', 'scale', 'inputs']
    cols = {'skill_clim median [IQR]': 'skill_clim', 'skill_pers7 median [IQR]': 'skill_pers7', 'R2 mean': 'R2_mean',
            'RMSE median': 'RMSE', 'MAE median': 'MAE'}
    he, hp = (pd.read_csv(os.path.join(s, 'headline.csv')) for s in (se, sp))
    for h in (he, hp):
        for c in cols:
            if c in h:
                h[c] = h[c].map(med)
    h = he[keys + ['n'] + [c for c in cols if c in he]].rename(columns=cols).merge(
        hp[keys + [c for c in cols if c in hp]].rename(columns=cols), on=keys, suffixes=('_ens', '_pair'))
    for c in cols.values():
        if f'{c}_ens' in h:
            h[f'{c}_diff'] = h[f'{c}_pair'] - h[f'{c}_ens']
    show = keys + ['n'] + [f'{c}_{s}' for c in ('skill_clim', 'skill_pers7', 'R2_mean') for s in ('ens', 'pair', 'diff')
                           if f'{c}_{s}' in h]
    out['headline'] = h
    lines += ['## 1. Headline (medians over the pilot counties; diff = pair - ensemble)', '', '```', fmt(h[show]), '```',
              '']

    # 2. Recombined forecasts, paired by county ---------------------------------------------------------------
    pe = sorted(glob.glob(os.path.join(se, 'decomposed_vs_direct_per_county_*.csv')))
    lines += ['## 2. Recombined (seasonal + residual + frozen trend) vs direct, paired by county', '']
    rows = []
    for fe in pe:
        tag = os.path.basename(fe).replace('decomposed_vs_direct_per_county_', '').replace('.csv', '')
        fp = os.path.join(sp, os.path.basename(fe))
        if not os.path.exists(fp):
            continue
        e, p = pd.read_csv(fe, index_col='FIPS'), pd.read_csv(fp, index_col='FIPS')
        for metric in ('ss_clim', 'r2'):
            re_, rp, dr = e[f'recomb_frozen_trend_{metric}'], p[f'recomb_frozen_trend_{metric}'], e[f'direct_{metric}']
            for label, x, y in [('pair recombined - ensemble recombined', re_, rp),
                                ('ensemble recombined - direct', dr, re_),
                                ('pair recombined - direct', dr, rp)]:
                rows.append({'inputs': tag, 'metric': metric, 'comparison': label, **paired(x, y)})
            rows.append({'inputs': tag, 'metric': metric, 'comparison': 'medians: direct / ens recomb / pair recomb',
                         'n': len(e), 'median_diff': np.nan, 'share_b_better': np.nan, 'p': np.nan,
                         'medians': f'{dr.median():.3f} / {re_.median():.3f} / {rp.median():.3f}'})
    if rows:
        t = pd.DataFrame(rows)
        out['recombined'] = t
        lines += ['```', fmt(t.fillna('')), '```', '']
    else:
        lines += ['(no decomposed_vs_direct_per_county files in both folders)', '']

    # 3. Ensemble vs its best single model (ensemble folder) ---------------------------------------------------
    lines += ['## 3. Full ensemble vs single models (ensemble folder)', '']
    rows = []
    for f in sorted(glob.glob(os.path.join(se, 'ensemble_vs_models_*.csv'))):
        tag = os.path.basename(f).replace('ensemble_vs_models_', '').replace('.csv', '')
        t = pd.read_csv(f)
        t['median'] = t['skill_clim median [IQR]'].map(med)
        ens = t.loc[t['model'] == 'ensemble', 'median'].iloc[0]
        single = t[t['model'] != 'ensemble'].sort_values('median', ascending=False)
        if single.empty:
            continue
        b = single.iloc[0]
        rows.append({'run': tag, 'ensemble_median': ens, 'best_single': b['model'], 'best_single_median': b['median'],
                     'ens_minus_best (paired median)': b.get('ens - model median_diff', np.nan),
                     'share_counties_ens_better': b.get('ens - model share_positive', np.nan),
                     'p_holm': b.get('p_holm', np.nan)})
    if rows:
        t = pd.DataFrame(rows)
        out['ensemble_vs_best'] = t
        lines += ['```', fmt(t), '```', '']

    # Summary lines ----------------------------------------------------------------------------------------------
    lines += ['## Reading', '']
    if 'recombined' in out:
        r = out['recombined']
        x = r[(r['metric'] == 'ss_clim') & (r['comparison'] == 'pair recombined - ensemble recombined')]
        for _, z in x.iterrows():
            size = 'negligible' if abs(z['median_diff']) < PRACTICAL_DIFF else ('pair better' if z['median_diff'] > 0
                                                                               else 'ensemble better')
            lines.append(f"- {z['inputs']}: pair minus ensemble, recombined skill over climatology: median "
                         f"{z['median_diff']:+.3f} over {int(z['n'])} counties (pair better in "
                         f"{z['share_b_better']:.0%}; Wilcoxon p = {z['p']:.3g}) -> {size} "
                         f"(threshold {PRACTICAL_DIFF}).")
    if 'ensemble_vs_best' in out:
        for _, z in out['ensemble_vs_best'].iterrows():
            lines.append(f"- {z['run']}: ensemble median {z['ensemble_median']:.3f} vs best single model "
                         f"({z['best_single']}) {z['best_single_median']:.3f}; paired difference "
                         f"{z['ens_minus_best (paired median)']:+.3f}, Holm p = {z['p_holm']:.3g}.")
    lines += ['', 'With few pilot counties the tests have little power: read the size of the differences first.']

    text = '\n'.join(lines)
    print(text)
    stem = f'compare_pilot_models_{a.fork}'
    with open(f'{stem}.md', 'w') as fh:
        fh.write(text + '\n')
    for k, t in out.items():
        t.to_csv(f'{stem}_{k}.csv', index=False)
    print(f'\nwritten: {stem}.md and {stem}_*.csv')


if __name__ == '__main__':
    main()