"""
ceiling_summary.py -- one summary of every ceiling run (proxy vs ICD-coded ED visits), side by side.

Run from the outputs/ folder of the repo (after run_ceiling.py and ceiling_far.py):
    python ../scripts/04_results/ceiling_summary.py
Finds every ./ceiling_results* folder (no window, wlen31, wlen61, ...) and writes ./ceiling_summary/:
  ceiling_summary.md           the tables below, ready to read
  by_window.csv                per prominence window, at the headline counting rules (peaks and troughs together):
                               the tolerance with the highest median timing skill (circular null), and at that
                               tolerance and at +-3/7/14: hit rate, chance hit rate, false alarm ratio, chance false
                               alarm ratio, timing skill, counties better than chance (BH); events per county;
                               matched offsets (median |offset|, 80% and 90% within)
  by_window_tolerance.csv      the same measures at every tolerance 0-14, every window
  grid_agreement.csv           per window: across the prominence x separation grid, how often each tolerance is
                               the best one (a check that the choice does not hinge on the counting rules)
  ceiling_by_window.png/.pdf   timing skill, hit rate and false alarm ratio vs tolerance, one line per window
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

NULL = 'circular'
OUT = './ceiling_summary'
SHOW_TOL = [3, 7, 14]


def window_of(folder):
    m = re.search(r'wlen(\d+)', folder)
    return f'{m.group(1)} days' if m else 'none'


def load(folder):
    per = pd.read_csv(os.path.join(folder, 'per_county_ceiling.csv'))
    if f'null_{NULL}_far' not in per:
        per[f'null_{NULL}_far'] = 1 - per[f'null_{NULL}_hit_rate'] * per['n_obs'] / per['n_fc']
    offs_path = os.path.join(folder, 'offsets_ceiling.csv')
    offs = pd.read_csv(offs_path) if os.path.exists(offs_path) else pd.DataFrame(columns=['offset'])
    return per, offs


def by_tolerance(per):
    h = per[per['headline_rules'] & (per['event'] == 'both')]
    rows = []
    for t, g in h.groupby('tolerance'):
        rows.append({'tolerance': t, 'counties': g['county'].nunique(),
                     'events_per_county': g['n_obs'].median(),
                     'timing_skill': g[f'timing_skill_{NULL}'].median(),
                     'hit_rate': g['hit_rate'].median(), 'chance_hit_rate': g[f'null_{NULL}_hit_rate'].median(),
                     'false_alarm_ratio': g['false_alarm_ratio'].median(),
                     'chance_false_alarm_ratio': g[f'null_{NULL}_far'].median(),
                     'csi': g['csi'].median(),
                     'counties_better_than_chance_BH': int((g[f'q_{NULL}'] < 0.05).sum())})
    return pd.DataFrame(rows)


def grid_agreement(per):
    g = per[per['event'] == 'both']
    best = []
    for (p, s), x in g.groupby(['prominence_sd', 'min_separation']):
        m = x.groupby('tolerance')[f'timing_skill_{NULL}'].median()
        best.append(int(m.idxmax()))
    return pd.Series(best).value_counts().sort_index()


def main():
    folders = sorted(f for f in glob.glob('./ceiling_results*') if os.path.isdir(f)
                     and os.path.exists(os.path.join(f, 'per_county_ceiling.csv')))
    if not folders:
        raise SystemExit('no ./ceiling_results*/per_county_ceiling.csv found: run from the outputs/ folder of the repo')
    folders.sort(key=lambda f: (window_of(f) != 'none', int(re.sub(r'\D', '', window_of(f)) or 0)))
    os.makedirs(OUT, exist_ok=True)

    summary, curves, agree = [], [], []
    for f in folders:
        w = window_of(f)
        per, offs = load(f)
        t = by_tolerance(per)
        t.insert(0, 'window', w)
        curves.append(t)
        b = t.loc[t['timing_skill'].idxmax()]
        a = offs['offset'].abs() if len(offs) else pd.Series(dtype=float)
        row = {'window': w, 'counties': int(b['counties']), 'events_per_county': b['events_per_county'],
               'best_tolerance': int(b['tolerance']), 'timing_skill_at_best': b['timing_skill'],
               'hit_rate_at_best': b['hit_rate'], 'chance_hit_rate_at_best': b['chance_hit_rate'],
               'FAR_at_best': b['false_alarm_ratio'], 'chance_FAR_at_best': b['chance_false_alarm_ratio'],
               'counties_sig_at_best': int(b['counties_better_than_chance_BH'])}
        for tol in SHOW_TOL:
            x = t[t['tolerance'] == tol]
            if len(x):
                row[f'timing_skill_at_{tol}'] = x['timing_skill'].iloc[0]
        row.update({'offset_median_abs': a.median() if len(a) else np.nan,
                    'offset_80pct_within': a.quantile(0.8) if len(a) else np.nan,
                    'offset_90pct_within': a.quantile(0.9) if len(a) else np.nan,
                    'offset_median_signed': offs['offset'].median() if len(offs) else np.nan})
        summary.append(row)
        ga = grid_agreement(per)
        agree.append({'window': w, 'grid_settings': int(ga.sum()),
                      **{f'best_at_{int(k)}': int(v) for k, v in ga.items()},
                      'share_best_equal_headline': ga.get(int(b['tolerance']), 0) / ga.sum()})

    S, C = pd.DataFrame(summary), pd.concat(curves, ignore_index=True)
    A = pd.DataFrame(agree).fillna(0)
    S.to_csv(os.path.join(OUT, 'by_window.csv'), index=False)
    C.to_csv(os.path.join(OUT, 'by_window_tolerance.csv'), index=False)
    A.to_csv(os.path.join(OUT, 'grid_agreement.csv'), index=False)

    # Figure: timing skill, hit rate (with chance) and false alarm ratio (with chance) vs tolerance, per window
    colors = ['#222222', '#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    for i, (w, g) in enumerate(C.groupby('window', sort=False)):
        c = colors[i % len(colors)]
        ax[0].plot(g['tolerance'], g['timing_skill'], color=c, lw=1.8, label=f'window {w}')
        ax[1].plot(g['tolerance'], g['hit_rate'], color=c, lw=1.8)
        ax[1].plot(g['tolerance'], g['chance_hit_rate'], color=c, lw=1, ls=(0, (3, 2)))
        ax[2].plot(g['tolerance'], g['false_alarm_ratio'], color=c, lw=1.8)
        ax[2].plot(g['tolerance'], g['chance_false_alarm_ratio'], color=c, lw=1, ls=(0, (3, 2)))
    ax[0].axhline(0, color='#9a9a9a', lw=0.8)
    ax[0].set_ylabel('Timing skill over chance\n(median across counties)')
    ax[1].set_ylabel('Hit rate (dashed: chance)')
    ax[2].set_ylabel('False alarm ratio (dashed: chance)')
    for a_ in ax:
        a_.set_xlabel('Tolerance (± days)')
        a_.yaxis.grid(True, color='#d9d9d9', lw=0.6)
        a_.spines[['top', 'right']].set_visible(False)
    ax[1].set_ylim(0, 1)
    ax[2].set_ylim(0, 1)
    ax[0].legend(frameon=False, fontsize=8, title='Prominence window', title_fontsize=8)
    fig.suptitle('Proxy vs ICD-coded ED visits (California): headline counting rules, peaks and troughs together',
                 fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    for fmt in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'ceiling_by_window.{fmt}'), dpi=300, bbox_inches='tight')
    plt.close(fig)

    fmt = lambda d: d.to_string(index=False, float_format=lambda v: f'{v:.3f}')
    lines = ['# Ceiling runs: proxy vs ICD-coded ED visits, by prominence window', '',
             f'Headline counting rules (prominence and separation as in peak_trough.py), peaks and troughs together; '
             f'medians across counties; chance = {NULL} null. Timing skill = (hit rate - chance)/(1 - chance).', '',
             '## Best tolerance per window', '', '```', fmt(S), '```', '',
             '## How often each tolerance is best across the prominence x separation grid', '', '```', fmt(A), '```',
             '', '## Every tolerance, every window', '', '```', fmt(C), '```', '', '## Reading', '']
    for _, r in S.iterrows():
        lines.append(f"- window {r['window']}: best ±{r['best_tolerance']} days (timing skill "
                     f"{r['timing_skill_at_best']:.3f}; hit rate {r['hit_rate_at_best']:.2f} vs chance "
                     f"{r['chance_hit_rate_at_best']:.2f}; false alarm ratio {r['FAR_at_best']:.2f} vs chance "
                     f"{r['chance_FAR_at_best']:.2f}; {r['counties_sig_at_best']} of {r['counties']} counties better "
                     f"than chance); {r['events_per_county']:.0f} events per county; 80% of matched events within "
                     f"±{r['offset_80pct_within']:.0f} days.")
    tols = S['best_tolerance'].tolist()
    lines.append('')
    lines.append(f"Best tolerance {'is the same in every window' if len(set(tols)) == 1 else 'differs between windows'}"
                 f": {', '.join(f'{w} → ±{t}' for w, t in zip(S['window'], tols))}.")
    text = '\n'.join(lines)
    with open(os.path.join(OUT, 'ceiling_summary.md'), 'w') as fh:
        fh.write(text + '\n')
    print(text)
    print(f'\nwritten to {os.path.abspath(OUT)}')


if __name__ == '__main__':
    main()