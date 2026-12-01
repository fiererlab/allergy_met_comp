"""
run_ceiling.py -- the "ceiling": peak/trough timing of the Twitter proxy against California ICD-coded ED visits.

Run from the outputs/ folder of the repo:    python ../scripts/04_results/run_ceiling.py
    python ../scripts/04_results/run_ceiling.py --wlen 31     prominence judged only against valleys within about +-15 days (lowers the
                                        prominence of broad peaks, e.g. the main seasonal peak)
                                        (writes to ./ceiling_results_wlen31/ instead, for side-by-side comparison)
Uses peak_trough.py from this folder. Writes ./ceiling_results/:
  per_county_ceiling.csv, summary_ceiling.csv, offsets_ceiling.csv, confusion_3class_ceiling.csv,
  tolerance_curve_ceiling.png/.svg, tolerance_choice.txt (the headline tolerance by the proposed rule, plus the grid)
  grid_summary.csv (each prominence x separation setting: its best tolerance and timing skill) and
  sensitivity_rules.png/.svg (timing skill, event count and best tolerance against prominence, per separation).

Input: data/California_counties.csv (HCAI emergency department data; NOT included in the repository) with Date, county_name, tweet_count_7dra (proxy), v_allergy_cols_7dra (ED visits).
Only the 16 counties with populations of at least 500,000 are used (COUNTIES).
Both series are already 7-day centred means, so no further smoothing is applied. Centring shifts both series the
same way, so it does not bias the timing of one against the other.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import peak_trough as P                                    # noqa: E402

INPUT = '../data/California_counties.csv'
OUT_DIR = './ceiling_results'
COLUMNS = {'Date': 'datetime', 'county_name': 'county', 'v_allergy_cols_7dra': 'icd', 'tweet_count_7dra': 'proxy'}
NULL_FOR_RULE = 'circular'          # the null used to choose the tolerance
# Only counties with populations of at least 500,000 (the same threshold as the study counties)
COUNTIES = ['Alameda', 'Contra Costa', 'Fresno', 'Kern', 'Los Angeles', 'Orange', 'Riverside', 'Sacramento',
            'San Bernardino', 'San Diego', 'San Francisco', 'San Joaquin', 'San Mateo', 'Santa Clara', 'Stanislaus',
            'Ventura']

def sensitivity_figure(summ, col, tol):
    """Sensitivity to prominence and separation: timing skill and false alarm ratio at the chosen tolerance, number
    of events, and the best tolerance, each against prominence, one line per minimum separation; the headline setting is circled."""
    import matplotlib.pyplot as plt
    g = summ[(summ['event'] == 'both')]
    seps = sorted(g['min_separation'].unique())
    colors = dict(zip(seps, ['#0072B2', '#D55E00', '#009E73', '#CC79A7']))
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.5))
    for sep in seps:
        x = g[g['min_separation'] == sep]
        at = x[x['tolerance'] == tol].sort_values('prominence_sd')
        best = x.loc[x.groupby('prominence_sd')[col].idxmax()].sort_values('prominence_sd')
        kw = {'color': colors[sep], 'marker': 'o', 'ms': 3.5, 'lw': 1.6, 'label': f'separation {sep} d'}
        axes[0].plot(at['prominence_sd'], at[col], **kw)
        axes[1].plot(at['prominence_sd'], at['far_median'], **kw)
        axes[2].plot(at['prominence_sd'], at['events_obs_median'], **kw)
        axes[3].plot(best['prominence_sd'], best['tolerance'], **kw)
    hp, hs = P.HEADLINE['prominence_sd'], P.HEADLINE['min_separation']
    hx = g[(g['prominence_sd'] == hp) & (g['min_separation'] == hs)]
    ha = hx[hx['tolerance'] == tol]
    hb = hx.loc[hx[col].idxmax()]
    for ax, y in [(axes[0], ha[col].iloc[0]), (axes[1], ha['far_median'].iloc[0]),
                  (axes[2], ha['events_obs_median'].iloc[0]), (axes[3], hb['tolerance'])]:
        ax.plot(hp, y, 'o', ms=11, mfc='none', mec='#222222', mew=1.4, label='headline setting')
    axes[0].set_ylabel(f'Timing skill at \u00b1{tol} days\n(median over counties)')
    axes[1].set_ylabel(f'False alarm ratio at \u00b1{tol} days\n(median over counties)')
    axes[1].set_ylim(0, 1)
    axes[2].set_ylabel('Peaks + troughs per county\n(median)')
    axes[3].set_ylabel('Tolerance with the highest\ntiming skill (days)')
    for ax in axes:
        ax.set_xlabel('Prominence (x anomaly SD)')
        ax.yaxis.grid(True, color='#d9d9d9', lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
    axes[3].set_ylim(0, max(P.TOLERANCES) + 0.5)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f'Sensitivity to the counting rules: proxy vs ICD-coded ED visits ({NULL_FOR_RULE} null; '
                 f'prominence window {str(P.PROMINENCE_WLEN) + " days" if P.PROMINENCE_WLEN else "none"})',
                 fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    for fmt in ('png', 'svg', 'pdf'):
        fig.savefig(os.path.join(OUT_DIR, f'sensitivity_rules.{fmt}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  saved sensitivity_rules')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--wlen', type=int, default=None, help='prominence window in days (default: none)')
    args, _ = ap.parse_known_args()
    P.PROMINENCE_WLEN = args.wlen
    if args.wlen:
        OUT_DIR = f'{OUT_DIR}_wlen{args.wlen}'
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'prominence window: {args.wlen or "none"} -> {OUT_DIR}')
    d = pd.read_csv(INPUT)
    missing = [c for c in COLUMNS if c not in d.columns]
    if missing:
        sys.exit(f'{INPUT}: columns {missing} not found; it has {list(d.columns)}')
    d = d.rename(columns=COLUMNS)[list(COLUMNS.values())]
    d['datetime'] = pd.to_datetime(d['datetime'])
    d['county'] = d['county'].astype(str).str.strip()
    absent = sorted(set(COUNTIES) - set(d['county']))
    if absent:
        sys.exit(f'counties not found in {INPUT}: {absent}; names there look like {sorted(d["county"].unique())[:5]}')
    d = d[d['county'].isin(COUNTIES)]
    staged = os.path.join(OUT_DIR, 'ceiling_input.csv')
    d.to_csv(staged, index=False)
    print(f'{d["county"].nunique()} counties, {d["datetime"].min():%Y-%m-%d} to {d["datetime"].max():%Y-%m-%d}')

    P.MODE, P.OUT_DIR = 'ceiling', OUT_DIR
    P.CEILING_FILE, P.CEILING_ID = staged, 'county'
    P.CEILING_OBSERVED, P.CEILING_FORECAST = 'icd', 'proxy'
    P.CEILING_SMOOTH_DAYS = 1                              # already 7-day means

    series, labels = P.ceiling_series()
    per, offs, conf = P.run(series, labels)
    per.to_csv(os.path.join(OUT_DIR, 'per_county_ceiling.csv'), index=False)
    offs.to_csv(os.path.join(OUT_DIR, 'offsets_ceiling.csv'), index=False)
    conf.to_csv(os.path.join(OUT_DIR, 'confusion_3class_ceiling.csv'), index=False)
    summ = P.summarise(per)
    summ.to_csv(os.path.join(OUT_DIR, 'summary_ceiling.csv'), index=False)
    P.tolerance_figure(per, 'tolerance_curve_ceiling',
                       f'Proxy vs ICD-coded ED visits, California: prominence {P.HEADLINE["prominence_sd"]} SD, '
                       f'separation {P.HEADLINE["min_separation"]} days, prominence window '
                       f'{str(P.PROMINENCE_WLEN) + " days" if P.PROMINENCE_WLEN else "none"}')

    # Proposed rule: headline tolerance = the one with the highest median timing skill (circular null), at the
    # headline counting rules; ties go to the smaller tolerance.
    h = summ[summ['headline_rules'] & (summ['event'] == 'both')].sort_values('tolerance')
    col = f'timing_skill_{NULL_FOR_RULE}_median'
    best = h.loc[h[col].idxmax()]
    lines = [f'Prominence window: {str(P.PROMINENCE_WLEN) + " days" if P.PROMINENCE_WLEN else "none"}',
             f'Counties: {int(best["counties"])}; events per county (median): {best["events_obs_median"]:.0f}',
             '',
             h[['tolerance', 'hit_rate_median', f'null_{NULL_FOR_RULE}_hit_rate_median', 'far_median',
                f'null_{NULL_FOR_RULE}_far_median', col, f'counties_sig_{NULL_FOR_RULE}_BH']]
             .rename(columns={'far_median': 'false_alarm_ratio_median',
                              f'null_{NULL_FOR_RULE}_far_median': f'null_{NULL_FOR_RULE}_far_median'})
             .round(3).to_string(index=False),
             '(false alarm ratio = share of proxy peaks/troughs with no ICD peak/trough within the tolerance; '
             'lower is better; the null column is the same ratio after a random shift)',
             '',
             f'Proposed headline tolerance (highest median timing skill, {NULL_FOR_RULE} null): '
             f'+-{int(best["tolerance"])} days (timing skill {best[col]:.3f})']
    if len(offs):
        a = offs['offset'].abs()
        lines.append(f'Matched proxy-ICD offsets within +-{max(P.TOLERANCES)} days: median |offset| {a.median():.1f} '
                     f'days; 80% within +-{a.quantile(0.8):.0f}; 90% within +-{a.quantile(0.9):.0f}; '
                     f'median signed offset {offs["offset"].median():+.0f} (positive = proxy later)')
    # The whole grid: for each prominence x separation, the tolerance with the highest median timing skill
    g = summ[summ['event'] == 'both']
    rows = []
    for (prom, sep), x in g.groupby(['prominence_sd', 'min_separation']):
        b = x.loc[x[col].idxmax()]
        at7 = x[x['tolerance'] == 7].iloc[0] if (x['tolerance'] == 7).any() else None
        rows.append({'prominence_sd': prom, 'min_separation': sep, 'events_per_county': b['events_obs_median'],
                     'best_tolerance': int(b['tolerance']), 'timing_skill_at_best': b[col],
                     'counties_sig_at_best': int(b[f'counties_sig_{NULL_FOR_RULE}_BH']),
                     'far_at_best': b['far_median'], 'null_far_at_best': b[f'null_{NULL_FOR_RULE}_far_median'],
                     'timing_skill_at_7': at7[col] if at7 is not None else np.nan,
                     'far_at_7': at7['far_median'] if at7 is not None else np.nan,
                     'headline': bool(x['headline_rules'].iloc[0])})
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(OUT_DIR, 'grid_summary.csv'), index=False)
    lines += ['', 'Grid (peaks and troughs together; timing skill = median over counties, ' + NULL_FOR_RULE + ' null):',
              grid.round(3).to_string(index=False)]
    sensitivity_figure(summ, col, int(best['tolerance']))
    text = '\n'.join(lines)
    print('\n' + text)
    with open(os.path.join(OUT_DIR, 'tolerance_choice.txt'), 'w') as fh:
        fh.write(text + '\n')
    print(f'\nwritten to {OUT_DIR}')