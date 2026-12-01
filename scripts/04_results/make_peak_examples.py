"""
make_peak_examples.py -- Supplement figure: observed allergy intensity and the combined forecast for a few example
counties, 2021-2022, with each observed peak and trough marked as hit or missed and each unmatched forecast event
marked as a false alarm (±6 days, prominence 0.5 SD, separation 7 days: the headline rules).

Run from the outputs/ folder of the repo, after run_peaks_stl.py (and merge_peaks.py) for both years:
    python ../scripts/04_results/make_peak_examples.py                 picks the counties automatically (below)
    python ../scripts/04_results/make_peak_examples.py --fips 6037 17031 48201 53033      your own choice

Automatic choice: counties that are better than chance after Benjamini-Hochberg correction (anywhere-in-year null)
in BOTH 2021 and 2022 for the combined forecast, ranked by mean timing skill over the two years; at most one per
level I ecoregion, so the examples are spread across the country. Pilot counties are never chosen (they have no
2021 result). The ranking is printed and saved, so you can swap a county with --fips.

Output: ./figures_stl_examples/ peak_examples.png/.svg/.pdf and example_choice.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_peaks_stl  # noqa: E402,F401  (sets the STL runs, the model pair and the headline rules)
import make_rnr_figures as F  # noqa: E402
import peak_trough as P  # noqa: E402

FORECAST = 'Seasonal + residual, H+M'      # label as in the peak outputs
INPUTS = 'H+M'
N_EXAMPLES = 4
TOL = P.HEADLINE_TOLERANCE                 # 6
PEAK_DIRS = {'2021': ['./figures_stl_2021/peaks_all', './figures_stl_2021/peaks'],
             '2022': ['./figures_stl_2022/peaks_all', './figures_stl_2022/peaks']}
OUT_DIR = './figures_stl_examples'
FORMATS = ('png', 'svg', 'pdf')

OBS_C, FC_C = '#8c8c8c', '#CC79A7'
HIT_C, MISS_C, FA_C = '#009E73', '#D55E00', '#0072B2'


def per_county(year):
    tag = 'test' if year == '2021' else 'holdout'
    for d in PEAK_DIRS[year]:
        p = os.path.join(d, f'per_county_models_{tag}.csv')
        if os.path.exists(p):
            x = pd.read_csv(p)
            if FORECAST in set(x['forecast']):
                return x
    sys.exit(f'no per_county_models_{tag}.csv with "{FORECAST}" in {PEAK_DIRS[year]}')


def choose():
    eco = F.load_ecoregions()
    rows = []
    for year in ('2021', '2022'):
        x = per_county(year)
        x = x[x['headline_rules'] & (x['event'] == 'both') & (x['tolerance'] == TOL) & (x['forecast'] == FORECAST)]
        rows.append(x.set_index('county')[['timing_skill_circular', 'q_circular', 'hit_rate']]
                    .add_suffix(f'_{year}'))
    t = rows[0].join(rows[1], how='inner')
    t['sig_both'] = (t['q_circular_2021'] < P.FDR_Q) & (t['q_circular_2022'] < P.FDR_Q)
    t['skill_mean'] = t[['timing_skill_circular_2021', 'timing_skill_circular_2022']].mean(axis=1)
    t = t.join(eco[['L1NAME', 'NA_L2NAME']]).sort_values(['sig_both', 'skill_mean'], ascending=False)
    picked, seen = [], set()
    for f, r in t[t['sig_both']].iterrows():
        if r['L1NAME'] not in seen:
            picked.append(int(f))
            seen.add(r['L1NAME'])
        if len(picked) == N_EXAMPLES:
            break
    t['picked'] = t.index.isin(picked)
    return picked, t


COUNTY_NAMES = {
    34023: 'Middlesex County, NJ', 40143: 'Tulsa County, OK', 25021: 'Norfolk County, MA', 6073: 'San Diego County, CA',
    19153: 'Polk County, IA', 10003: 'New Castle County, DE', 9001: 'Fairfield County, CT', 4019: 'Pima County, AZ',
    6111: 'Ventura County, CA', 12057: 'Hillsborough County, FL', 53011: 'Clark County, WA', 48141: 'El Paso County, TX',
    25027: 'Worcester County, MA', 36047: 'Kings County, NY', 6013: 'Contra Costa County, CA', 25009: 'Essex County, MA',
    42003: 'Allegheny County, PA', 6077: 'San Joaquin County, CA', 49049: 'Utah County, UT', 17097: 'Lake County, IL',
    8001: 'Adams County, CO', 6029: 'Kern County, CA', 37081: 'Guilford County, NC', 12095: 'Orange County, FL',
    47157: 'Shelby County, TN', 34007: 'Camden County, NJ', 31055: 'Douglas County, NE', 12086: 'Miami-Dade County, FL',
    18097: 'Marion County, IN', 48085: 'Collin County, TX', 39061: 'Hamilton County, OH', 13089: 'DeKalb County, GA',
    24033: "Prince George's County, MD", 37183: 'Wake County, NC', 8005: 'Arapahoe County, CO', 35001: 'Bernalillo County, NM',
    36059: 'Nassau County, NY', 6075: 'San Francisco County, CA', 17089: 'Kane County, IL', 6071: 'San Bernardino County, CA',
    36081: 'Queens County, NY', 48029: 'Bexar County, TX', 55025: 'Dane County, WI', 29189: 'St. Louis County, MO',
    9003: 'Hartford County, CT', 17197: 'Will County, IL', 12105: 'Polk County, FL', 48491: 'Williamson County, TX',
    34003: 'Bergen County, NJ', 25023: 'Plymouth County, MA', 27123: 'Ramsey County, MN', 34039: 'Union County, NJ',
    20091: 'Johnson County, KS', 44007: 'Providence County, RI', 36029: 'Erie County, NY', 48201: 'Harris County, TX',
    39113: 'Montgomery County, OH', 17043: 'DuPage County, IL', 26099: 'Macomb County, MI', 13135: 'Gwinnett County, GA',
    26081: 'Kent County, MI', 25017: 'Middlesex County, MA', 42045: 'Delaware County, PA', 6059: 'Orange County, CA',
    25025: 'Suffolk County, MA', 6081: 'San Mateo County, CA', 32003: 'Clark County, NV', 45045: 'Greenville County, SC',
    53053: 'Pierce County, WA', 6019: 'Fresno County, CA', 12009: 'Brevard County, FL', 9009: 'New Haven County, CT',
    12127: 'Volusia County, FL', 48157: 'Fort Bend County, TX', 16001: 'Ada County, ID', 48121: 'Denton County, TX',
    55079: 'Milwaukee County, WI', 34027: 'Morris County, NJ', 6001: 'Alameda County, CA', 34013: 'Essex County, NJ',
    36061: 'New York County, NY', 36103: 'Suffolk County, NY', 53063: 'Spokane County, WA', 12071: 'Lee County, FL',
    42017: 'Bucks County, PA', 20173: 'Sedgwick County, KS', 47037: 'Davidson County, TN', 34017: 'Hudson County, NJ',
    49035: 'Salt Lake County, UT', 8059: 'Jefferson County, CO', 12103: 'Pinellas County, FL', 24005: 'Baltimore County, MD',
    6067: 'Sacramento County, CA', 13067: 'Cobb County, GA', 8041: 'El Paso County, CO', 26125: 'Oakland County, MI',
    13121: 'Fulton County, GA', 4013: 'Maricopa County, AZ', 27053: 'Hennepin County, MN', 48453: 'Travis County, TX',
    21111: 'Jefferson County, KY', 36119: 'Westchester County, NY', 41067: 'Washington County, OR', 41051: 'Multnomah County, OR',
    6037: 'Los Angeles County, CA', 48339: 'Montgomery County, TX', 42101: 'Philadelphia County, PA', 25005: 'Bristol County, MA',
    39035: 'Cuyahoga County, OH', 42029: 'Chester County, PA', 36055: 'Monroe County, NY', 24031: 'Montgomery County, MD',
    1073: 'Jefferson County, AL', 29095: 'Jackson County, MO', 17031: 'Cook County, IL', 12101: 'Pasco County, FL',
    53061: 'Snohomish County, WA', 39153: 'Summit County, OH', 39049: 'Franklin County, OH', 42091: 'Montgomery County, PA',
    48215: 'Hidalgo County, TX', 12031: 'Duval County, FL', 6085: 'Santa Clara County, CA', 36005: 'Bronx County, NY',
    51059: 'Fairfax County, VA', 42071: 'Lancaster County, PA', 26163: 'Wayne County, MI', 53033: 'King County, WA',
    12011: 'Broward County, FL', 6065: 'Riverside County, CA', 48113: 'Dallas County, TX', 24003: 'Anne Arundel County, MD',
    6099: 'Stanislaus County, CA', 34029: 'Ocean County, NJ', 34025: 'Monmouth County, NJ', 40109: 'Oklahoma County, OK',
    37119: 'Mecklenburg County, NC', 12099: 'Palm Beach County, FL', 48439: 'Tarrant County, TX', 34031: 'Passaic County, NJ',
    8031: 'Denver County, CO',
    24510: 'Baltimore City, MD', 11001: 'District of Columbia'}


def series(fips):
    """Observed and combined forecast for 2021 and 2022, as scored (each year with its own anomaly SD)."""
    P.FORECASTS, P.RECOMBINED, P.COUNTIES = [], [(FORECAST, INPUTS)], 'all'
    out = {}
    for es in ('test', 'holdout'):
        P.EVAL_SET = es
        s, _ = P.model_series()
        out[es] = {f: s[f] for f in fips if f in s}
    return out


def mark(ax, d):
    """Find and match events per calendar year exactly as the scoring does; draw them."""
    sd_o = np.nanstd(d['observed'].to_numpy(float) - d['clim_obs'].to_numpy(float))
    sd_f = np.nanstd(d[FORECAST].to_numpy(float) - d[f'clim_{FORECAST}'].to_numpy(float))
    counts = {'peak': [0, 0, 0], 'trough': [0, 0, 0]}          # hits, observed, false alarms
    for _, g in d.groupby(d['datetime'].dt.year):
        g = g.sort_values('datetime').reset_index(drop=True)
        if len(g) < P.MIN_SEGMENT_DAYS:
            continue
        o, fc = g['observed'].to_numpy(float), g[FORECAST].to_numpy(float)
        op, ot = P.find_events(o, sd_o, P.HEADLINE['prominence_sd'], P.HEADLINE['min_separation'])
        fp, ft = P.find_events(fc, sd_f, P.HEADLINE['prominence_sd'], P.HEADLINE['min_separation'])
        for kind, oe, fe, m in (('peak', op, fp, '^'), ('trough', ot, ft, 'v')):
            pairs = P.match(oe, fe, TOL)
            hit_o = set(pairs[:, 0]) if len(pairs) else set()
            hit_f = set(pairs[:, 1]) if len(pairs) else set()
            for i in oe:
                ax.plot(g['datetime'][i], o[i], m, ms=6.5, zorder=4,
                        **({'color': HIT_C} if i in hit_o else {'mfc': 'none', 'mec': MISS_C, 'mew': 1.4}))
            fa = [j for j in fe if j not in hit_f]
            ax.plot(g['datetime'][fa], fc[fa], 'x', color=FA_C, ms=5.5, mew=1.4, zorder=4)
            counts[kind][0] += len(hit_o)
            counts[kind][1] += len(oe)
            counts[kind][2] += len(fa)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fips', type=int, nargs='*')
    args, _ = ap.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    picked, table = choose()
    table.to_csv(os.path.join(OUT_DIR, 'example_choice.csv'))
    print(table[table['sig_both']].head(15).round(3).to_string())
    fips = args.fips or picked
    print(f'\nexamples: {fips}')
    s = series(fips)
    fig, axes = plt.subplots(len(fips), 1, figsize=(10, 2.3 * len(fips)), sharex=True, squeeze=False)
    for ax, f in zip(axes[:, 0], fips):
        d = pd.concat([s[es][f] for es in ('test', 'holdout') if f in s[es]]).sort_values('datetime')
        ax.plot(d['datetime'], d['observed'], color=OBS_C, lw=1.1)
        ax.plot(d['datetime'], d[FORECAST], color=FC_C, lw=1.3)
        c = {}
        for es in ('test', 'holdout'):
            if f in s[es]:
                for k, v in mark(ax, s[es][f]).items():
                    c[k] = [a + b for a, b in zip(c.get(k, [0, 0, 0]), v)]
        label = f'{COUNTY_NAMES[f]} (FIPS {f})' if f in COUNTY_NAMES else f'FIPS {f}'
        ax.set_title(f'{label}; peaks: {c["peak"][0]}/{c["peak"][1]} hit, {c["peak"][2]} false alarms; troughs: '
                     f'{c["trough"][0]}/{c["trough"][1]} hit, {c["trough"][2]} false alarms', fontsize=9, loc='left')
        ax.yaxis.grid(True, color='#d9d9d9', lw=0.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    handles = [Line2D([], [], color=OBS_C, lw=1.1, label='Observed'),
               Line2D([], [], color=FC_C, lw=1.3, label='Combined forecast (seasonal + residual, H+M)'),
               Line2D([], [], marker='^', ls='', color=HIT_C, label='Peak, hit'),
               Line2D([], [], marker='^', ls='', mfc='none', mec=MISS_C, mew=1.4, label='Peak, missed'),
               Line2D([], [], marker='v', ls='', color=HIT_C, label='Trough, hit'),
               Line2D([], [], marker='v', ls='', mfc='none', mec=MISS_C, mew=1.4, label='Trough, missed'),
               Line2D([], [], marker='x', ls='', color=FA_C, mew=1.4, label='False alarm (forecast event, no match)')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0.03, 0.08, 1, 1))
    # One shared y label and one shared x label (fig.text works on any matplotlib version)
    fig.text(0.01, 0.54, 'Allergy intensity', rotation=90, va='center', ha='left', fontsize=10)
    fig.text(0.515, 0.07, 'Date', ha='center', va='center', fontsize=10)
    for fmt in FORMATS:
        fig.savefig(os.path.join(OUT_DIR, f'peak_examples.{fmt}'), dpi=300, bbox_inches='tight')
    print(f'saved {os.path.abspath(OUT_DIR)}/peak_examples.(png, svg, pdf)')


if __name__ == '__main__':
    main()