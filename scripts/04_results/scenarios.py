"""
scenarios.py -- model choice and sensitivity tables: full ensemble vs LightGBM (seasonal) + CatBoost (residual) in
2021 (pilot counties only, and pilots excluded), 2022 and both, every combination of the three models, and the
trend variants (held at the end of training, training mean, modelled, observed).

Run from the outputs/ folder of the repo, after run_paper.py (03_models):
    python ../scripts/04_results/scenarios.py
Writes ./figures_stl_scenarios/. (Was the scenarios cell of the figures notebook.)
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')
_HERE = os.path.dirname(os.path.abspath(__file__))
_glb = {'__name__': 'make_rnr_figures', '__file__': os.path.join(_HERE, 'make_rnr_figures.py')}
exec(compile(open(_glb['__file__']).read(), _glb['__file__'], 'exec'), _glb)   # defines violin_panel; runs nothing
violin_panel = _glb['violin_panel']


def display(t):
    print(t.to_string())


# =============================================================================
# Scenarios: full ensemble vs LightGBM (seasonal) + CatBoost (residual), 2021 / 2022 / both, plus every model combo.
# Self-contained: reads the prediction files directly and rebuilds every ensemble here (inverse test-year MSE
# weights per county, as in training). Nothing from the settings cells or earlier runs is used, except
# violin_panel() for the figures, taken from make_rnr_figures.py.
# =============================================================================
import os, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

S_BASE = './ACF_RnR'          # modelling files, pilot_fips.csv, outputs_forward/
S_SUFFIX = '_rnr_old_stl'
S_OUT = './figures_stl_scenarios'
S_MODELS = ['lightgbm', 'catboost', 'elastic_net']
S_INPUTS = ['H', 'H+M', 'H+M+X']
S_COMBO_INPUTS = 'H+M'                                   # input set for the model-combination sensitivity table
# Optional population filter: a CSV with a FIPS column and a population column. None = all counties.

S_POP_FILE = None                                        # e.g. a census CSV; None = all counties (as run)
S_POP_COLUMN = 'POPULATION'                              # None = the first column whose name contains 'pop'
S_MIN_POP = 1_000_000
PERIODS = {'2021': ['test'], '2022': ['holdout'], '2021+2022': ['test', 'holdout']}
FULL = {'raw': S_MODELS, 'seasonal': S_MODELS, 'residual': S_MODELS}
PAIR = {'raw': S_MODELS, 'seasonal': ['lightgbm'], 'residual': ['catboost']}
SCENARIOS = [  # (name, models per target, period, pilot counties: 'all', 'exclude' or 'only')
    # Model choice: pilot counties only, 2021 (the comparison fixed in advance)
    ('MODEL CHOICE: full ensemble, 2021, pilot counties only', FULL, '2021', 'only'),
    ('MODEL CHOICE: LightGBM seasonal + CatBoost residual, 2021, pilot counties only', PAIR, '2021', 'only'),
    # Results: 2021 always without the pilot counties; 2022 with every county
    ('Full ensemble, 2022', FULL, '2022', 'all'),
    ('Full ensemble, 2021 (pilots excluded)', FULL, '2021', 'exclude'),
    ('Full ensemble, 2021+2022 (pilots excluded from 2021)', FULL, '2021+2022', 'exclude2021'),
    ('LightGBM seasonal + CatBoost residual, 2022', PAIR, '2022', 'all'),
    ('LightGBM seasonal + CatBoost residual, 2021 (pilots excluded)', PAIR, '2021', 'exclude'),
    ('LightGBM seasonal + CatBoost residual, 2021+2022 (pilots excluded from 2021)', PAIR, '2021+2022', 'exclude2021'),
]
if S_POP_FILE:
    S_OUT = f'{S_OUT}_pop{S_MIN_POP // 1000}k'
os.makedirs(S_OUT, exist_ok=True)
pilots = set(pd.read_csv('../data/pilot_fips.csv')['FIPS'].astype(int))

# ---- load every local prediction file once ------------------------------------------------------------------
_PRED = {}
def preds(target, inputs):
    key = (target, inputs)
    if key not in _PRED:
        folder = os.path.join(S_BASE, 'outputs_forward', f"{target}_{inputs.replace('+', '')}_forward{S_SUFFIX}",
                              'fips_results')
        _PRED[key] = {int(f.split('_')[0]): pd.read_csv(os.path.join(folder, f), parse_dates=['datetime'])
                      .set_index('datetime') for f in os.listdir(folder) if f.endswith('_predictions.csv')}
    return _PRED[key]

def ens(d, models):
    """Ensemble of `models` for one county: weights = inverse MSE on the 2021 test year."""
    m = d['set'] == 'test'
    if 'scored' in d:
        m &= d['scored'].astype(bool)
    inv = {k: 1 / np.mean((d.loc[m, 'y_true'] - d.loc[m, k]) ** 2) for k in models}
    tot = sum(inv.values())
    return sum(d[k] * (v / tot) for k, v in inv.items())

def skill(y, p, ref):
    ok = y.notna() & p.notna() & ref.notna()
    return 1 - np.mean((y[ok] - p[ok]) ** 2) / np.mean((y[ok] - ref[ok]) ** 2)

def scores(y, p, clim):
    ok = y.notna() & p.notna()
    e = y[ok] - p[ok]
    return {'skill': skill(y, p, clim), 'R2': 1 - np.sum(e ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2),
            'RMSE': np.sqrt(np.mean(e ** 2)), 'MAE': np.mean(np.abs(e))}

def county_scores(models, sets, inputs, fips):
    """Per county: direct raw ensemble, recombined (seasonal + residual + trend frozen at end of 2020), lag-7
    persistence; all scored on raw intensity on the days of `sets`."""
    r, s, q = preds('raw', inputs)[fips], preds('seasonal', inputs)[fips], preds('residual', inputs)[fips]
    trend = (r['y_true'] - s['y_true'] - q['y_true'])[r['set'] == 'train'].dropna()
    rec = ens(s, models['seasonal']) + ens(q, models['residual']) + (trend.iloc[-1] if len(trend) else 0)
    e = r['set'].isin(sets)
    y, clim = r.loc[e, 'y_true'], r.loc[e, 'climatology']
    return {'direct': scores(y, ens(r, models['raw'])[e], clim), 'combined': scores(y, rec[e], clim),
            'persistence_lag7': scores(y, r.loc[e, 'persistence_lag7'], clim)}

def summarise(per):
    """per: DataFrame county x forecast -> skill. One row per forecast."""
    rows = []
    for f in per.columns:
        x = per[f].dropna()
        rows.append({'forecast': f, 'n': len(x), 'mean': x.mean(), 'median': x.median(), 'std': x.std(),
                     'q25': x.quantile(.25), 'q75': x.quantile(.75), 'min': x.min(), 'max': x.max(),
                     'range': x.max() - x.min(), '% > 0': 100 * (x > 0).mean()})
    return pd.DataFrame(rows)

# ---- 1-6: the six scenarios ---------------------------------------------------------------------------------
all_fips = sorted(set.intersection(*(set(preds(t, i)) for t in ('raw', 'seasonal', 'residual') for i in S_INPUTS)))
if S_POP_FILE:
    import re
    _pop = pd.read_csv(S_POP_FILE, dtype=str, encoding='utf-8-sig', encoding_errors='replace')
    _pop.columns = [re.sub(r'[^A-Za-z0-9_]', '', c) for c in _pop.columns]   # drops a stray 'ï»¿' (byte-order mark)
    if 'STATEFP' in _pop.columns and 'COUNTYFP' in _pop.columns:          # census file: build FIPS from the parts
        _pop['FIPS'] = _pop['STATEFP'].astype(int) * 1000 + _pop['COUNTYFP'].astype(int)
    _fc = next(c for c in _pop.columns if c.upper() in ('FIPS', 'GEOID', 'FIPS_CODE'))
    _pc = S_POP_COLUMN or next(c for c in _pop.columns if 'pop' in c.lower())
    _pop[_pc] = pd.to_numeric(_pop[_pc].astype(str).str.replace(',', ''), errors='coerce')
    big = set(_pop.loc[_pop[_pc] > S_MIN_POP, _fc].astype(int))
    missing = [f for f in all_fips if f not in set(_pop[_fc].astype(int))]
    all_fips = [f for f in all_fips if f in big]
    print(f'Population filter: {_pc} > {S_MIN_POP:,} -> {len(all_fips)} counties '
          f'({len(missing)} study counties not in {S_POP_FILE})')
print(f'{len(all_fips)} counties with raw, seasonal and residual predictions for {S_INPUTS}; {len(pilots)} pilots\n')
SCEN_TABLES = {}
def pick(rule):
    if rule == 'only':
        return [f for f in all_fips if f in pilots]
    if rule == 'exclude':
        return [f for f in all_fips if f not in pilots]
    return list(all_fips)                                   # 'all' and 'exclude2021' (handled per county below)

def sets_for(f, period, rule):
    """Days scored for county f: for 'exclude2021', a pilot county is scored on 2022 only."""
    if rule == 'exclude2021' and f in pilots:
        return ['holdout']
    return PERIODS[period]

for name, models, period, rule in SCENARIOS:
    fips = pick(rule)
    sk, other = {}, []
    for inputs in S_INPUTS:
        res = {f: county_scores(models, sets_for(f, period, rule), inputs, f) for f in fips}
        sk[f'Direct {inputs}'] = {f: v['direct']['skill'] for f, v in res.items()}
        sk[f'Combined {inputs}'] = {f: v['combined']['skill'] for f, v in res.items()}
        if inputs == S_INPUTS[0]:
            sk['Persistence (lag 7)'] = {f: v['persistence_lag7']['skill'] for f, v in res.items()}
        for kind in ('direct', 'combined'):
            o = pd.DataFrame([v[kind] for v in res.values()])
            other.append({'forecast': f"{kind.capitalize()} {inputs}", 'R2 mean': o['R2'].mean(),
                          'RMSE median': o['RMSE'].median(), 'MAE median': o['MAE'].median()})
    per = pd.DataFrame(sk)
    order = [f'Direct {i}' for i in S_INPUTS] + [f'Combined {i}' for i in S_INPUTS] + ['Persistence (lag 7)']
    per = per[order]
    t = summarise(per).merge(pd.DataFrame(other), on='forecast', how='left')
    SCEN_TABLES[name] = t
    tag = name.lower().replace(' ', '_').replace(',', '').replace('(', '').replace(')', '').replace('+', 'p')
    per.to_csv(os.path.join(S_OUT, f'per_county_{tag}.csv'))
    t.to_csv(os.path.join(S_OUT, f'summary_{tag}.csv'), index=False)

    print(f'=== {name}: {len(fips)} counties, skill over climatology on raw intensity ===')
    display(t.round(3))
    fig, ax = plt.subplots(figsize=(1.6 * len(order) + 1.0, 4.8))
    colors = ['#4C72B0', '#55A868', '#DD8452', '#8172B3', '#CC79A7', '#C44E52', '#9A9A9A']
    labels = [o.replace('Direct ', 'Direct\n').replace('Combined ', 'Combined\n').replace(' (lag 7)', '\n(lag 7)')
              for o in order]
    violin_panel(ax, [per[o] for o in order], labels, colors[:len(order)], f'Skill over climatology ({period})',
                 'Forecast (combined = pred. seasonal + pred. residual + trend at end of training)', floor=-1.0)
    ax.set_title(f'{name} (n = {len(fips)})', fontsize=9.5, loc='left', color='#6b6b6b')
    for fmt in ('png', 'pdf'):
        fig.savefig(os.path.join(S_OUT, f'violins_{tag}.{fmt}'), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)

# ---- 7: every combination of the three models (no figures) -------------------------------------------------
subsets = [list(c) for k in (1, 2, 3) for c in itertools.combinations(S_MODELS, k)]
short = {'lightgbm': 'LGBM', 'catboost': 'CB', 'elastic_net': 'EN'}
lab = lambda c: '+'.join(short[m] for m in c)
combo_rows = []
for scen_label, period, rule in [('2021, pilot counties only (model choice)', '2021', 'only'),
                                 ('2021 (pilots excluded)', '2021', 'exclude'), ('2022', '2022', 'all'),
                                 ('2021+2022 (pilots excluded from 2021)', '2021+2022', 'exclude2021')]:
    fips = pick(rule)
    # direct raw: each subset
    for c in subsets:
        x = pd.Series({f: county_scores({'raw': c, 'seasonal': c, 'residual': c}, sets_for(f, period, rule),
                                        S_COMBO_INPUTS, f)['direct']['skill'] for f in fips})
        combo_rows.append({'period': scen_label, 'forecast': 'direct raw', 'raw': lab(c), 'seasonal': '',
                           'residual': '', 'n': len(x), 'mean': x.mean(), 'median': x.median(), 'std': x.std(),
                           'min': x.min(), 'max': x.max(), 'range': x.max() - x.min()})
    # combined: every seasonal subset x every residual subset
    for cs, cr in itertools.product(subsets, subsets):
        x = pd.Series({f: county_scores({'raw': S_MODELS, 'seasonal': cs, 'residual': cr}, sets_for(f, period, rule),
                                        S_COMBO_INPUTS, f)['combined']['skill'] for f in fips})
        combo_rows.append({'period': scen_label, 'forecast': 'combined', 'raw': '', 'seasonal': lab(cs),
                           'residual': lab(cr), 'n': len(x), 'mean': x.mean(), 'median': x.median(), 'std': x.std(),
                           'min': x.min(), 'max': x.max(), 'range': x.max() - x.min()})
    print(f'  combinations done: {scen_label}')
COMBOS = pd.DataFrame(combo_rows)
COMBOS.to_csv(os.path.join(S_OUT, f'model_combinations_{S_COMBO_INPUTS.replace("+", "")}.csv'), index=False)
print(f'\n=== Every model combination, {S_COMBO_INPUTS}, skill over climatology on raw intensity '
      f'(LGBM = LightGBM, CB = CatBoost, EN = ElasticNet) ===')
with pd.option_context('display.max_rows', 500):
    display(COMBOS.round(3))

# ---- 8: top 3 performers --------------------------------------------------------------------------------------
# Ranked within each period and forecast type: rank of mean (higher better), std and range (lower better);
# overall = average of the three ranks.
tops = []
for (period, kind), g in COMBOS.groupby(['period', 'forecast'], sort=False):
    g = g.copy()
    g['rank_mean'] = g['mean'].rank(ascending=False)
    g['rank_std'] = g['std'].rank(ascending=True)
    g['rank_range'] = g['range'].rank(ascending=True)
    g['rank_overall'] = g[['rank_mean', 'rank_std', 'rank_range']].mean(axis=1)
    tops.append(g.sort_values(['rank_overall', 'rank_mean']).head(3))
TOP3 = pd.concat(tops)
TOP3.to_csv(os.path.join(S_OUT, 'top3_model_combinations.csv'), index=False)
print('\n=== Top 3 per period and forecast type (average rank of mean, std, range) ===')
display(TOP3[['period', 'forecast', 'raw', 'seasonal', 'residual', 'n', 'mean', 'median', 'std', 'range',
              'rank_mean', 'rank_std', 'rank_range', 'rank_overall']].round(3))
print('\n=== Top 3 by mean alone ===')
display(COMBOS.sort_values('mean', ascending=False).groupby(['period', 'forecast'], sort=False).head(3)
        [['period', 'forecast', 'raw', 'seasonal', 'residual', 'n', 'mean', 'median', 'std', 'range']].round(3))
print(f'\nEverything is also saved in {os.path.abspath(S_OUT)}')

# ---- 9: does the combined forecast win because it is handed the trend? -------------------------------------
# All on raw intensity, H+M, LightGBM seasonal + CatBoost residual (PAIR). Trend = raw - seasonal - residual.
#   Direct                               the raw model as it is (it must learn the level itself)
#   Direct + trend level                 the raw model shifted by (trend at end of training - mean training trend):
#                                        the same level information the combined forecast gets
#   Climatology + trend level            no model at all: climatology shifted the same way (a trend-only forecast)
#   Combined, trend at end of training   the current combined forecast
#   Combined, mean training trend        combined without the end-of-training level
#   Combined, predicted trend            combined with a modelled trend (needs the 'trend' runs; skipped if absent)
#   Combined, observed trend (oracle)    combined with the actual trend of the scored days: an upper bound
# If 'Direct + trend level' closes most of the gap to the combined forecast, the advantage is the trend level.
T_INPUTS = S_COMBO_INPUTS
T_MODELS = dict(PAIR, trend=S_MODELS)
try:
    preds('trend', T_INPUTS)
    HAVE_TREND = True
except FileNotFoundError:
    HAVE_TREND = False
    print(f"\n(no 'trend' runs for {T_INPUTS} with suffix {S_SUFFIX}: 'Combined, predicted trend' is skipped)")

def trend_variants(fips, sets):
    r, s, q = preds('raw', T_INPUTS)[fips], preds('seasonal', T_INPUTS)[fips], preds('residual', T_INPUTS)[fips]
    tr = r['y_true'] - s['y_true'] - q['y_true']
    tr_train = tr[r['set'] == 'train'].dropna()
    frozen, mean_tr = tr_train.iloc[-1], tr_train.mean()
    sq = ens(s, T_MODELS['seasonal']) + ens(q, T_MODELS['residual'])
    direct = ens(r, T_MODELS['raw'])
    f = {'Direct': direct,
         'Direct + trend level': direct + (frozen - mean_tr),
         'Climatology + trend level': r['climatology'] + (frozen - mean_tr),
         'Combined, trend at end of training': sq + frozen,
         'Combined, mean training trend': sq + mean_tr}
    if HAVE_TREND and fips in preds('trend', T_INPUTS):
        f['Combined, predicted trend'] = sq + ens(preds('trend', T_INPUTS)[fips], T_MODELS['trend'])
    f['Combined, observed trend (oracle)'] = sq + tr
    e = r['set'].isin(sets)
    out = {k: skill(r.loc[e, 'y_true'], v[e], r.loc[e, 'climatology']) for k, v in f.items()}
    out['trend change in scored days (SD units of raw)'] = (tr[e].mean() - frozen) / r.loc[r['set'] == 'train', 'y_true'].std()
    return out

for period, rule in [('2021', 'exclude'), ('2022', 'all'), ('2021+2022', 'exclude2021')]:
    fips = pick(rule)
    per = pd.DataFrame({f: trend_variants(f, sets_for(f, period, rule)) for f in fips}).T
    drift = per.pop('trend change in scored days (SD units of raw)')
    t = summarise(per)
    tag = period.replace('+', 'p')
    per.assign(trend_drift_sd=drift).to_csv(os.path.join(S_OUT, f'trend_check_per_county_{tag}.csv'))
    t.to_csv(os.path.join(S_OUT, f'trend_check_{tag}.csv'), index=False)
    print(f'\n=== Trend check, {period}{" (pilots excluded)" if rule == "exclude" else (" (pilots excluded from 2021)" if rule == "exclude2021" else "")}: {len(fips)} counties, '
          f'{T_INPUTS}, skill over climatology on raw intensity ===')
    print(f'Trend in the scored days minus trend at end of training (in SDs of raw intensity): median '
          f'{drift.median():+.3f}, IQR [{drift.quantile(.25):+.3f}, {drift.quantile(.75):+.3f}]')
    display(t.round(3))
    order = list(per.columns)
    fig, ax = plt.subplots(figsize=(1.6 * len(order) + 1.0, 4.8))
    pal = ['#4C72B0', '#64B5CD', '#9A9A9A', '#CC79A7', '#DA8BC3', '#DD8452', '#8C613C']
    labels = [o.replace(', ', ',\n').replace(' + ', ' +\n') for o in order]
    violin_panel(ax, [per[o] for o in order], labels, pal[:len(order)], f'Skill over climatology ({period})',
                 'Forecast', floor=-1.0)
    ax.set_title(f'Trend check, {T_INPUTS}, LightGBM seasonal + CatBoost residual (n = {len(fips)})',
                 fontsize=9.5, loc='left', color='#6b6b6b')
    for fmt in ('png', 'pdf'):
        fig.savefig(os.path.join(S_OUT, f'trend_check_{tag}.{fmt}'), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)