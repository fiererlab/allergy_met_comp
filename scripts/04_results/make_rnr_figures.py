"""
make_rnr_figures.py -- figures and tables for the Chapter 2 R&R, from the multi_loop_forward outputs.

One notebook cell: edit the settings, run it. Every figure is saved as PNG and SVG in OUT_DIR, every table
as CSV. Anything whose runs are not finished yet is skipped with a message, so the cell can be re-run as
runs come in.

  Which models make the 'ensemble' (ENSEMBLE_MODELS, added 18 Nov 2026)
    None (default) = every model the run has. Or a list, e.g. ['lightgbm', 'catboost'], or one list per target,
    e.g. {'seasonal': ['lightgbm'], 'residual': ['catboost'], 'raw': ['lightgbm', 'catboost']} (the pairing).
    When the choice differs from the ensemble stored in a run, the ensemble is rebuilt in memory from the stored
    model columns, exactly as the training script builds it (inverse-MSE weights on the 2021 test year, pooled
    over the counties that share a model), and every 'ensemble' figure and table uses the rebuilt one.
    Nothing in the run folders is changed. The rebuilt weights are unweighted MSE even for runs made with
    SAMPLE_WEIGHTS, and quantile ensembles (ensemble_q*) are not rebuilt (they are dropped when it is).
    stats/ensemble_members.csv lists the models used per run.
  Pilot counties (PILOT_FILE, PILOT_COUNTIES)
    The pilot counties choose the model pairing on 2021, so their 2021 scores are not reported as results:
    with PILOT_COUNTIES = 'auto', they are left out when EVAL_SET = 'test' and kept for 'holdout' (2022).
    'only' scores the pilot counties alone (for the model choice itself); 'all' ignores the pilot file.

  Main text
    Fig. 3   fig3_ladder_{target}            skill over climatology by input set, one dot per county
  Supplement
    S-a      ladder_{target}                 the same ladder for the other targets
    S-b      models_{target}_{inputs}        skill over climatology per model
    S-c      scales_{target}_{inputs}        local vs regional vs national, paired by county
    S-d      monthly_{target}_{inputs}       skill over climatology by month, county x month heatmap
    S-e      uplift_map_{target}             what weather adds (H -> H+M) by county
    S-f      examples_raw_seasonal_residual  holdout time series for a few counties, one column per target
  Tables
    uplift_tests_{target}.csv            paired uplift between input sets (Wilcoxon signed-rank, Holm)
    scale_tests_{target}_{inputs}.csv    paired differences between scales
    spikes_{target}.csv                  hit rate and false-alarm ratio for high-allergy days (Reviewer 1, Minor 4)

  Pollen comparison (runs made with POLLEN_MODE = True; skipped until they exist)
    Fig. 4   fig4_pollen_ladder              skill over climatology for H, H+P, H+M, H+M+P, lines join each county
    S-g      pollen_anomaly_lags             correlation of intensity and pollen anomalies by lag
    stats/pollen_tests.csv, pollen_headline.csv, pollen_anomaly_corr*.csv
  Quantile forecasts (runs made with QUANTILES set; QUANTILE_SUFFIX if they have their own suffix)
    S-h      quantile_reliability_*          observed vs nominal coverage per quantile, one line per model
    stats/quantile_calibration.csv           coverage per quantile, interval coverage and width, pinball loss
    The example figure shades the ensemble's outer interval when the predictions have quantile columns.
  Statistics (folder stats/, plus stats/stats_report.md with every table in one readable file)
    performance_all.csv        every model and reference, every run, test and holdout: median, IQR, mean of
                               skill (vs climatology, persistence lag 1 and lag 7), R2, RMSE, MAE, Pearson r
    headline.csv               the ensemble per target x scale x input set: the numbers for the Results text
    references.csv             climatology and persistence on their own (R2, RMSE, MAE)
    uplift_tests_*.csv         paired uplift between input sets (Wilcoxon signed-rank, Holm)
    ensemble_vs_models_*.csv   ensemble against each single model, paired
    ensemble_weights.csv       mean ensemble weight per model
    ensemble_members.csv       the models in each run's ensemble, and whether it was rebuilt here
    decomposed_vs_direct.csv   seasonal + residual (+ trend) recombined vs the raw model, on the raw series
    scales_*.csv               local vs regional vs national, paired
    ecoregions_*.csv           skill and uplift by level I and level II ecoregion
    monthly_summary_*.csv      skill over climatology by month: all counties and per level I ecoregion
    spikes_*.csv               hit rate and false-alarm ratio on high-allergy days

Skill over climatology = 1 - MSE_model / MSE_climatology (0 = as good as climatology, 1 = perfect).
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import pearsonr, wilcoxon

warnings.filterwarnings('ignore', category=RuntimeWarning)

# =============================================================================
# Settings
# =============================================================================
RNR_DIR = './ACF_RnR'   # DATA: the modelling files (same RNR_DIR as multi_loop_forward)
RESULTS_DIR = './ACF_RnR'                         # RESULTS: the folder holding outputs_forward/ (multi_loop_forward's
                                                  # OUTPUT_DIR). For the STL fork both are './ACF_RnR'
SUFFIX = '_rnr_old_stl'                             # RUN_SUFFIX of the batch ('_rnr_old_stl' for the STL fork)
QUANTILE_SUFFIX = None                            # RUN_SUFFIX of runs made with QUANTILES set; None = the same as SUFFIX

OUT_DIR = './figures_stl'
FORMATS = ('png', 'svg', 'pdf')
DPI = 300

# Models in the 'ensemble': None = every model the run has; a list; or a dict per target (targets not listed:
# every model), e.g. {'seasonal': ['lightgbm'], 'residual': ['catboost']}. See the docstring.
ENSEMBLE_MODELS = None
PILOT_FILE = '../data/pilot_fips.csv'             # from select_pilot_counties.py (in RNR_DIR or a full path); None = none
PILOT_COUNTIES = 'auto'                           # 'auto' (drop them when EVAL_SET = 'test'), 'exclude', 'only', 'all'
POLLEN_FIPS = [48029, 48121, 21111, 32003]
MAIN_TARGET = 'raw'                               # Fig. 3
OTHER_TARGETS = ['residual', 'seasonal']          # Supplement ladders
EVAL_SET = 'holdout'                              # 'holdout' (2022) or 'test' (2021)

LADDER = ['H', 'H+L', 'H+M', 'H+M+X', 'H+L+M']    # order on the x-axis (input sets not run are left out)
LADDER_REFERENCES = ['persistence_lag7']          # reference forecasts drawn as extra violins after the input sets;
                                                  # add 'persistence_lag1' to show it too (near-perfect by construction)
LADDER_LABELS = {'H+P': 'H +\npollen (P)', 'H+M+P': 'H + M +\npollen (P)', 'H+L+M+P': 'H + L + M\n+ P',
                 'H': 'Harmonics\n(H)', 'H+L': 'H + recent\nintensity (L)', 'H+M': 'H +\nweather (M)',
                 'H+M+X': 'H + M +\ninteractions (X)', 'H+L+M': 'H + L + M'}
# Paired comparisons for the uplift table: (from, to)
UPLIFT_PAIRS = [('H', 'H+L'), ('H', 'H+M'), ('H+M', 'H+M+X'), ('H+L', 'H+L+M'), ('H+M', 'H+L+M')]

MODELS_INPUTS = 'H+M'                             # run used for the per-model figure and tables
SCALE_INPUTS = 'H+M'                              # run used for local vs regional vs national (no intensity lags:
                                                  # tests whether weather relationships transfer between counties)
MONTHLY_INPUTS = 'H+M'                            # run used for the monthly heatmap
POOL_TEST_AND_HOLDOUT_MONTHLY = False             # True: each month scored on 2021 + 2022 (about 60 days)
EXAMPLE_FIPS = None                               # e.g. [17031, 6037, 48201, 32003]; None = picked automatically
EXAMPLE_INPUTS = ['H+M', 'H+M+X']                 # ensembles drawn in the example panels
EXAMPLE_TARGETS = ['raw', 'seasonal', 'residual']  # one column each; targets without runs are left out
EXAMPLE_SHOW_RECOMBINED = True                    # raw column: also draw seasonal + residual recombined
SPIKE_QUANTILE = 0.90                             # a high-allergy day: above this quantile of the county's training days

POLLEN_SUFFIX = SUFFIX + '_pollen_wk'                # the pollen runs' folder suffix
POLLEN_LADDER = ['H', 'H+P', 'H+M', 'H+M+P', 'H+L+M', 'H+L+M+P']   # drawn if run, in this order
POLLEN_PAIRS = [('H', 'H+P'), ('H', 'H+M'), ('H+P', 'H+M'), ('H+M', 'H+M+P'), ('H+L+M', 'H+L+M+P')]
POLLEN_FILE = '../data/pollen_daily.csv'          # from build_pollen_daily.py (NAB data, not in the repo)
POLLEN_COLUMN = None
POLLEN_MAX_GAP = 3
ANOMALY_MAX_LAG = 14                              # pollen leading intensity by 0..14 days
TRAIN_START, TRAIN_END, TEST_END = '2017-01-01', '2020-12-31', '2021-12-31'   # as in multi_loop_forward
CLIM_SMOOTH_DAYS = 31
DECOMP_INPUTS = 'H+M'                             # input set for decomposed (seasonal + residual) vs direct (raw)
Y_FLOOR = -1.0                                    # y-axis floor for skill; counties below it are counted under the violin
COLOR_BY_L1 = True                                # ladder dots coloured by level I ecoregion (as Fig. 1)
STATES_SHP = '../data/tl_2024_us_state.shp'        # for the map; a plain scatter is drawn if it is missing

LEVEL1_NAMES = {'5': 'Northern Forests', '6': 'Northwestern Forested Mountains', '7': 'Marine West Coast Forest',
                '8': 'Eastern Temperate Forests', '9': 'Great Plains', '10': 'North American Deserts',
                '11': 'Mediterranean California', '12': 'Southern Semiarid Highlands', '13': 'Temperate Sierras',
                '15': 'Tropical Wet Forests'}
OKABE_ITO = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#F0E442', '#000000']
KNOWN_MODELS = ['lightgbm', 'catboost', 'xgb', 'rf', 'elastic_net', 'svr', 'spline_ridge', 'mlp', 'tabpfn_ts']
MODEL_LABELS = {'rf': 'RF', 'xgb': 'XGBoost', 'catboost': 'CatBoost', 'elastic_net': 'ElasticNet', 'mlp': 'MLP',
                'lightgbm': 'LightGBM', 'tabpfn_ts': 'TabPFN-TS', 'svr': 'SVR', 'spline_ridge': 'Spline\nridge',
                'ensemble': 'Ensemble',
                'persistence_lag1': 'Persistence\n(lag 1)', 'persistence_lag7': 'Persistence\n(lag 7)'}
INK, MUTED, GRID = '#222222', '#6b6b6b', '#d9d9d9'
# Diverging: blue (worse than climatology) - light grey (same) - orange-brown (better)
DIVERGING = LinearSegmentedColormap.from_list('skill', ['#2166ac', '#92c5de', '#e8e8e8', '#f4a582', '#b2182b'])

# Violin figures, in the style of the paper's existing Fig. 3 and Online Resource 3: grey panel, white grid lines,
# translucent violins cut at the data range, a narrow box (IQR, whiskers to 1.5 IQR) with a white median dot, and the
# mean (mu) in a label along the top. Colours as in those figures: national blue, regional green, local pink.
PANEL_BG = '#f2f2f2'
VIOLIN_ALPHA = 0.6
SCALE_COLORS = {'national': '#4C72B0', 'regional': '#55A868', 'local': '#CC79A7'}
INPUT_COLORS = {'H': '#4C72B0', 'H+M': '#55A868', 'H+M+X': '#DD8452', 'H+L': '#8172B3', 'H+L+M': '#937860',
                'H+P': '#C44E52', 'H+M+P': '#CC79A7', 'H+L+M+P': '#8C613C'}
REFERENCE_COLOR = '#9A9A9A'
MODEL_COLORS = {'ensemble': '#CC79A7', 'lightgbm': '#55A868', 'catboost': '#DD8452', 'elastic_net': '#4C72B0',
                'svr': '#8172B3', 'spline_ridge': '#937860', 'xgb': '#C44E52', 'rf': '#64B5CD', 'mlp': '#DA8BC3',
                'tabpfn_ts': '#8C8C8C', 'persistence_lag1': REFERENCE_COLOR, 'persistence_lag7': REFERENCE_COLOR}


def violin_panel(ax, data, labels, colors, ylabel, xlabel=None, floor=None, zero_line=True):
    """Violins in the paper's style. data: list of 1-D arrays/Series (NaNs dropped). Values below `floor` stay in
    the violin and the statistics but fall below the axis; how many is written at the bottom."""
    vals = [np.asarray(pd.Series(d, dtype=float).dropna(), float) for d in data]
    pos = np.arange(len(vals))
    ax.set_facecolor(PANEL_BG)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#cccccc')
    ax.yaxis.grid(True, color='white', lw=1.3)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK, labelsize=9.5)
    ok = [i for i, v in enumerate(vals) if len(v) >= 2 and np.ptp(v) > 0]
    if ok:
        parts = ax.violinplot([vals[i] for i in ok], positions=pos[ok], widths=0.62, showextrema=False)
        for body, i in zip(parts['bodies'], ok):
            body.set_facecolor(colors[i])
            body.set_edgecolor('none')
            body.set_alpha(VIOLIN_ALPHA)
    allv = np.concatenate([v for v in vals if len(v)]) if any(len(v) for v in vals) else np.array([0.0])
    top = max(allv.max(), 0.0)
    bottom = min(allv.min(), 0.0)
    if floor is not None:
        bottom = max(bottom, floor)
    span = max(top - bottom, 1e-6)
    for i, v in enumerate(vals):
        if not len(v):
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        wlo, whi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
        ax.plot([i, i], [wlo, whi], color='#444444', lw=1.3, zorder=3, solid_capstyle='butt')
        ax.add_patch(Rectangle((i - 0.04, q1), 0.08, max(q3 - q1, 1e-9), fc='#555555', ec='#333333', lw=0.8,
                               zorder=4))
        ax.plot(i, med, 'o', ms=5.5, color='white', zorder=5)
        ax.text(i, top + 0.11 * span, f'\u03bc={v.mean():.3f}', ha='center', va='center', fontsize=9.5,
                fontweight='bold', zorder=6,
                bbox={'boxstyle': 'round,pad=0.3', 'fc': 'white', 'ec': '#cccccc', 'lw': 0.8})
        if floor is not None and (v < floor).any():
            ax.text(i, floor + 0.02 * span, f'{(v < floor).sum()} below {floor:g}', ha='center', va='bottom',
                    fontsize=7.5, color=MUTED)
    if zero_line and bottom < 0 < top + 0.2 * span:
        ax.axhline(0, color='#9a9a9a', lw=1, zorder=1)
    ax.set_ylim(bottom - 0.04 * span, top + 0.19 * span)
    ax.set_xlim(-0.6, len(vals) - 0.4)
    ax.set_xticks(pos, labels)
    ax.set_ylabel(ylabel, fontsize=11)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11, fontweight='bold')


def skill_label():
    return f'Skill over climatology ({"2022" if EVAL_SET == "holdout" else "2021"})'

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'text.color': INK, 'axes.spines.top': False,
                     'axes.spines.right': False, 'svg.fonttype': 'none'})
STATS_DIR = os.path.join(OUT_DIR, 'stats')
os.makedirs(STATS_DIR, exist_ok=True)


# =============================================================================
# Loading
# =============================================================================
def run_folder(target, inputs, scale='local', suffix=None):
    tag = '' if scale == 'local' else f'_{scale}'
    suffix = SUFFIX if suffix is None else suffix
    return os.path.join(RESULTS_DIR, 'outputs_forward', f"{target}_{inputs.replace('+', '')}{tag}_forward{suffix}")


def pilot_set():
    if PILOT_FILE is None:
        return set()
    path = PILOT_FILE if os.path.isabs(PILOT_FILE) or os.path.exists(PILOT_FILE) else os.path.join(RNR_DIR, PILOT_FILE)
    if not os.path.exists(path):
        print(f'  (no pilot file at {path}: all counties used)')
        return set()
    return set(pd.read_csv(path)['FIPS'].astype(int))


PILOT = pilot_set()
PILOT_RULE = {'auto': 'exclude' if EVAL_SET == 'test' else 'all'}.get(PILOT_COUNTIES, PILOT_COUNTIES)
if PILOT_RULE not in ('exclude', 'only', 'all'):
    raise ValueError("PILOT_COUNTIES: use 'auto', 'exclude', 'only' or 'all'")


def keep_county(f):
    if not PILOT or PILOT_RULE == 'all':
        return True
    return (int(f) in PILOT) == (PILOT_RULE == 'only')


def filter_counties(d):
    return d[d['FIPS'].map(keep_county)] if d is not None and len(d) else d


def models_wanted(target, available):
    """The models the ensemble should use for this target, from ENSEMBLE_MODELS, among those the run has."""
    want = ENSEMBLE_MODELS.get(target) if isinstance(ENSEMBLE_MODELS, dict) else ENSEMBLE_MODELS
    if want is None:
        return list(available)
    missing = [m for m in want if m not in available]
    if missing:
        print(f'  NOTE: {target}: {missing} not in this run (it has {available}); left out of the ensemble')
    return [m for m in want if m in available]


REBUILT = {}           # (target, inputs, scale, suffix) -> {FIPS: predictions with the rebuilt 'ensemble'}
MEMBERS = []           # rows for ensemble_members.csv
WEIGHTS = {}           # (target, inputs, scale, suffix) -> {FIPS: weights}


def _metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 3:
        return {'r2': np.nan, 'pearson': np.nan, 'mae': np.nan, 'rmse': np.nan, 'n': len(y)}
    ss = ((y - y.mean()) ** 2).sum()
    return {'r2': 1 - ((y - p) ** 2).sum() / ss if ss > 0 else np.nan,
            'pearson': pearsonr(y, p)[0] if np.std(p) > 0 else np.nan,
            'mae': np.mean(np.abs(y - p)), 'rmse': float(np.sqrt(np.mean((y - p) ** 2))), 'n': len(y)}


def rebuild_ensemble(target, inputs, scale, suffix, models):
    """Rebuild a run's ensemble from its stored model columns, as the training script does: weights = inverse
    MSE on the test year over all rows of each model group; per row, a weighted mean over the models with a
    prediction. Returns ({FIPS: predictions}, {FIPS: metrics dict}, {FIPS: weights})."""
    folder = run_folder(target, inputs, scale, suffix)
    files = sorted(int(f.split('_')[0]) for f in os.listdir(os.path.join(folder, 'fips_results'))
                   if f.endswith('_predictions.csv'))
    if scale == 'local':
        # One model per county: use every county that has a predictions file. (run_metadata.json is written when a
        # run first starts, so its county list misses counties added later by resuming with another PILOT_FIPS.)
        groups = {f: [f] for f in files}
    else:
        with open(os.path.join(folder, 'run_metadata.json')) as fh:
            groups = json.load(fh)['groups']
        listed = {int(x) for m in groups.values() for x in m}
        if set(files) - listed:
            print(f'  WARNING: {target} {inputs} {scale}: {len(set(files) - listed)} counties have predictions but are '
                  'not in the run metadata groups (run resumed with another county list?); they are left out')
    preds, mets, wts = {}, {}, {}
    for members in groups.values():
        tables = {}
        for f in members:
            p = os.path.join(folder, 'fips_results', f'{f}_predictions.csv')
            if os.path.exists(p):
                tables[int(f)] = pd.read_csv(p, parse_dates=['datetime'])
        if not tables:
            continue
        # The chosen models this group has (pooled groups can lack TabPFN-TS or SVR, as in the training script)
        gm = [m for m in models if all(m in d.columns for d in tables.values())]
        if not gm:
            print(f'  NOTE: {target} {inputs} {scale}: a model group has none of {models}; its counties are dropped')
            continue
        allr = pd.concat(tables.values(), ignore_index=True)
        scored = (allr['set'] == 'test') & allr['y_true'].notna()
        if 'scored' in allr:
            scored &= allr['scored'].astype(bool)
        mse = {}
        for m in gm:
            p = allr.loc[scored, m].to_numpy(float)
            mse[m] = np.mean((allr.loc[scored, 'y_true'].to_numpy(float) - p) ** 2) if np.all(np.isfinite(p)) else np.inf
        inv = {m: (1 / v if np.isfinite(v) and v > 0 else 0.0) for m, v in mse.items()}
        tot = sum(inv.values())
        w = {m: (v / tot if tot > 0 else 1 / len(inv)) for m, v in inv.items()}
        for f, d in tables.items():
            P = d[gm].to_numpy(float)
            W = np.where(np.isfinite(P), np.array([w[m] for m in gm]), 0.0)
            ws = W.sum(axis=1)
            d = d.drop(columns=[c for c in d.columns if c.startswith('ensemble_q')])
            d['ensemble'] = np.where(ws > 0, (W * np.nan_to_num(P)).sum(axis=1) / np.where(ws > 0, ws, 1), np.nan)
            r = {}
            for set_name in ('test', 'holdout'):
                mask = (d['set'] == set_name)
                if 'scored' in d:
                    mask &= d['scored'].astype(bool)
                e = d[mask]
                for k, v in _metrics(e['y_true'], e['ensemble']).items():
                    r[f'ensemble_{set_name}_{k}'] = v
                for ref, tag in [('climatology', 'clim'), ('persistence_lag1', 'pers1'), ('persistence_lag7', 'pers7')]:
                    r[f'ensemble_{set_name}_ss_{tag}'] = mse_skill(e['y_true'], e['ensemble'], e[ref])
            preds[f], mets[f], wts[f] = d, r, w
    return preds, mets, wts


def apply_ensemble_choice(summary, suffix):
    """Rebuild the ensemble of every run in `summary` whose stored ensemble is not the one ENSEMBLE_MODELS asks
    for, and put the rebuilt ensemble's scores in the summary's ensemble_* columns."""
    if summary is None or summary.empty:
        return summary
    summary = summary.copy()
    for (target, inputs, scale), g in summary.groupby(['target', 'inputs', 'scale']):
        folder = run_folder(target, inputs, scale, suffix)
        # Models the run has: from the prediction files' columns (the summary table can lack a model's scores)
        pred_files = [f for f in os.listdir(os.path.join(folder, 'fips_results')) if f.endswith('_predictions.csv')] \
            if os.path.isdir(os.path.join(folder, 'fips_results')) else []
        if pred_files:
            cols = set(pd.read_csv(os.path.join(folder, 'fips_results', pred_files[0]), nrows=0).columns)
            available = [m for m in KNOWN_MODELS if m in cols]
        else:
            available = [m for m in KNOWN_MODELS if f'{m}_test_r2' in g and g[f'{m}_test_r2'].notna().any()]
        stored = None
        for f in g['FIPS']:
            p = os.path.join(folder, 'fips_results', f'{int(f)}_summary.json')
            if os.path.exists(p):
                with open(p) as fh:
                    s = json.load(fh)
                stored = s.get('ensemble_models') or list(s.get('weights', {}))
                break
        wanted = models_wanted(target, available)
        key = (target, inputs, scale, suffix)
        if not wanted:
            print(f'  {target} {inputs} {scale}: none of the chosen models are in this run; stored ensemble kept')
            wanted = stored
        rebuilt = stored is None or set(wanted) != set(stored)
        if not rebuilt:                      # drop a rebuild left over from an earlier choice in this session
            REBUILT.pop(key, None)
            WEIGHTS.pop(key, None)
        if rebuilt:
            preds, mets, wts = rebuild_ensemble(target, inputs, scale, suffix, wanted)
            REBUILT[key], WEIGHTS[key] = preds, wts
            for f, r in mets.items():
                idx = summary.index[(summary['target'] == target) & (summary['inputs'] == inputs)
                                    & (summary['scale'] == scale) & (summary['FIPS'] == f)]
                for k, v in r.items():
                    summary.loc[idx, k] = v
        MEMBERS.append({'suffix': suffix, 'target': target, 'inputs': inputs, 'scale': scale,
                        'ensemble_models': ', '.join(wanted or []), 'stored_ensemble': ', '.join(stored or []),
                        'rebuilt_here': rebuilt, 'models_in_run': ', '.join(available)})
    return summary


def load_summary():
    path = os.path.join(RESULTS_DIR, 'outputs_forward', f'all_runs_summary{SUFFIX}.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run the multi_loop_forward batch first")
    return filter_counties(apply_ensemble_choice(pd.read_csv(path), SUFFIX))


def load_ecoregions():
    """FIPS -> level I/II codes and names, latitude, longitude, from any modelling file."""
    for name in ['RAW', 'RESIDUAL', 'SEASONAL']:
        path = os.path.join(RNR_DIR, f'final_modeling_df_{name}_RnR.csv')
        if os.path.exists(path):
            cols = pd.read_csv(path, nrows=0).columns
            use = [c for c in ['FIPS', 'NA_L2CODE', 'NA_L2NAME', 'NA_L1CODE', 'NA_L1NAME', 'latitude', 'longitude']
                   if c in cols]
            eco = pd.read_csv(path, usecols=use).drop_duplicates('FIPS').set_index('FIPS')
            break
    else:
        raise FileNotFoundError('no final_modeling_df_*_RnR.csv found for the ecoregion columns')
    eco['NA_L2CODE'] = eco['NA_L2CODE'].astype(str)
    eco['L1'] = eco['NA_L2CODE'].str.split('.').str[0]
    eco['L1NAME'] = eco['L1'].map(LEVEL1_NAMES).fillna('Level I ' + eco['L1'])
    by_size = eco['L1'].value_counts().index.tolist()           # same colour rule as Fig. 1
    eco['color'] = eco['L1'].map(dict(zip(by_size, OKABE_ITO)))
    eco['l2_sort'] = eco['NA_L2CODE'].map(lambda c: tuple(float(x) for x in c.split('.')))
    return eco


def load_predictions(target, inputs, scale='local', suffix=None):
    """Per-county predictions, with the ensemble chosen by ENSEMBLE_MODELS and the pilot rule applied."""
    suffix = SUFFIX if suffix is None else suffix
    key = (target, inputs, scale, suffix)
    if key in REBUILT:
        return {f: d for f, d in REBUILT[key].items() if keep_county(f)}
    folder = os.path.join(run_folder(target, inputs, scale, suffix), 'fips_results')
    if not os.path.isdir(folder):
        return {}
    out = {}
    for f in os.listdir(folder):
        if f.endswith('_predictions.csv') and keep_county(int(f.split('_')[0])):
            d = pd.read_csv(os.path.join(folder, f), parse_dates=['datetime'])
            out[int(f.split('_')[0])] = d
    return out


def qvalue(tag):
    """'ensemble_q10' / 'q10' -> 0.10; 'q2p5' -> 0.025."""
    t = tag.rsplit('_q', 1)[-1] if '_q' in tag else tag.lstrip('q')
    return float(t.replace('p', '.')) / 100


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for fmt in FORMATS:
        fig.savefig(os.path.join(OUT_DIR, f'{name}.{fmt}'), dpi=DPI, bbox_inches='tight')
    print(f'  saved {name}')
    plt.show()
    plt.close(fig)


def mse_skill(y, pred, ref):
    y, pred, ref = (np.asarray(a, float) for a in (y, pred, ref))
    ok = np.isfinite(y) & np.isfinite(pred) & np.isfinite(ref)
    if ok.sum() < 5:
        return np.nan
    m_ref = np.mean((y[ok] - ref[ok]) ** 2)
    return 1 - np.mean((y[ok] - pred[ok]) ** 2) / m_ref if m_ref > 0 else np.nan


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_test(a, b):
    """b - a over the counties that have both."""
    d = (pd.Series(b) - pd.Series(a)).dropna()
    if len(d) < 5 or np.allclose(d, 0):
        return {'n': len(d), 'median_diff': d.median() if len(d) else np.nan, 'q25': np.nan, 'q75': np.nan,
                'share_positive': np.nan, 'W': np.nan, 'p': np.nan}
    res = wilcoxon(d)
    return {'n': len(d), 'median_diff': d.median(), 'q25': d.quantile(0.25), 'q75': d.quantile(0.75),
            'share_positive': (d > 0).mean(), 'W': res.statistic, 'p': res.pvalue}


# =============================================================================
# Figures
# =============================================================================
def ladder(summary, eco, target, name):
    """Skill over climatology by input set, one violin per input set, plus the reference forecasts
    (LADDER_REFERENCES, e.g. lag-7 persistence) as grey violins. Ensemble, local models."""
    s = summary[(summary['target'] == target) & (summary['scale'] == 'local')]
    present = [i for i in LADDER if i in set(s['inputs'])]
    if not present:
        print(f'  {name}: no local runs for target {target} yet - skipped')
        return
    col = f'ensemble_{EVAL_SET}_ss_clim'
    data = [s.loc[s['inputs'] == i, col] for i in present]
    labels = [LADDER_LABELS.get(i, i) for i in present]
    colors = [INPUT_COLORS.get(i, MUTED) for i in present]
    pers = s.drop_duplicates('FIPS')                  # references are the same in every run of a target
    for ref in LADDER_REFERENCES:
        c = f'{ref}_{EVAL_SET}_ss_clim'
        if c in pers and pers[c].notna().any():
            data.append(pers[c])
            labels.append(MODEL_LABELS.get(ref, ref))
            colors.append(REFERENCE_COLOR)
    fig, ax = plt.subplots(figsize=(1.9 * len(data) + 1.0, 4.8))
    violin_panel(ax, data, labels, colors, skill_label(), 'Model inputs', floor=Y_FLOOR)
    ax.set_title(f'{target.capitalize()} target, ensemble, local models (n = {s["FIPS"].nunique()} counties)',
                 fontsize=9.5, loc='left', color=MUTED)
    save(fig, name)


def uplift_table(summary, target):
    s = summary[(summary['target'] == target) & (summary['scale'] == 'local')]
    col = f'ensemble_{EVAL_SET}_ss_clim'
    wide = s.pivot_table(index='FIPS', columns='inputs', values=col)
    rows = []
    for a, b in UPLIFT_PAIRS:
        if a in wide and b in wide:
            rows.append({'from': a, 'to': b, **paired_test(wide[a], wide[b])})
    if not rows:
        print(f'  uplift_tests_{target}: not enough runs yet - skipped')
        return None
    t = pd.DataFrame(rows)
    t['p_holm'] = holm(t['p'].fillna(1))
    path = os.path.join(STATS_DIR, f'uplift_tests_{target}.csv')
    t.to_csv(path, index=False)
    print(f'  saved uplift_tests_{target}.csv')
    print(t.round(4).to_string(index=False))
    return t


def per_model(summary, target, inputs):
    """Skill over climatology per model type, the ensemble, and lag-7 persistence; one violin each."""
    s = summary[(summary['target'] == target) & (summary['scale'] == 'local') & (summary['inputs'] == inputs)]
    if s.empty:
        print(f'  models_{target}: no local {inputs} run yet - skipped')
        return
    order = [m for m in KNOWN_MODELS + ['ensemble', 'persistence_lag7'] if m != 'persistence_lag1']
    names = [m for m in order if f'{m}_{EVAL_SET}_ss_clim' in s and s[f'{m}_{EVAL_SET}_ss_clim'].notna().any()]
    data = [s[f'{m}_{EVAL_SET}_ss_clim'] for m in names]
    fig, ax = plt.subplots(figsize=(1.5 * len(names) + 1.0, 4.6))
    violin_panel(ax, data, [MODEL_LABELS.get(m, m) for m in names], [MODEL_COLORS.get(m, MUTED) for m in names],
                 skill_label(), 'Model', floor=Y_FLOOR)
    ax.set_title(f'{target.capitalize()} target, {inputs}, local models (n = {s["FIPS"].nunique()} counties)',
                 fontsize=9.5, loc='left', color=MUTED)
    save(fig, f"models_{target}_{inputs.replace('+', '')}")


def scales(summary, target, inputs):
    s = summary[(summary['target'] == target) & (summary['inputs'] == inputs)]
    present = [sc for sc in ['local', 'regional', 'national'] if sc in set(s['scale'])]
    if len(present) < 2:
        print(f'  scales_{target}: fewer than two scales run for {inputs} - skipped')
        return
    col = f'ensemble_{EVAL_SET}_ss_clim'
    wide = s.pivot_table(index='FIPS', columns='scale', values=col)[present].dropna()
    order = [sc for sc in ['national', 'regional', 'local'] if sc in present]     # as in the paper's Fig. 3
    fig, ax = plt.subplots(figsize=(2.2 * len(order) + 1.0, 4.8))
    violin_panel(ax, [wide[sc] for sc in order], [sc.capitalize() for sc in order],
                 [SCALE_COLORS[sc] for sc in order], skill_label(), 'Modeling scale', floor=Y_FLOOR)
    ax.set_title(f'{target.capitalize()} target, {inputs}, ensemble; the same {len(wide)} counties at every scale',
                 fontsize=9.5, loc='left', color=MUTED)
    save(fig, f"scales_{target}_{inputs.replace('+', '')}")
    rows = [{'from': a, 'to': b, **paired_test(wide[a], wide[b])}
            for i, a in enumerate(present) for b in present[i + 1:]]
    t = pd.DataFrame(rows)
    t['p_holm'] = holm(t['p'].fillna(1))
    t.to_csv(os.path.join(STATS_DIR, f"scales_tests_{target}_{inputs.replace('+', '')}.csv"), index=False)
    print(t.round(4).to_string(index=False))


def monthly_skill(target, inputs):
    """County x month table of the ensemble's skill over climatology."""
    preds = load_predictions(target, inputs)
    if not preds:
        return None
    sets = ['test', 'holdout'] if POOL_TEST_AND_HOLDOUT_MONTHLY else [EVAL_SET]
    rows = {}
    for fips, d in preds.items():
        d = d[d['set'].isin(sets)]
        rows[fips] = {m: mse_skill(g['y_true'], g['ensemble'], g['climatology'])
                      for m, g in d.groupby(d['datetime'].dt.month)}
    return pd.DataFrame(rows).T.reindex(columns=range(1, 13))


def monthly(eco, target, inputs):
    sk = monthly_skill(target, inputs)
    if sk is None:
        print(f'  monthly_{target}: no local {inputs} predictions yet - skipped')
        return
    sets = ['test', 'holdout'] if POOL_TEST_AND_HOLDOUT_MONTHLY else [EVAL_SET]
    sk.to_csv(os.path.join(OUT_DIR, f"monthly_{target}_{inputs.replace('+', '')}.csv"))
    meta = eco.reindex(sk.index)
    order = meta.assign(L1f=meta['L1'].astype(float)).sort_values(['L1f', 'l2_sort']).index
    sk, meta = sk.loc[order], meta.loc[order]

    n = len(sk)
    fig = plt.figure(figsize=(6.2, 1.6 + 0.075 * n))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, max(3, 0.075 * n)], width_ratios=[1, 0.03],
                          hspace=0.06, wspace=0.03)
    top, ax, cax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    im = ax.imshow(sk.clip(-1, 1).values, aspect='auto', cmap=DIVERGING, norm=norm, interpolation='nearest')
    ax.set_xticks(range(12), ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
    ax.set_yticks([])
    # Level I blocks: a coloured bar on the left and a white line between blocks
    start = 0
    for l1, block in meta.groupby('L1', sort=False):
        k = len(block)
        ax.add_patch(plt.Rectangle((-1.15, start - 0.5), 0.5, k, color=block['color'].iloc[0], clip_on=False))
        ax.text(-1.3, start + k / 2 - 0.5, block['L1NAME'].iloc[0], ha='right', va='center', fontsize=7)
        if start:
            ax.axhline(start - 0.5, color='white', lw=1.5)
        start += k
    ax.set_xlim(-0.5, 11.5)
    fig.colorbar(im, cax=cax, label='Skill over climatology')
    # Top panel: median across counties per level I group
    for l1, block in meta.groupby('L1', sort=False):
        if len(block) >= 3:
            top.plot(range(12), sk.loc[block.index].median().values, color=block['color'].iloc[0], lw=1.5)
    top.plot(range(12), sk.median().values, color=INK, lw=2.2, label='All counties (median)')
    top.axhline(0, color=MUTED, lw=0.8)
    top.set_xlim(-0.5, 11.5)
    top.set_xticks([])
    top.set_ylabel('Median', fontsize=8)
    top.legend(frameon=False, fontsize=7, loc='upper left')
    top.set_title(f'{target} target, {inputs} ensemble, {"2021-2022" if len(sets) == 2 else EVAL_SET}; '
                  f'cells outside [-1, 1] are clipped', fontsize=9, loc='left')
    save(fig, f"monthly_{target}_{inputs.replace('+', '')}")


def uplift_map(summary, eco, target, a='H', b='H+M'):
    s = summary[(summary['target'] == target) & (summary['scale'] == 'local')]
    col = f'ensemble_{EVAL_SET}_ss_clim'
    wide = s.pivot_table(index='FIPS', columns='inputs', values=col)
    if a not in wide or b not in wide:
        print(f'  uplift_map_{target}: needs both {a} and {b} runs - skipped')
        return
    up = (wide[b] - wide[a]).dropna()
    pts = eco.loc[up.index]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    try:
        import geopandas as gpd
        st = gpd.read_file(STATES_SHP)
        st = st[~st['STUSPS'].isin(['AK', 'HI', 'PR', 'VI', 'GU', 'MP', 'AS'])].to_crs('EPSG:4326')
        st.boundary.plot(ax=ax, color='#9a9a9a', lw=0.4)
    except Exception as e:
        print(f'  (no state outlines: {e})')
    lim = max(0.05, np.nanquantile(np.abs(up), 0.95))
    sc = ax.scatter(pts['longitude'], pts['latitude'], c=up.values, cmap=DIVERGING,
                    norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), s=34, edgecolors=INK, linewidths=0.4,
                    zorder=3)
    fig.colorbar(sc, ax=ax, shrink=0.7, label=f'Change in skill over climatology,\n{a} → {b}')
    ax.set_xlim(-126, -66)
    ax.set_ylim(23, 51)
    ax.set_axis_off()
    ax.set_title(f'What weather adds: {target} target, {EVAL_SET}; median {up.median():+.3f}, '
                 f'{(up > 0).mean():.0%} of counties improve', fontsize=9, loc='left')
    save(fig, f'uplift_map_{target}')


def examples(summary, target):
    """Holdout time series for a few counties: one row per county, one column per target in EXAMPLE_TARGETS
    (e.g. raw, seasonal, residual). Counties are picked on `target` (see EXAMPLE_FIPS)."""
    targets = [target] + [t for t in EXAMPLE_TARGETS if t != target]
    runs = {t: {i: p for i in EXAMPLE_INPUTS if (p := load_predictions(t, i))} for t in targets}
    runs = {t: r for t, r in runs.items() if r}
    if target not in runs:
        print(f'  examples: no {target} predictions yet - skipped')
        return
    first = next(iter(runs[target]))
    fips = EXAMPLE_FIPS
    if fips is None:                                    # counties at the 90th, 50th and 10th percentile of skill
        s = summary[(summary['target'] == target) & (summary['scale'] == 'local') & (summary['inputs'] == first)]
        s = s.dropna(subset=[f'ensemble_{EVAL_SET}_ss_clim']).sort_values(f'ensemble_{EVAL_SET}_ss_clim')
        fips = [int(s.iloc[int(q * (len(s) - 1))]['FIPS']) for q in (0.9, 0.5, 0.1)] if len(s) else []
    fips = [f for f in dict.fromkeys(fips) if f in runs[target][first]]     # no county twice
    if not fips:
        print('  examples: none of the counties have predictions - skipped')
        return
    cols = list(runs)
    colors = dict(zip(EXAMPLE_INPUTS, ['#0072B2', '#D55E00', '#009E73']))   # same colour per input set in every column
    fig, axes = plt.subplots(len(fips), len(cols), figsize=(4.3 * len(cols) + 0.6, 1.9 * len(fips)),
                             sharex=True, squeeze=False)
    for j, t in enumerate(cols):
        for i, f in enumerate(fips):
            ax = axes[i, j]
            parts = []
            drawn_obs = False
            for inp, p in runs[t].items():
                c = colors.get(inp, MUTED)
                if f not in p:
                    continue
                q = p[f][p[f]['set'] == EVAL_SET]
                if not drawn_obs:
                    ax.plot(q['datetime'], q['y_true'], color='#9a9a9a', lw=1.2, label='Observed')
                    ax.plot(q['datetime'], q['climatology'], color=INK, lw=1, ls=(0, (4, 2)), label='Climatology')
                    drawn_obs = True
                ax.plot(q['datetime'], q['ensemble'], color=c, lw=1.1, label=f'Ensemble, {inp}')
                qcols = sorted((c_ for c_ in q.columns if c_.startswith('ensemble_q')), key=qvalue)
                if len(qcols) >= 2:                  # quantile runs: shade the outer interval
                    lo, hi = qcols[0], qcols[-1]
                    ax.fill_between(q['datetime'], q[lo], q[hi], color=c, alpha=0.15, lw=0,
                                    label=f'{(qvalue(hi) - qvalue(lo)) * 100:.0f}% interval, {inp}')
                parts.append(f"{inp} {mse_skill(q['y_true'], q['ensemble'], q['climatology']):.2f}")
            # Raw column: seasonal + residual ensembles recombined (trend held at its last training-day value)
            if t == 'raw' and EXAMPLE_SHOW_RECOMBINED and 'seasonal' in runs and 'residual' in runs:
                inp = first
                if f in runs['seasonal'].get(inp, {}) and f in runs['residual'].get(inp, {}) and f in runs['raw'].get(inp, {}):
                    r, se, re_ = (runs[k][inp][f].set_index('datetime') for k in ('raw', 'seasonal', 'residual'))
                    trend = (r['y_true'] - se['y_true'] - re_['y_true'])
                    last = trend[r['set'] == 'train'].dropna()
                    rec = se['ensemble'] + re_['ensemble'] + (last.iloc[-1] if len(last) else 0.0)
                    m = r['set'] == EVAL_SET
                    ax.plot(rec[m].index, rec[m].values, color='#CC79A7', lw=1.1, ls=(0, (1, 1)),
                            label=f'Seasonal + residual, {inp}')
                    parts.append(f"recombined {mse_skill(r.loc[m, 'y_true'], rec[m], r.loc[m, 'climatology']):.2f}")
            ax.text(0.01, 0.97, 'skill: ' + ', '.join(parts), transform=ax.transAxes, fontsize=7, va='top',
                    bbox={'boxstyle': 'round,pad=0.15', 'fc': 'white', 'ec': 'none', 'alpha': 0.8})
            ax.yaxis.grid(True, color=GRID, lw=0.6)
            ax.tick_params(axis='x', labelrotation=0, labelsize=7)
            if i == 0:
                ax.set_title(t.capitalize(), fontsize=9.5, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'FIPS {f}', fontsize=8.5)
    handles, labels = {}, {}
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), frameon=False, fontsize=7.5, ncol=5, loc='upper center',
               bbox_to_anchor=(0.5, 1.0 + 0.12 / len(fips)))
    fig.supxlabel(f'{"2022" if EVAL_SET == "holdout" else "2021"} (skill = over climatology)', fontsize=9)
    fig.tight_layout()
    save(fig, 'examples_' + '_'.join(cols))


def spikes(target):
    """Hit rate (share of high-allergy days that were predicted high) and false-alarm ratio (share of
    predicted high days that were not high), per county, then the median. A high day is above the
    county's SPIKE_QUANTILE of its training-year values."""
    rows = []
    for inputs in EXAMPLE_INPUTS:
        for fips, d in load_predictions(target, inputs).items():
            thr = d.loc[d['set'] == 'train', 'y_true'].quantile(SPIKE_QUANTILE)
            e = d[d['set'] == EVAL_SET]
            obs = e['y_true'] > thr
            refs = ['ensemble'] + (['climatology', 'persistence_lag1', 'persistence_lag7'] if inputs == EXAMPLE_INPUTS[0] else [])
            for name in refs:
                pr = e[name] > thr
                hits, misses, fa = (obs & pr).sum(), (obs & ~pr).sum(), (~obs & pr).sum()
                rows.append({'FIPS': fips, 'forecast': f'ensemble {inputs}' if name == 'ensemble' else name,
                             'high_days': int(obs.sum()),
                             'hit_rate': hits / (hits + misses) if hits + misses else np.nan,
                             'false_alarm_ratio': fa / (hits + fa) if hits + fa else np.nan})
    if not rows:
        print(f'  spikes_{target}: no predictions yet - skipped')
        return None
    per_county = pd.DataFrame(rows)
    per_county.to_csv(os.path.join(STATS_DIR, f'spikes_{target}_per_county.csv'), index=False)
    t = per_county.groupby('forecast').agg(counties=('FIPS', 'nunique'), median_high_days=('high_days', 'median'),
                                           hit_rate=('hit_rate', 'median'),
                                           false_alarm_ratio=('false_alarm_ratio', 'median'))
    t.to_csv(os.path.join(STATS_DIR, f'spikes_{target}.csv'))
    print(f'  saved spikes_{target}.csv (high day = above the {SPIKE_QUANTILE:.0%} quantile of training days)')
    print(t.round(3).to_string())
    return t



# =============================================================================
# Statistics
# =============================================================================
REPORT = []          # (title, note, table) collected for stats_report.md
METRICS = ['ss_clim', 'ss_pers1', 'ss_pers7', 'r2', 'rmse', 'mae', 'pearson']
ALL_FORECASTS = ['ensemble'] + KNOWN_MODELS + ['climatology', 'persistence_lag1', 'persistence_lag7']


def report(title, table, note='', csv=None, index=False):
    if table is None or len(table) == 0:
        print(f'  {title}: nothing to report yet - skipped')
        return
    if csv:
        table.to_csv(os.path.join(STATS_DIR, csv), index=index)
    REPORT.append((title, note, table, index))
    print(f'\n{title}' + (f'  [{csv}]' if csv else ''))
    if note:
        print(note)
    print(table.to_string(index=index, float_format=lambda v: f'{v:.3f}'))


def med_iqr(x):
    x = pd.Series(x).dropna()
    if not len(x):
        return ''
    return f'{x.median():.3f} [{x.quantile(0.25):.3f}, {x.quantile(0.75):.3f}]'


def performance_all(summary):
    """Long table: every forecast x metric x set x run -> median, quartiles, mean, share > 0, n."""
    rows = []
    for (target, scale, inputs), g in summary.groupby(['target', 'scale', 'inputs']):
        for name in ALL_FORECASTS:
            for set_name in ['test', 'holdout']:
                for m in METRICS:
                    col = f'{name}_{set_name}_{m}'
                    if col not in g:
                        continue
                    x = g[col].dropna()
                    if not len(x):
                        continue
                    rows.append({'target': target, 'scale': scale, 'inputs': inputs, 'forecast': name,
                                 'set': set_name, 'metric': m, 'n': len(x), 'median': x.median(),
                                 'q25': x.quantile(0.25), 'q75': x.quantile(0.75), 'mean': x.mean(),
                                 'share_above_0': (x > 0).mean() if m.startswith(('ss', 'r2')) else np.nan})
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(os.path.join(STATS_DIR, 'performance_all.csv'), index=False)
        print(f'\n  saved performance_all.csv ({len(t)} rows: every forecast, metric, set and run)')
    return t


def headline(summary):
    """The ensemble per target x scale x input set, on EVAL_SET: what goes in the Results text."""
    rows = []
    for (target, scale, inputs), g in summary.groupby(['target', 'scale', 'inputs']):
        c = lambda m: g.get(f'ensemble_{EVAL_SET}_{m}', pd.Series(dtype=float)).dropna()
        rows.append({'target': target, 'scale': scale, 'inputs': inputs, 'n': g['FIPS'].nunique(),
                     'skill_clim median [IQR]': med_iqr(c('ss_clim')),
                     'skill_clim > 0 (%)': 100 * (c('ss_clim') > 0).mean(),
                     'skill_pers7 median [IQR]': med_iqr(c('ss_pers7')),
                     'skill_pers7 > 0 (%)': 100 * (c('ss_pers7') > 0).mean(),
                     'skill_pers1 median': c('ss_pers1').median(),
                     'R2 mean': c('r2').mean(), 'R2 median': c('r2').median(),
                     'RMSE median': c('rmse').median(), 'MAE median': c('mae').median(),
                     'RMSE x1e3 median': 1e3 * c('rmse').median(), 'MAE x1e3 median': 1e3 * c('mae').median(),
                     'Pearson r median': c('pearson').median()})
    t = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(LADDER)}
    t = t.sort_values(['target', 'scale', 'inputs'], key=lambda s: s.map(order) if s.name == 'inputs' else s)
    report(f'Headline: ensemble, {EVAL_SET}', t, 'Skill = 1 - MSE/MSE_reference. RMSE and MAE are in the units '
           'of each target. The persistence skills are of the ensemble relative to persistence.',
           'headline.csv')


def references(summary):
    """Climatology and persistence on their own; they are the same in every run of a target, so one county row each."""
    rows = []
    for target, g in summary[summary['scale'] == 'local'].groupby('target'):
        g = g.drop_duplicates('FIPS')
        for name in ['climatology', 'persistence_lag1', 'persistence_lag7']:
            c = lambda m: g.get(f'{name}_{EVAL_SET}_{m}', pd.Series(dtype=float)).dropna()
            rows.append({'target': target, 'forecast': name, 'n': len(c('r2')), 'R2 mean': c('r2').mean(),
                         'R2 median': c('r2').median(), 'RMSE median': c('rmse').median(),
                         'MAE median': c('mae').median(),
                         'RMSE x1e3 median': 1e3 * c('rmse').median(), 'MAE x1e3 median': 1e3 * c('mae').median(),
                         'skill_clim median [IQR]': med_iqr(c('ss_clim')) if name != 'climatology' else '0 (reference)',
                         'skill_clim > 0 (%)': 100 * (c('ss_clim') > 0).mean() if name != 'climatology' else np.nan})
    report(f'Reference forecasts on their own, {EVAL_SET}', pd.DataFrame(rows),
           'Persistence lag 1 shares 6 of 7 days with the 7-day trailing target; lag 7 shares none.',
           'references.csv')


def ensemble_vs_models(summary, target, inputs):
    g = summary[(summary['target'] == target) & (summary['scale'] == 'local') & (summary['inputs'] == inputs)]
    if g.empty:
        return
    rows = []
    for m in KNOWN_MODELS:
        col = f'{m}_{EVAL_SET}_ss_clim'
        if col not in g or g[col].isna().all():
            continue
        rows.append({'model': m, 'skill_clim median [IQR]': med_iqr(g[col]), 'R2 mean': g[f'{m}_{EVAL_SET}_r2'].mean(),
                     **{f'ens - model {k}': v for k, v in
                        paired_test(g.set_index('FIPS')[col], g.set_index('FIPS')[f'ensemble_{EVAL_SET}_ss_clim']).items()
                        if k in ('median_diff', 'share_positive', 'p')}})
    if not rows:
        return
    t = pd.DataFrame(rows)
    t['p_holm'] = holm(t['ens - model p'].fillna(1))
    t = pd.concat([pd.DataFrame([{'model': 'ensemble',
                                  'skill_clim median [IQR]': med_iqr(g[f'ensemble_{EVAL_SET}_ss_clim']),
                                  'R2 mean': g[f'ensemble_{EVAL_SET}_r2'].mean()}]), t], ignore_index=True)
    report(f'Ensemble vs single models: {target}, {inputs}, local, {EVAL_SET}', t,
           'Paired by county (Wilcoxon signed-rank), Holm-corrected across models.',
           f"ensemble_vs_models_{target}_{inputs.replace('+', '')}.csv")


def ensemble_weights():
    """Mean ensemble weight per model in every local run: the rebuilt weights where the ensemble was rebuilt,
    otherwise those stored in the per-county summary files."""
    base = os.path.join(RESULTS_DIR, 'outputs_forward')
    rows = []
    for name in sorted(os.listdir(base)):
        folder = os.path.join(base, name, 'fips_results')
        if not (name.endswith(f'_forward{SUFFIX}') and os.path.isdir(folder)) or '_regional_' in name or '_national_' in name:
            continue
        with open(os.path.join(base, name, 'run_metadata.json')) as fh:
            meta = json.load(fh)
        key_of = {'Intensity': 'raw', 'Intensity_seasonal': 'seasonal', 'Intensity_residual': 'residual'}
        key = (key_of.get(meta['target'], meta['target']), meta['input_set'], 'local', SUFFIX)
        if key in WEIGHTS:
            w = [v for f, v in WEIGHTS[key].items() if keep_county(f)]
        else:
            w = []
            for f in os.listdir(folder):
                if f.endswith('_summary.json') and keep_county(int(f.split('_')[0])):
                    with open(os.path.join(folder, f)) as fh:
                        w.append(json.load(fh).get('weights', {}))
        if w:
            rows.append({'run': name.replace(f'_forward{SUFFIX}', ''), **pd.DataFrame(w).mean().round(3).to_dict()})
    report('Mean ensemble weight per model (local runs; weights from the 2021 test year)', pd.DataFrame(rows),
           csv='ensemble_weights.csv')


def decomposed_vs_direct(inputs):
    """Seasonal + residual ensembles recombined, against the raw ensemble, all scored on the raw series.
    Two versions of the trend: the observed trend added back (as in the original Online Resource 3; it
    uses information from the scored days), and the trend frozen at its last training-day value."""
    raw, sea, res = (load_predictions(t, inputs) for t in ('raw', 'seasonal', 'residual'))
    if not (raw and sea and res):
        print(f'  decomposed_vs_direct: needs raw, seasonal and residual {inputs} runs - skipped')
        return
    rows = []
    for f in sorted(set(raw) & set(sea) & set(res)):
        m = raw[f][['datetime', 'set', 'y_true', 'ensemble', 'climatology']].rename(
            columns={'y_true': 'y', 'ensemble': 'direct', 'climatology': 'clim'})
        m = m.merge(sea[f][['datetime', 'y_true', 'ensemble']].rename(columns={'y_true': 'y_sea', 'ensemble': 'p_sea'}), on='datetime')
        m = m.merge(res[f][['datetime', 'y_true', 'ensemble']].rename(columns={'y_true': 'y_res', 'ensemble': 'p_res'}), on='datetime')
        m['trend'] = m['y'] - m['y_sea'] - m['y_res']                  # 0 if raw = seasonal + residual
        last = m.loc[m['set'] == 'train', 'trend'].dropna()
        frozen = last.iloc[-1] if len(last) else 0.0
        m['recomb_obs_trend'] = m['p_sea'] + m['p_res'] + m['trend']
        m['recomb_frozen_trend'] = m['p_sea'] + m['p_res'] + frozen
        e = m[m['set'] == EVAL_SET]
        r = {'FIPS': f}
        for k in ['direct', 'recomb_obs_trend', 'recomb_frozen_trend']:
            r[f'{k}_ss_clim'] = mse_skill(e['y'], e[k], e['clim'])
            ok = e[['y', k]].dropna()
            r[f'{k}_r2'] = 1 - ((ok['y'] - ok[k]) ** 2).sum() / ((ok['y'] - ok['y'].mean()) ** 2).sum() if len(ok) > 2 else np.nan
            r[f'{k}_rmse'] = float(np.sqrt(np.mean((ok['y'] - ok[k]) ** 2))) if len(ok) > 2 else np.nan
            r[f'{k}_mae'] = float(np.mean(np.abs(ok['y'] - ok[k]))) if len(ok) > 2 else np.nan
        r['trend_sd_eval'] = e['trend'].std()
        rows.append(r)
    per = pd.DataFrame(rows).set_index('FIPS')
    per.to_csv(os.path.join(STATS_DIR, f"decomposed_vs_direct_per_county_{inputs.replace('+', '')}.csv"))
    # Figure (replaces Online Resource 3): both forecasts scored on the raw series, trend frozen at the end of
    # training, so the two violins are directly comparable
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    violin_panel(ax, [per['direct_ss_clim'], per['recomb_frozen_trend_ss_clim']],
                 ['Raw model\n(direct)', 'Combined\n(pred. seasonal + pred. residual\n+ trend at end of training)'],
                 ['#4C72B0', '#CC79A7'], skill_label(), 'Time series modeling approach', floor=Y_FLOOR)
    ax.set_title(f'{inputs}, ensemble, local models; both scored on raw allergy intensity (n = {len(per)})',
                 fontsize=9.5, loc='left', color=MUTED)
    save(fig, f"decomposed_vs_direct_{inputs.replace('+', '')}")
    out = []
    for k in ['direct', 'recomb_obs_trend', 'recomb_frozen_trend']:
        row = {'forecast': k, 'n': per[f'{k}_r2'].notna().sum(), 'R2 mean': per[f'{k}_r2'].mean(),
               'RMSE x1e3 median': 1e3 * per[f'{k}_rmse'].median(), 'MAE x1e3 median': 1e3 * per[f'{k}_mae'].median(),
               'R2 median': per[f'{k}_r2'].median(), 'skill_clim median [IQR]': med_iqr(per[f'{k}_ss_clim'])}
        if k != 'direct':
            row.update({f'minus direct, R2: {a}': b for a, b in paired_test(per['direct_r2'], per[f'{k}_r2']).items()
                        if a in ('median_diff', 'share_positive', 'W', 'p')})
        out.append(row)
    members = {t: next((r['ensemble_models'] for r in MEMBERS if r['target'] == t and r['inputs'] == inputs
                        and r['scale'] == 'local' and r['suffix'] == SUFFIX), '?') for t in ('raw', 'seasonal', 'residual')}
    note = (f'All scored on the raw series ({EVAL_SET}). Models: direct = {members["raw"]}; seasonal = '
            f'{members["seasonal"]}; residual = {members["residual"]}. Trend = raw - seasonal - residual; its median '
            f'SD in the scored year is {per["trend_sd_eval"].median():.4f} (0 means the components add up to raw '
            'without a trend).')
    report(f'Decomposed (seasonal + residual) vs direct (raw), {inputs}', pd.DataFrame(out), note,
           f"decomposed_vs_direct_{inputs.replace('+', '')}.csv")


def scales_stats(summary, target, inputs):
    g = summary[(summary['target'] == target) & (summary['inputs'] == inputs)]
    present = [sc for sc in ['local', 'regional', 'national'] if sc in set(g['scale'])]
    if len(present) < 2:
        return
    rows = []
    for sc in present:
        x = g[g['scale'] == sc]
        rows.append({'scale': sc, 'n': x['FIPS'].nunique(),
                     'skill_clim median [IQR]': med_iqr(x[f'ensemble_{EVAL_SET}_ss_clim']),
                     'R2 mean': x[f'ensemble_{EVAL_SET}_r2'].mean(), 'R2 median': x[f'ensemble_{EVAL_SET}_r2'].median()})
    report(f'Scales: {target}, {inputs}, {EVAL_SET}', pd.DataFrame(rows),
           f"Paired tests are in scales_tests_{target}_{inputs.replace('+', '')}.csv (written with the scales figure).",
           f"scales_{target}_{inputs.replace('+', '')}.csv")


def ecoregion_stats(summary, eco, target):
    g = summary[(summary['target'] == target) & (summary['scale'] == 'local')]
    wide = g.pivot_table(index='FIPS', columns='inputs', values=f'ensemble_{EVAL_SET}_ss_clim')
    if wide.empty:
        return
    d = eco.reindex(wide.index)[['L1NAME', 'NA_L2CODE', 'NA_L2NAME']].join(wide)
    for a, b in [('H', 'H+M'), ('H+M', 'H+M+X'), ('H+L', 'H+L+M')]:
        if a in d and b in d:
            d[f'uplift {a} -> {b}'] = d[b] - d[a]
    value_cols = [c for c in LADDER if c in d] + [c for c in d.columns if c.startswith('uplift')]
    for level, keys in [('L1', ['L1NAME']), ('L2', ['L1NAME', 'NA_L2CODE', 'NA_L2NAME'])]:
        t = d.groupby(keys)[value_cols].median()
        t.insert(0, 'n', d.groupby(keys).size())
        report(f'By level {level[-1]} ecoregion: {target}, median skill over climatology ({EVAL_SET})',
               t.reset_index(), csv=f'ecoregions_{level}_{target}.csv')


def monthly_stats(eco, target, inputs):
    sk = monthly_skill(target, inputs)
    if sk is None:
        return
    names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    t = pd.DataFrame({'month': names, 'n': sk.notna().sum().values, 'median': sk.median().values,
                      'q25': sk.quantile(0.25).values, 'q75': sk.quantile(0.75).values,
                      'share_above_0': (sk > 0).mean().values})
    report(f'Skill over climatology by month: {target}, {inputs} ensemble', t,
           f'Best month: {names[int(np.nanargmax(t["median"]))]}; worst: {names[int(np.nanargmin(t["median"]))]}.',
           f"monthly_summary_{target}_{inputs.replace('+', '')}.csv")
    by_l1 = sk.join(eco['L1NAME']).groupby('L1NAME').median()
    by_l1.columns = names
    by_l1.insert(0, 'n', sk.join(eco['L1NAME']).groupby('L1NAME').size())
    report(f'Skill over climatology by month and level I ecoregion (medians): {target}, {inputs}',
           by_l1.reset_index(), csv=f"monthly_by_L1_{target}_{inputs.replace('+', '')}.csv")


def ensemble_members():
    t = pd.DataFrame(MEMBERS)
    report('Models in each ensemble (ENSEMBLE_MODELS)', t,
           'rebuilt_here = the ensemble was rebuilt from the stored model columns for this choice of models; '
           f'pilot counties: {PILOT_RULE} ({len(PILOT)} in the pilot file).', 'ensemble_members.csv')



# =============================================================================
# Pollen comparison
# =============================================================================
def load_pollen_summary():
    path = os.path.join(RESULTS_DIR, 'outputs_forward', f'all_runs_summary{POLLEN_SUFFIX}.csv')
    # The pollen comparison is a separate analysis: the pilot rule does not apply (even if a pollen county is a pilot)
    return apply_ensemble_choice(pd.read_csv(path), POLLEN_SUFFIX) if os.path.exists(path) else None


def _pollen_preds(target, inputs):
    """Per-county predictions of a pollen run, with the ensemble chosen by ENSEMBLE_MODELS. The pilot rule does
    NOT apply: the pollen comparison is a separate analysis on its own counties."""
    key = (target, inputs, 'local', POLLEN_SUFFIX)
    if key in REBUILT:
        return dict(REBUILT[key])
    folder = os.path.join(run_folder(target, inputs, 'local', POLLEN_SUFFIX), 'fips_results')
    if not os.path.isdir(folder):
        return {}
    return {int(f.split('_')[0]): pd.read_csv(os.path.join(folder, f), parse_dates=['datetime'])
            for f in os.listdir(folder) if f.endswith('_predictions.csv')}


def pollen_combined(inputs, eval_set):
    """Combined forecast for one pollen input set: seasonal ensemble + residual ensemble (ENSEMBLE_MODELS, i.e.
    LightGBM seasonal + CatBoost residual) + trend held at its last training-day value, scored on observed raw
    intensity on the pollen days only (the raw run's 'scored' rows) of `eval_set`, exactly as the direct model is.
    Returns a DataFrame per county: ss_clim, r2, rmse, mae; empty if the seasonal/residual pollen runs don't exist."""
    raw, sea, res = (_pollen_preds(t, inputs) for t in ('raw', 'seasonal', 'residual'))
    rows = {}
    keep = set(raw) & set(sea) & set(res)
    if POLLEN_FIPS is not None:
        keep &= {int(f) for f in POLLEN_FIPS}
    for f in sorted(keep):
        m = raw[f][['datetime', 'set', 'y_true', 'climatology'] + (['scored'] if 'scored' in raw[f] else [])]
        m = m.merge(sea[f][['datetime', 'y_true', 'ensemble']].rename(columns={'y_true': 'y_sea', 'ensemble': 'p_sea'}),
                    on='datetime')
        m = m.merge(res[f][['datetime', 'y_true', 'ensemble']].rename(columns={'y_true': 'y_res', 'ensemble': 'p_res'}),
                    on='datetime')
        last = (m['y_true'] - m['y_sea'] - m['y_res'])[m['set'] == 'train'].dropna()
        m['comb'] = m['p_sea'] + m['p_res'] + (last.iloc[-1] if len(last) else 0.0)
        e = m[m['set'] == eval_set]
        if 'scored' in e:
            e = e[e['scored'].astype(bool)]
        rows[f] = {'ss_clim': mse_skill(e['y_true'], e['comb'], e['climatology']),
                   **{k: v for k, v in _metrics(e['y_true'], e['comb']).items() if k in ('r2', 'rmse', 'mae')}}
    return pd.DataFrame(rows).T


POLLEN_YEARS = [('test', '2021'), ('holdout', '2022')]   # the pollen comparison always reports both years


def pollen_ladder(ps):
    """Pollen comparison, both years (2021 test, 2022 holdout) whatever EVAL_SET is: one panel per year with skill
    over climatology for each pollen input set, direct (raw ensemble) and, when the seasonal and residual pollen runs
    exist, combined (LightGBM seasonal + CatBoost residual + frozen trend); all on the same counties and days. Tables
    have a 'year' column. The pilot rule does not apply to the pollen counties."""
    if ps is None:
        print('  fig4_pollen_ladder: no pollen runs yet - skipped')
        return
    s = ps[(ps['target'] == MAIN_TARGET) & (ps['scale'] == 'local')]
    if POLLEN_FIPS is not None:
        s = s[s['FIPS'].isin([int(f) for f in POLLEN_FIPS])]
    present = [i for i in POLLEN_LADDER if i in set(s['inputs'])]
    per_year = {}
    for es, yr in POLLEN_YEARS:
        wide = s.pivot_table(index='FIPS', columns='inputs', values=f'ensemble_{es}_ss_clim')[present]
        comb = {i: pollen_combined(i, es) for i in present}
        per_year[yr] = (es, wide, {i: c for i, c in comb.items() if len(c)})
    if not any(c for _, _, c in per_year.values()):
        print('  (no seasonal/residual pollen runs: combined forecast left out of the pollen comparison)')

    n_v = len(present) * (2 if any(c for _, _, c in per_year.values()) else 1)
    fig, axes = plt.subplots(1, len(POLLEN_YEARS), figsize=(2 * (1.45 * n_v + 0.8), 4.8), sharey=True)
    for ax, (yr, (es, wide, comb)) in zip(np.atleast_1d(axes), per_year.items()):
        data, labels, colors = [], [], []
        for i in present:
            data.append(wide[i]); labels.append(f'Direct\n{i}'); colors.append(INPUT_COLORS.get(i, MUTED))
            if i in comb:
                data.append(comb[i]['ss_clim']); labels.append(f'Combined\n{i}'); colors.append('#CC79A7')
        violin_panel(ax, data, labels, colors, f'Skill over climatology ({yr})', 'Forecast and model inputs',
                     floor=Y_FLOOR)
        ax.set_title(f'{yr} ({es}); n = {len(wide)} counties with pollen data, same days for every forecast',
                     fontsize=9.5, loc='left', color=MUTED)
    fig.tight_layout()
    save(fig, 'fig4_pollen_ladder')

    rows, head = [], []
    for yr, (es, wide, comb) in per_year.items():
        for a, b in POLLEN_PAIRS:
            if a in wide and b in wide:
                rows.append({'year': yr, 'forecast': 'direct', 'from': a, 'to': b, **paired_test(wide[a], wide[b])})
            if a in comb and b in comb:
                rows.append({'year': yr, 'forecast': 'combined', 'from': a, 'to': b,
                             **paired_test(comb[a]['ss_clim'], comb[b]['ss_clim'])})
        for i in comb:                              # combined minus direct, same input set
            rows.append({'year': yr, 'forecast': 'combined - direct', 'from': i, 'to': i,
                         **paired_test(wide[i], comb[i]['ss_clim'])})
        for inp in present:
            g = s[s['inputs'] == inp]
            c = lambda m: g[f'ensemble_{es}_{m}'].dropna()
            head.append({'year': yr, 'forecast': 'direct', 'inputs': inp, 'n': len(c('ss_clim')),
                         'skill_clim median [IQR]': med_iqr(c('ss_clim')),
                         'skill_clim > 0 (%)': 100 * (c('ss_clim') > 0).mean(),
                         'skill_pers7 median': c('ss_pers7').median(), 'R2 median': c('r2').median(),
                         'RMSE x1e3 median': 1e3 * c('rmse').median(), 'MAE x1e3 median': 1e3 * c('mae').median()})
            if inp in comb:
                k = comb[inp]
                head.append({'year': yr, 'forecast': 'combined', 'inputs': inp, 'n': k['ss_clim'].notna().sum(),
                             'skill_clim median [IQR]': med_iqr(k['ss_clim']),
                             'skill_clim > 0 (%)': 100 * (k['ss_clim'] > 0).mean(), 'skill_pers7 median': np.nan,
                             'R2 median': k['r2'].median(), 'RMSE x1e3 median': 1e3 * k['rmse'].median(),
                             'MAE x1e3 median': 1e3 * k['mae'].median()})
    if rows:
        t = pd.DataFrame(rows)
        t['p_holm'] = np.nan
        for yr in t['year'].unique():               # Holm within each year
            m = t['year'] == yr
            t.loc[m, 'p_holm'] = holm(t.loc[m, 'p'].fillna(1))
        report('Pollen comparison: paired differences in skill over climatology, 2021 and 2022', t,
               'Wilcoxon signed-rank, Holm-corrected within each year; all on the same counties and days. With ~10 '
               'counties the smallest attainable p is ~0.002.', 'pollen_tests.csv')
    report('Pollen comparison: direct (raw ensemble) and combined (LightGBM seasonal + CatBoost residual), '
           '2021 and 2022', pd.DataFrame(head), csv='pollen_headline.csv')


def _clim_anomaly(series, train_mask):
    """Anomaly from a day-of-year climatology of the training days, smoothed over CLIM_SMOOTH_DAYS (circular)."""
    doy = np.minimum(series.index.dayofyear, 365)
    tab = series[train_mask].groupby(doy[train_mask]).mean().reindex(range(1, 366))
    half = CLIM_SMOOTH_DAYS // 2
    wrapped = pd.concat([tab.iloc[-half:], tab, tab.iloc[:half]])
    tab = wrapped.rolling(CLIM_SMOOTH_DAYS, center=True, min_periods=1).mean().iloc[half:half + 365]
    return series - pd.Series(doy, index=series.index).map(tab).values


def pollen_anomalies():
    """Correlation of the intensity anomaly with the pollen anomaly (daily and 7-day trailing), pollen leading
    by 0..ANOMALY_MAX_LAG days. The lag is chosen on the training years and scored on the test and holdout."""
    used = None
    base = os.path.join(RESULTS_DIR, 'outputs_forward')
    for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        cp = os.path.join(base, name, 'pollen_coverage.csv')
        if name.endswith(f'_forward{POLLEN_SUFFIX}') and os.path.exists(cp):
            cov = pd.read_csv(cp, index_col=0)
            used = list(cov.index[cov['used']])
            if POLLEN_FIPS is not None:
                used = [f for f in used if int(f) in {int(x) for x in POLLEN_FIPS}]
            break
    if used is None:
        print('  pollen anomalies: no pollen run (pollen_coverage.csv) yet - skipped')
        return
    path = POLLEN_FILE if os.path.isabs(POLLEN_FILE) or os.path.exists(POLLEN_FILE) else os.path.join(RNR_DIR, POLLEN_FILE)
    pol = pd.read_csv(path, parse_dates=['datetime'])
    col = POLLEN_COLUMN or [c for c in pol.columns if c not in ('datetime', 'FIPS')][0]
    raw = pd.read_csv(os.path.join(RNR_DIR, 'final_modeling_df_RAW_RnR.csv'), usecols=['datetime', 'FIPS', 'Intensity'],
                      parse_dates=['datetime'])
    rows, curves = [], []
    for f in used:
        y = raw[raw['FIPS'] == f].set_index('datetime')['Intensity'].sort_index()
        y = y.reindex(pd.date_range(y.index.min(), y.index.max(), freq='D'))
        p = pol[pol['FIPS'] == f].groupby('datetime')[col].mean().reindex(y.index)
        p = np.sqrt(p.clip(lower=0).interpolate(limit=POLLEN_MAX_GAP, limit_area='inside'))
        train = (y.index >= TRAIN_START) & (y.index <= TRAIN_END)
        sets = {'train': train, 'test': (y.index > TRAIN_END) & (y.index <= TEST_END), 'holdout': y.index > TEST_END}
        ya = _clim_anomaly(y, train & y.notna().values)
        for kind, series in [('daily', p), ('7-day mean', p.rolling(7, min_periods=7).mean())]:
            pa = _clim_anomaly(series, train & series.notna().values)
            r = {k: [ya[m].corr(pa.shift(k)[m]) for m in sets.values()] for k in range(ANOMALY_MAX_LAG + 1)}
            best = max(r, key=lambda k: r[k][0] if np.isfinite(r[k][0]) else -np.inf)
            rows.append({'FIPS': f, 'pollen': kind, 'best_lag_train': best, 'r_train': r[best][0],
                         'r_test': r[best][1], 'r_holdout': r[best][2], 'r_lag0_holdout': r[0][2]})
            curves += [{'FIPS': f, 'pollen': kind, 'lag': k, 'r_train': v[0], 'r_holdout': v[2]} for k, v in r.items()]
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(STATS_DIR, 'pollen_anomaly_corr_per_county.csv'), index=False)
    t = per.groupby('pollen').agg(counties=('FIPS', 'nunique'), best_lag_median=('best_lag_train', 'median'),
                                  r_train_median=('r_train', 'median'), r_test_median=('r_test', 'median'),
                                  r_holdout_median=('r_holdout', 'median'),
                                  r_holdout_q25=('r_holdout', lambda v: v.quantile(0.25)),
                                  r_holdout_q75=('r_holdout', lambda v: v.quantile(0.75)),
                                  r2_holdout_median=('r_holdout', lambda v: (v ** 2).median()))
    report('Pollen vs intensity anomalies (each relative to its training-year climatology)', t.reset_index(),
           'Lag chosen per county on 2017-2020 (pollen leading by 0-14 days), then scored on 2021 and 2022.',
           'pollen_anomaly_corr.csv')

    cv = pd.DataFrame(curves)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for (kind, c), ls in zip([('daily', '#0072B2'), ('7-day mean', '#D55E00')], ['-', '-']):
        g = cv[cv['pollen'] == kind].groupby('lag')
        for which, style, label in [('r_train', ls, '2017-2020'), ('r_holdout', (0, (3, 2)), EVAL_SET)]:
            med = g[which].median()
            ax.plot(med.index, med.values, color=c, ls=style, lw=1.6, label=f'{kind} pollen, {label}')
        q = g['r_train'].quantile([0.25, 0.75]).unstack()
        ax.fill_between(q.index, q[0.25], q[0.75], color=c, alpha=0.12, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel('Pollen leading intensity by (days)')
    ax.set_ylabel('Correlation of anomalies\n(median across counties)')
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title(f'n = {per["FIPS"].nunique()} counties; band: IQR, 2017-2020', fontsize=9, loc='left')
    save(fig, 'pollen_anomaly_lags')



# =============================================================================
# Quantile forecasts (runs made with QUANTILES set in multi_loop_forward)
# =============================================================================
def load_quantile_summary():
    suffix = QUANTILE_SUFFIX or SUFFIX
    path = os.path.join(RESULTS_DIR, 'outputs_forward', f'all_runs_summary{suffix}.csv')
    if not os.path.exists(path):
        return None
    d = filter_counties(pd.read_csv(path))
    return d if any(c.endswith('_interval_coverage') for c in d.columns) else None


def quantile_stats(qs):
    """Calibration of the quantile forecasts: coverage per quantile (should match the quantile), coverage and
    width of the outer interval (should match its nominal level), and mean pinball loss. Plus a reliability
    figure (observed vs nominal coverage) per run. Uses the quantile ensemble stored in the run."""
    if qs is None:
        print('  quantiles: no runs with QUANTILES set yet - skipped')
        return
    rows = []
    for (target, scale, inputs), g in qs.groupby(['target', 'scale', 'inputs']):
        models = sorted({c.split(f'_{EVAL_SET}_interval_coverage')[0] for c in g.columns
                         if c.endswith(f'_{EVAL_SET}_interval_coverage')}, key=lambda m: (m == 'ensemble', m))
        for m in models:
            cov_cols = sorted((c for c in g.columns if c.startswith(f'{m}_{EVAL_SET}_coverage_q')), key=qvalue)
            r = {'target': target, 'scale': scale, 'inputs': inputs, 'model': m,
                 'n': g[f'{m}_{EVAL_SET}_interval_coverage'].notna().sum(),
                 'interval nominal': g['interval_nominal'].iloc[0] if 'interval_nominal' in g else np.nan,
                 'interval coverage median': g[f'{m}_{EVAL_SET}_interval_coverage'].median(),
                 'interval width median': g[f'{m}_{EVAL_SET}_interval_width'].median(),
                 'pinball mean median': g[f'{m}_{EVAL_SET}_pinball_mean'].median()}
            for c in cov_cols:
                r[f'coverage {c.rsplit("_", 1)[-1]} median'] = g[c].median()
            rows.append(r)
    t = pd.DataFrame(rows)
    report(f'Quantile forecasts: calibration ({EVAL_SET})', t,
           'Coverage of a quantile = share of days at or below it (should equal the quantile). Interval coverage = '
           'share of days inside the outer interval (should equal its nominal level). Width is in target units.',
           'quantile_calibration.csv')

    # Reliability figure for each run: observed coverage vs nominal quantile, one line per model
    for (target, scale, inputs), g in qs.groupby(['target', 'scale', 'inputs']):
        sub = t[(t['target'] == target) & (t['scale'] == scale) & (t['inputs'] == inputs)]
        qcols = [c for c in sub.columns if c.startswith('coverage q')]
        if not qcols:
            continue
        nominal = [qvalue(c.split()[1]) for c in qcols]
        fig, ax = plt.subplots(figsize=(3.8, 3.6))
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 2)), label='Perfect calibration')
        palette = iter(OKABE_ITO)
        for _, r in sub.iterrows():
            ens = r['model'] == 'ensemble'
            ax.plot(nominal, [r[c] for c in qcols], marker='o', ms=5 if ens else 4, lw=2.2 if ens else 1.2,
                    color=INK if ens else next(palette), label=MODEL_LABELS.get(r['model'], r['model']), zorder=3 if ens else 2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Quantile (nominal coverage)')
        ax.set_ylabel(f'Observed coverage ({EVAL_SET}),\nmedian across counties')
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7.5, loc='upper left')
        ax.set_title(f'{target}, {inputs}, {scale}', fontsize=9, loc='left')
        save(fig, f"quantile_reliability_{target}_{inputs.replace('+', '')}{'' if scale == 'local' else '_' + scale}")


def write_report():
    path = os.path.join(STATS_DIR, 'stats_report.md')
    with open(path, 'w') as fh:
        fh.write(f'# R&R statistics ({SUFFIX}, evaluated on {EVAL_SET})\n\n')
        fh.write('Skill = 1 - MSE_model / MSE_reference: 0 = as good as the reference, 1 = perfect. '
                 'Medians are across counties; [IQR] is the 25th-75th percentile. '
                 f'Ensemble models: ENSEMBLE_MODELS = {ENSEMBLE_MODELS!r}. Pilot counties: {PILOT_RULE}.\n\n')
        for title, note, table, index in REPORT:
            fh.write(f'## {title}\n\n')
            if note:
                fh.write(f'{note}\n\n')
            fh.write('```\n' + table.to_string(index=index, float_format=lambda v: f'{v:.3f}') + '\n```\n\n')
    print(f'\nAll tables written to {path}')


# =============================================================================
# Run
# =============================================================================
if __name__ == '__main__':
    # Folders from the CURRENT settings (in a notebook the settings cell may have been rerun with a new OUT_DIR)
    STATS_DIR = os.path.join(OUT_DIR, 'stats')
    os.makedirs(STATS_DIR, exist_ok=True)
    print(f'Writing to {os.path.abspath(OUT_DIR)}')
    # Reset state from earlier runs in this session (notebooks keep it), and apply the current settings
    REBUILT.clear(); WEIGHTS.clear(); MEMBERS.clear(); REPORT.clear()
    PILOT = pilot_set()
    PILOT_RULE = {'auto': 'exclude' if EVAL_SET == 'test' else 'all'}.get(PILOT_COUNTIES, PILOT_COUNTIES)
    if PILOT_RULE not in ('exclude', 'only', 'all'):
        raise ValueError("PILOT_COUNTIES: use 'auto', 'exclude', 'only' or 'all'")
    print(f'ENSEMBLE_MODELS = {ENSEMBLE_MODELS!r}; pilot counties: {PILOT_RULE} ({len(PILOT)} in the file); '
          f'EVAL_SET = {EVAL_SET}')
    summary = load_summary()
    eco = load_ecoregions()
    print(f"{len(summary)} county x run rows ({'pilot counties ' + PILOT_RULE if PILOT else 'no pilot file'}); "
          f"runs found:")
    print(summary.groupby(['target', 'scale', 'inputs'])['FIPS'].nunique().to_string())

    # Sanity check: H alone should sit near zero skill over climatology (it is in effect a fitted climatology)
    chk = summary[(summary['inputs'] == 'H') & (summary['scale'] == 'local')]
    if len(chk):
        print('\nSanity check, H only (expect a median near 0):')
        print(chk.groupby('target')[f'ensemble_{EVAL_SET}_ss_clim'].median().round(3).to_string())

    print('\nFig. 3')
    ladder(summary, eco, MAIN_TARGET, f'fig3_ladder_{MAIN_TARGET}')
    t = uplift_table(summary, MAIN_TARGET)
    if t is not None:
        REPORT.append((f'Paired uplift between input sets: {MAIN_TARGET}, local, ensemble, {EVAL_SET}', 'Wilcoxon signed-rank, Holm-corrected.', t, False))

    print('\nSupplement')
    for t in OTHER_TARGETS:
        ladder(summary, eco, t, f'ladder_{t}')
        u = uplift_table(summary, t)
        if u is not None:
            REPORT.append((f'Paired uplift between input sets: {t}, local, ensemble, {EVAL_SET}', 'Wilcoxon signed-rank, Holm-corrected.', u, False))
    per_model(summary, MAIN_TARGET, MODELS_INPUTS)
    scales(summary, MAIN_TARGET, SCALE_INPUTS)
    monthly(eco, MAIN_TARGET, MONTHLY_INPUTS)
    uplift_map(summary, eco, MAIN_TARGET)
    examples(summary, MAIN_TARGET)

    print('\nStatistics')
    ensemble_members()
    performance_all(summary)
    headline(summary)
    references(summary)
    for t in [MAIN_TARGET] + OTHER_TARGETS:
        ensemble_vs_models(summary, t, MODELS_INPUTS)
    ensemble_weights()
    decomposed_vs_direct(DECOMP_INPUTS)
    scales_stats(summary, MAIN_TARGET, SCALE_INPUTS)
    ecoregion_stats(summary, eco, MAIN_TARGET)
    monthly_stats(eco, MAIN_TARGET, MONTHLY_INPUTS)
    print('\nQuantile forecasts')
    quantile_stats(load_quantile_summary())
    print('\nPollen comparison')
    pollen_ladder(load_pollen_summary())
    pollen_anomalies()
    sp = spikes(MAIN_TARGET)
    if sp is not None:
        REPORT.append((f'High-allergy days: {MAIN_TARGET}, {EVAL_SET}', f'High day = above the {SPIKE_QUANTILE:.0%} quantile of '
                       'the county\'s training days. Medians across counties.', sp.reset_index(), False))
    write_report()
