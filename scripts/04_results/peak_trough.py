"""
peak_trough.py -- anomaly timing: do forecast peaks and troughs fall at the right time? (R&R plan, item 4)

Two uses, same code:
  MODE = 'models'   observed allergy intensity vs forecasts from the multi_loop_forward runs (and persistence),
                    county by county, on EVAL_SET. The ensemble follows ENSEMBLE_MODELS and the pilot rule in
                    make_rnr_figures.py (imported from the same folder).
  MODE = 'ceiling'  clinical series (California ICD-coded ED visits) vs the Twitter proxy, from CEILING_FILE:
                    the proxy's own hit rate against clinical data, the ceiling a model of the proxy can reach.
                    It is also the evidence for choosing the headline tolerance: it shows how far the proxy's
                    peaks sit from the clinical ones, independently of any model result.

Events (as in the 6037 notebook cell, handoff section 2)
  Peaks: scipy.signal.find_peaks with prominence >= PROMINENCE_SD x that series' own anomaly SD (anomaly =
  series - climatology) and at least MIN_SEPARATION days apart. Troughs: the same on the negated series.
  Scaling each series to its own SD makes this a test of timing, not size (forecasts are smoother).
  Prominence = height above the higher of the two valleys on either side (topographic prominence); with
  PROMINENCE_WLEN set, only valleys within that window count. That can only lower prominence, and mostly for broad
  peaks such as the main seasonal peak; short bumps keep theirs unless the window is narrower than the bump.
Matching
  One-to-one, nearest first, within +-TOLERANCE days. Observed event with a forecast event in range = hit;
  without = miss; unmatched forecast event = false alarm. Hit rate = hits / observed events; false-alarm ratio
  = false alarms / forecast events; CSI = hits / (hits + misses + false alarms); offset = forecast - observed
  (negative = called early).
  Nearest-first matching at +-T is exactly the +-T_max matching restricted to offsets <= T, so one matching
  gives the whole tolerance curve.
Significance against chance (at every tolerance, so no single tolerance has to be chosen first)
  Null: the forecast series is shifted circularly (whole series, so its peak spacing is kept) by a random number
  of days, within each calendar year, many times; hits are recounted. Two nulls:
    'circular'  shift anywhere from NULL_MIN_SHIFT to (year length - NULL_MIN_SHIFT) days: "is the timing better
                than a forecast with the same number and spacing of events placed anywhere in the year?"
    'local'     shift by NULLS['local'] days, default 15-60 (either direction): a stricter null that keeps events in the same
                part of the season, so it tests timing within the season, not knowing which season is busy.
  Per county: p = (1 + shifts with at least as many hits) / (1 + shifts). Across counties: Benjamini-Hochberg
  at FDR_Q within each forecast x null x event type x tolerance ("in how many counties is this better than
  chance"), and a one-sided Wilcoxon signed-rank test of observed vs mean-null hit rate as the overall test.
Outputs (OUT_DIR)
  Timing skill = (hit rate - chance hit rate) / (1 - chance hit rate): 0 = chance, 1 = every event caught,
  analogous to skill over climatology. With events about two weeks apart, chance is already ~0.8 at +-7 days
  (synthetic test, 18 Nov 2026), so raw hit rates at wide tolerances mean little; report this alongside.
  per_county.csv        every county x forecast x grid setting x tolerance x event type: counts, rates, null, p
  summary.csv           medians across counties, Wilcoxon, number of counties significant after BH
  confusion_3class.csv  observed peak / trough x forecast peak / trough / neither (headline settings)
  offsets.csv           every matched pair at the largest tolerance (offset distribution; for the ceiling, the
                        basis for choosing the tolerance)
  tolerance_curve_*.png hit rate against tolerance: forecasts vs the null (median, IQR)
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import wilcoxon

# =============================================================================
# Settings
# =============================================================================
MODE = 'models'                       # 'models' or 'ceiling'
OUT_DIR = './figures/peaks'

# Counting rules. The headline values are fixed before the final results (see the Step 0 note); the grid is
# reported as a sensitivity analysis.
HEADLINE = {'prominence_sd': 0.5, 'min_separation': 7}
HEADLINE_TOLERANCE = None             # None until chosen (from the ceiling run); every tolerance is reported anyway
TOLERANCES = list(range(0, 15))       # +-0 ... +-14 days
GRID_PROMINENCE_SD = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
GRID_MIN_SEPARATION = [7, 14, 21]
PROMINENCE_WLEN = None                # None = valleys searched as far as needed within the segment (year);
                                      # a number of days (e.g. 31) = only valleys within about +-wlen/2 days count.
                                      # A window can only lower prominence: mainly broad peaks (the main seasonal
                                      # peak) are judged against nearby dips instead of the year's low points.
N_NULL = 999                          # null shifts at the headline settings
N_NULL_GRID = 199                     # null shifts at the other grid settings (fewer, for speed)
NULLS = {'circular': None, 'local': (15, 60)}   # 'local': shift by 15-60 days, either direction
NULL_MIN_SHIFT = 30                   # 'circular': never shift by less than this (or within this of a full year)
FDR_Q = 0.05
SEED = 20261118
MIN_SEGMENT_DAYS = 300                # calendar years with fewer scored days are skipped

# MODE = 'models': which forecasts to score. (label, target, inputs, column); column 'ensemble' follows
# ENSEMBLE_MODELS in make_rnr_figures.py. Persistence comes from the first run listed.
FORECASTS = [('H+M', 'raw', 'H+M', 'ensemble'),
             ('H+M+X', 'raw', 'H+M+X', 'ensemble'),
             ('H only', 'raw', 'H', 'ensemble'),
             ('Persistence (lag 7)', 'raw', 'H+M', 'persistence_lag7'),
             ('Persistence (lag 1)', 'raw', 'H+M', 'persistence_lag1')]   # flagged: repeats every peak a day late
RECOMBINED = [('Seasonal + residual, H+M', 'H+M')]   # seasonal + residual ensembles + trend frozen at end of training
EVAL_SET = 'holdout'                  # 'holdout' (2022) or 'test' (2021)
COUNTIES = 'auto'                     # 'auto' (pilot rule of make_rnr_figures), 'only' (pilot counties), 'exclude', 'all'

# MODE = 'ceiling': one CSV, one row per day and county/area: datetime, the area id, the clinical and proxy series
CEILING_FILE = 'icd_vs_proxy_daily.csv'
CEILING_ID = 'FIPS'
CEILING_OBSERVED = 'icd'              # clinical series (counts or rate)
CEILING_FORECAST = 'proxy'            # the Twitter proxy
CEILING_SMOOTH_DAYS = 7               # trailing mean applied to both, to match the 7-day target; 1 = none
CEILING_CLIM_SMOOTH = 31              # climatology for the anomaly SD: day-of-year mean over all years, smoothed

INK, MUTED, GRIDC = '#222222', '#6b6b6b', '#d9d9d9'
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000']


# =============================================================================
# Events and matching
# =============================================================================
def _fill(x):
    s = pd.Series(np.asarray(x, float))
    return s.interpolate(limit_direction='both').to_numpy()


def find_events(x, anomaly_sd, prominence_sd, min_separation):
    """Indices of peaks and troughs of x (gaps filled linearly first)."""
    x = _fill(x)
    if not np.isfinite(anomaly_sd) or anomaly_sd <= 0 or not np.isfinite(x).any():
        return np.array([], int), np.array([], int)
    kw = {'prominence': prominence_sd * anomaly_sd, 'distance': max(1, int(min_separation))}
    if PROMINENCE_WLEN:
        kw['wlen'] = int(PROMINENCE_WLEN)
    return find_peaks(x, **kw)[0], find_peaks(-x, **kw)[0]


def match(obs, fc, max_tol):
    """Nearest-first one-to-one matching within +-max_tol. Returns an array of (obs index, fc index, offset)."""
    obs, fc = np.asarray(obs, int), np.asarray(fc, int)
    if not len(obs) or not len(fc):
        return np.empty((0, 3), int)
    d = fc[None, :] - obs[:, None]
    i, j = np.nonzero(np.abs(d) <= max_tol)
    if not len(i):
        return np.empty((0, 3), int)
    order = np.lexsort((j, i, np.abs(d[i, j])))          # by |offset|, ties by observed then forecast index
    used_o, used_f, out = set(), set(), []
    for k in order:
        if i[k] in used_o or j[k] in used_f:
            continue
        used_o.add(i[k])
        used_f.add(j[k])
        out.append((obs[i[k]], fc[j[k]], d[i[k], j[k]]))
    return np.array(out, int).reshape(-1, 3)


def hits_by_tolerance(pairs, tolerances):
    off = np.abs(pairs[:, 2]) if len(pairs) else np.array([])
    return np.array([(off <= t).sum() for t in tolerances])


def shifts_for(null, n, n_shifts, rng):
    if NULLS[null] is None:                             # anywhere in the year, away from 0 and a full turn
        lo, hi = NULL_MIN_SHIFT, n - NULL_MIN_SHIFT
        return rng.integers(lo, hi + 1, n_shifts) if hi >= lo else np.zeros(n_shifts, int)
    lo, hi = NULLS[null]
    return rng.integers(lo, hi + 1, n_shifts) * rng.choice([-1, 1], n_shifts)


# =============================================================================
# One series pair
# =============================================================================
def evaluate_pair(segments, prominence_sd, min_separation, n_null, rng, with_null=True):
    """segments: list of (observed, forecast, sd_obs, sd_fc) arrays per calendar year.
    Returns dict: counts by tolerance for peaks and troughs, null hit counts, matched offsets, 3-class counts."""
    tmax = max(TOLERANCES)
    res = {}
    for kind in ('peak', 'trough'):
        res[kind] = {'obs': 0, 'fc': 0, 'hits': np.zeros(len(TOLERANCES), int), 'offsets': [],
                     'null': {nm: np.zeros((n_null, len(TOLERANCES)), int) for nm in NULLS} if with_null else None}
    conf = np.zeros((3, 3), int)       # rows observed peak/trough/neither, cols forecast peak/trough/neither
    for obs, fc, sd_o, sd_f in segments:
        n = len(obs)
        op, ot = find_events(obs, sd_o, prominence_sd, min_separation)
        fp, ft = find_events(fc, sd_f, prominence_sd, min_separation)
        matched = {}
        for kind, oe, fe in (('peak', op, fp), ('trough', ot, ft)):
            r = res[kind]
            pairs = match(oe, fe, tmax)
            matched[kind] = pairs
            r['obs'] += len(oe)
            r['fc'] += len(fe)
            r['hits'] += hits_by_tolerance(pairs, TOLERANCES)
            r['offsets'] += pairs[:, 2].tolist()
            if with_null and len(oe) and len(fe):
                for nm in NULLS:
                    for k, s in enumerate(shifts_for(nm, n, n_null, rng)):
                        r['null'][nm][k] += hits_by_tolerance(match(oe, (fe + s) % n, tmax), TOLERANCES)
        # 3-class table at the headline tolerance (or the largest, if none is chosen yet)
        conf += confusion_3class(op, ot, fp, ft, matched,
                                 HEADLINE_TOLERANCE if HEADLINE_TOLERANCE is not None else tmax)
    res['confusion'] = conf
    return res


def confusion_3class(op, ot, fp, ft, matched, t):
    """Rows: observed peak / trough / neither; columns: forecast peak / trough / neither, within +-t.
    A missed observed peak is 'called as a trough' if a forecast trough not used by another match is within t
    (and the reverse for troughs). Forecast events left over are in the 'neither' row (false alarms)."""
    conf = np.zeros((3, 3), int)
    ok = {k: (p[np.abs(p[:, 2]) <= t] if len(p) else p) for k, p in matched.items()}
    used_fp = set(ok['peak'][:, 1]) if len(ok['peak']) else set()
    used_ft = set(ok['trough'][:, 1]) if len(ok['trough']) else set()
    missed_p = np.setdiff1d(op, ok['peak'][:, 0] if len(ok['peak']) else [])
    missed_t = np.setdiff1d(ot, ok['trough'][:, 0] if len(ok['trough']) else [])
    wrong_pt = match(missed_p, np.array(sorted(set(ft) - used_ft), int), t)     # obs peak, fc trough
    wrong_tp = match(missed_t, np.array(sorted(set(fp) - used_fp), int), t)     # obs trough, fc peak
    conf[0] = [len(ok['peak']), len(wrong_pt), len(missed_p) - len(wrong_pt)]
    conf[1] = [len(wrong_tp), len(ok['trough']), len(missed_t) - len(wrong_tp)]
    conf[2, 0] = len(fp) - len(ok['peak']) - len(wrong_tp)
    conf[2, 1] = len(ft) - len(ok['trough']) - len(wrong_pt)
    return conf


def rates(hits, n_obs, n_fc):
    hits = np.asarray(hits, float)
    misses, fa = n_obs - hits, n_fc - hits
    with np.errstate(invalid='ignore', divide='ignore'):
        return {'hit_rate': hits / n_obs if n_obs else hits * np.nan,
                'false_alarm_ratio': fa / n_fc if n_fc else hits * np.nan,
                'csi': hits / (hits + misses + fa) if (n_obs + n_fc) else hits * np.nan}


def bh(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(pv)
    out[order] = adj
    q[ok] = out
    return q


# =============================================================================
# Running over counties
# =============================================================================
def segments_from(df, obs_col, fc_col, clim_obs, clim_fc):
    """Split one county's scored rows into calendar years; SDs of each series' anomaly over all scored rows."""
    sd_o = np.nanstd(df[obs_col].to_numpy(float) - clim_obs)
    sd_f = np.nanstd(df[fc_col].to_numpy(float) - clim_fc)
    segs = []
    for _, g in df.groupby(df['datetime'].dt.year):
        g = g.sort_values('datetime')
        if len(g) >= MIN_SEGMENT_DAYS and g[fc_col].notna().mean() > 0.9 and g[obs_col].notna().mean() > 0.9:
            segs.append((g[obs_col].to_numpy(float), g[fc_col].to_numpy(float), sd_o, sd_f))
    return segs


def run(series_by_county, forecast_labels):
    """series_by_county: {county: DataFrame with datetime, 'observed', 'clim_obs', and per forecast label the
    forecast column and 'clim_<label>'}. Returns (per-county table, offsets table, confusion table)."""
    rng = np.random.default_rng(SEED)
    rows, offsets, confs = [], [], []
    grid = [(p, s) for p in GRID_PROMINENCE_SD for s in GRID_MIN_SEPARATION]
    if (HEADLINE['prominence_sd'], HEADLINE['min_separation']) not in grid:
        grid.append((HEADLINE['prominence_sd'], HEADLINE['min_separation']))
    for c, d in series_by_county.items():
        for lab in forecast_labels:
            if lab not in d or d[lab].isna().all():
                continue
            segs = segments_from(d, 'observed', lab, d['clim_obs'].to_numpy(float), d[f'clim_{lab}'].to_numpy(float))
            if not segs:
                continue
            for prom, sep in grid:
                head = (prom, sep) == (HEADLINE['prominence_sd'], HEADLINE['min_separation'])
                r = evaluate_pair(segs, prom, sep, N_NULL if head else N_NULL_GRID, rng)
                if head:
                    confs.append({'county': c, 'forecast': lab, **{f'{a}->{b}': r['confusion'][i, j]
                                  for i, a in enumerate(['obs peak', 'obs trough', 'obs neither'])
                                  for j, b in enumerate(['fc peak', 'fc trough', 'fc neither'])}})
                for kind in ('peak', 'trough', 'both'):
                    if kind == 'both':
                        n_obs = r['peak']['obs'] + r['trough']['obs']
                        n_fc = r['peak']['fc'] + r['trough']['fc']
                        hits = r['peak']['hits'] + r['trough']['hits']
                        null = {nm: r['peak']['null'][nm] + r['trough']['null'][nm] for nm in NULLS}
                    else:
                        n_obs, n_fc, hits, null = r[kind]['obs'], r[kind]['fc'], r[kind]['hits'], r[kind]['null']
                        if head:
                            offsets += [{'county': c, 'forecast': lab, 'event': kind, 'offset': o}
                                        for o in r[kind]['offsets']]
                    rt = rates(hits, n_obs, n_fc)
                    for ti, t in enumerate(TOLERANCES):
                        row = {'county': c, 'forecast': lab, 'prominence_sd': prom, 'min_separation': sep,
                               'headline_rules': head, 'event': kind, 'tolerance': t, 'n_obs': n_obs, 'n_fc': n_fc,
                               'hits': int(hits[ti]), 'hit_rate': rt['hit_rate'][ti],
                               'false_alarm_ratio': rt['false_alarm_ratio'][ti], 'csi': rt['csi'][ti]}
                        for nm in NULLS:
                            nh = null[nm][:, ti]
                            row[f'null_{nm}_hit_rate'] = nh.mean() / n_obs if n_obs else np.nan
                            # chance false alarm ratio: share of forecast events left unmatched after a random shift
                            row[f'null_{nm}_far'] = 1 - nh.mean() / n_fc if n_fc else np.nan
                            ch = row[f'null_{nm}_hit_rate']
                            # timing skill: like skill over climatology, 0 = chance, 1 = every event caught
                            row[f'timing_skill_{nm}'] = (row['hit_rate'] - ch) / (1 - ch) if n_obs and ch < 1 else np.nan
                            row[f'p_{nm}'] = ((nh >= hits[ti]).sum() + 1) / (len(nh) + 1) if n_obs and n_fc else np.nan
                        rows.append(row)
        print(f'  {c}: done', flush=True)
    per = pd.DataFrame(rows)
    keys = ['forecast', 'prominence_sd', 'min_separation', 'event', 'tolerance']
    for nm in NULLS:                                       # BH across counties, within each setting
        per[f'q_{nm}'] = per.groupby(keys)[f'p_{nm}'].transform(lambda p: pd.Series(bh(p.values), index=p.index))
    return per, pd.DataFrame(offsets), pd.DataFrame(confs)


def summarise(per):
    rows = []
    keys = ['forecast', 'prominence_sd', 'min_separation', 'headline_rules', 'event', 'tolerance']
    for k, g in per.groupby(keys):
        r = dict(zip(keys, k))
        r.update({'counties': g['county'].nunique(), 'events_obs_median': g['n_obs'].median(),
                  'events_fc_median': g['n_fc'].median(), 'hit_rate_median': g['hit_rate'].median(),
                  'far_median': g['false_alarm_ratio'].median(), 'csi_median': g['csi'].median()})
        for nm in NULLS:
            d = (g['hit_rate'] - g[f'null_{nm}_hit_rate']).dropna()
            r[f'null_{nm}_hit_rate_median'] = g[f'null_{nm}_hit_rate'].median()
            r[f'null_{nm}_far_median'] = g[f'null_{nm}_far'].median()
            r[f'timing_skill_{nm}_median'] = g[f'timing_skill_{nm}'].median()
            r[f'excess_over_{nm}_median'] = d.median()
            r[f'wilcoxon_p_{nm}'] = (wilcoxon(d, alternative='greater').pvalue
                                     if len(d) >= 5 and not np.allclose(d, 0) else np.nan)
            r[f'counties_sig_{nm}_BH'] = int((g[f'q_{nm}'] < FDR_Q).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def tolerance_figure(per, name, title):
    """Top row: hit rate by tolerance, with chance (pooled over forecasts) as a grey band. Middle row: false alarm
    ratio (share of forecast events with no observed event within the tolerance), with chance likewise. Bottom row:
    timing skill, each forecast against its OWN chance level (forecasts with more events have a higher chance level,
    so the bottom row is the fair comparison)."""
    h = per[per['headline_rules'] & (per['event'] == 'both')]
    if h.empty:
        return
    fig, axes = plt.subplots(3, len(NULLS), figsize=(4.4 * len(NULLS) + 2.2, 8.8), sharex=True, squeeze=False)
    for col, nm in enumerate(NULLS):
        top, mid, bot = axes[0, col], axes[1, col], axes[2, col]
        for i, (lab, g) in enumerate(h.groupby('forecast', sort=False)):
            c, ls = COLORS[i % len(COLORS)], ((0, (2, 2)) if 'lag 1' in lab else '-')
            top.plot(*zip(*g.groupby('tolerance')['hit_rate'].median().items()), color=c, lw=1.8, ls=ls, label=lab)
            mid.plot(*zip(*g.groupby('tolerance')['false_alarm_ratio'].median().items()), color=c, lw=1.8, ls=ls)
            bot.plot(*zip(*g.groupby('tolerance')[f'timing_skill_{nm}'].median().items()), color=c, lw=1.8, ls=ls)
        q = h.groupby('tolerance')[f'null_{nm}_hit_rate'].quantile([0.25, 0.5, 0.75]).unstack()
        top.fill_between(q.index, q[0.25], q[0.75], color=MUTED, alpha=0.18, lw=0,
                         label='Chance, all forecasts (IQR)')
        top.plot(q.index, q[0.5], color=MUTED, lw=1.2, ls=(0, (4, 2)), label='Chance, all forecasts (median)')
        q = h.groupby('tolerance')[f'null_{nm}_far'].quantile([0.25, 0.5, 0.75]).unstack()
        mid.fill_between(q.index, q[0.25], q[0.75], color=MUTED, alpha=0.18, lw=0)
        mid.plot(q.index, q[0.5], color=MUTED, lw=1.2, ls=(0, (4, 2)))
        mid.set_ylim(0, 1)
        bot.axhline(0, color=MUTED, lw=1)
        for ax in (top, mid, bot):
            ax.yaxis.grid(True, color=GRIDC, lw=0.6)
            if HEADLINE_TOLERANCE is not None:
                ax.axvline(HEADLINE_TOLERANCE, color=INK, lw=0.8, ls=':')
        top.set_ylim(0, 1)
        top.set_title(f'Null: {nm}', fontsize=9, loc='left')
        bot.set_xlabel('Tolerance (± days)')
    axes[0, 0].set_ylabel('Hit rate, peaks and troughs\n(median across counties)')
    axes[1, 0].set_ylabel('False alarm ratio\n(median across counties)')
    axes[2, 0].set_ylabel('Timing skill over chance\n(each forecast vs its own chance)')
    axes[0, -1].legend(frameon=False, fontsize=7.5, loc='upper left', bbox_to_anchor=(1.02, 1))
    fig.suptitle(title, fontsize=9.5, x=0.01, ha='left')
    fig.tight_layout()
    for fmt in ('png', 'svg', 'pdf'):
        fig.savefig(os.path.join(OUT_DIR, f'{name}.{fmt}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {name}')


# =============================================================================
# Inputs
# =============================================================================
def model_series():
    """{county: DataFrame} from the forecast runs, via make_rnr_figures (ensemble choice and pilot rule)."""
    import make_rnr_figures as F
    F.load_summary()                                    # builds any rebuilt ensembles (ENSEMBLE_MODELS)
    F.PILOT_RULE = {'auto': 'exclude' if EVAL_SET == 'test' else 'all'}.get(COUNTIES, COUNTIES)
    out = {}
    for lab, target, inputs, col in FORECASTS:
        for f, d in F.load_predictions(target, inputs).items():
            e = d[d['set'] == EVAL_SET][['datetime', 'y_true', 'climatology', col]].set_index('datetime')
            if f not in out:
                out[f] = e[['y_true', 'climatology']].rename(columns={'y_true': 'observed', 'climatology': 'clim_obs'})
            out[f][lab] = e[col]
            out[f][f'clim_{lab}'] = out[f]['clim_obs']
    for lab, inputs in RECOMBINED:
        raw, sea, res = (F.load_predictions(t, inputs) for t in ('raw', 'seasonal', 'residual'))
        for f in set(raw) & set(sea) & set(res):
            r, s, q = (x[f].set_index('datetime') for x in (raw, sea, res))
            if f not in out:                    # no FORECASTS run: take the observed series from the raw run
                e = r[r['set'] == EVAL_SET]
                out[f] = e[['y_true', 'climatology']].rename(columns={'y_true': 'observed', 'climatology': 'clim_obs'})
            trend = (r['y_true'] - s['y_true'] - q['y_true'])[r['set'] == 'train'].dropna()
            rec = s['ensemble'] + q['ensemble'] + (trend.iloc[-1] if len(trend) else 0.0)
            out[f][lab] = rec.reindex(out[f].index)
            out[f][f'clim_{lab}'] = out[f]['clim_obs']
    labels = [x[0] for x in FORECASTS] + [x[0] for x in RECOMBINED]
    return {f: d.reset_index() for f, d in out.items()}, labels


def _doy_clim(s, smooth):
    doy = np.minimum(s.index.dayofyear, 365)
    tab = s.groupby(doy).mean().reindex(range(1, 366))
    half = smooth // 2
    wrapped = pd.concat([tab.iloc[-half:], tab, tab.iloc[:half]])
    tab = wrapped.rolling(smooth, center=True, min_periods=1).mean().iloc[half:half + 365]
    return pd.Series(doy, index=s.index).map(tab).to_numpy()


def ceiling_series():
    d = pd.read_csv(CEILING_FILE, parse_dates=['datetime'])
    out = {}
    for c, g in d.groupby(CEILING_ID):
        g = g.set_index('datetime').sort_index()
        g = g[~g.index.duplicated()].asfreq('D')
        e = pd.DataFrame(index=g.index)
        for col, lab in ((CEILING_OBSERVED, 'observed'), (CEILING_FORECAST, 'proxy')):
            s = g[col].astype(float)
            if CEILING_SMOOTH_DAYS > 1:
                s = s.rolling(CEILING_SMOOTH_DAYS, min_periods=CEILING_SMOOTH_DAYS).mean()
            e[lab] = s
        e['clim_obs'] = _doy_clim(e['observed'], CEILING_CLIM_SMOOTH)
        e['clim_proxy'] = _doy_clim(e['proxy'], CEILING_CLIM_SMOOTH)
        out[c] = e.reset_index()
    return out, ['proxy']


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    series, labels = model_series() if MODE == 'models' else ceiling_series()
    print(f'{MODE}: {len(series)} counties/areas; forecasts {labels}')
    per, offs, conf = run(series, labels)
    tag = MODE if MODE == 'ceiling' else f'{MODE}_{EVAL_SET}'
    per.to_csv(os.path.join(OUT_DIR, f'per_county_{tag}.csv'), index=False)
    offs.to_csv(os.path.join(OUT_DIR, f'offsets_{tag}.csv'), index=False)
    conf.to_csv(os.path.join(OUT_DIR, f'confusion_3class_{tag}.csv'), index=False)
    summ = summarise(per)
    summ.to_csv(os.path.join(OUT_DIR, f'summary_{tag}.csv'), index=False)
    tolerance_figure(per, f'tolerance_curve_{tag}',
                     f'{"ICD vs proxy (ceiling)" if MODE == "ceiling" else "Forecasts, " + EVAL_SET}: prominence '
                     f'{HEADLINE["prominence_sd"]} SD, separation {HEADLINE["min_separation"]} days')
    h = summ[summ['headline_rules'] & (summ['event'] == 'both')]
    cols = ['forecast', 'tolerance', 'counties', 'events_obs_median', 'hit_rate_median', 'far_median', 'csi_median'] + \
           [c for nm in NULLS for c in (f'null_{nm}_hit_rate_median', f'null_{nm}_far_median',
                                        f'timing_skill_{nm}_median', f'wilcoxon_p_{nm}',
                                        f'counties_sig_{nm}_BH')]
    print(h[h['tolerance'].isin(sorted({0, 3, 7, 10, 14} | ({HEADLINE_TOLERANCE} if HEADLINE_TOLERANCE is not None else set())))][cols].round(3).to_string(index=False))
    if len(offs):
        a = offs['offset'].abs()
        print(f'\nMatched offsets within +-{max(TOLERANCES)} days (headline rules): median |offset| {a.median():.1f}; '
              f'80% within +-{a.quantile(0.8):.0f}; 90% within +-{a.quantile(0.9):.0f} days')
        print('Median signed offset by forecast (negative = early):')
        print(offs.groupby('forecast')['offset'].median().to_string())


if __name__ == '__main__':
    main()