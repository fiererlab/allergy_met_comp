"""
Build the three R&R modelling files from the feature dataset and the per-county importance results.

Every county gets its own list of meteorological features (LIST_LEVEL = 'FIPS'); set LIST_LEVEL to
'NA_L2NAME' for one list per level II ecoregion, or 'all' for one list shared by every county.
Harmonics, Intensity lags / EWMA and interaction terms are the same for every county.

Per list:
  - annual harmonics (sin_annual, cos_annual)
  - lagged / smoothed Intensity: the target's own lags and EWMA, plus raw Intensity's lags and EWMA
  - every interaction term built for that component; with INTERACTION_VERSIONS = 'lag7' (the default),
    their Intensity side is moved to 7 days so it shares no days with the 7-day trailing target.
    These lag-7 versions are built here, from the feature dataset; nothing else needs to run first.
  - the top N meteorological features by top-10 share within that county (or region), skipping
    near-duplicates; counties with no usable ranking fall back to the ranking across all counties

Run after feature_building_and_selection.ipynb.

Writes, in RNR_DIR:
  final_modeling_df_{RAW,RESIDUAL,SEASONAL}_RnR.csv
      metadata + the three Intensity columns + every feature that at least one county uses
  final_features_by_fips_{RAW,RESIDUAL,SEASONAL}_RnR.csv
      one row per county x feature: group (H/L/X/M), rank, top-10 share and where the ranking came from.
      The training script reads this to give each county its own predictors.
"""
import numpy as np
import pandas as pd

RNR_DIR = '../../outputs/ACF_RnR'   # same folder as feature_building_and_selection.ipynb
FEATURE_DATA = f'{RNR_DIR}/lagged_and_ewma_features_dataset.csv'
SELECTION_YEAR = 2016
LIST_LEVEL = 'FIPS'        # 'FIPS' (one list per county), 'NA_L2NAME' (per level II ecoregion) or 'all'
N_METEOROLOGICAL = 20
CORR_THRESHOLD = 0.85      # skip a feature correlated above this with one already kept; None = no filter
TOP_K = 10                 # same as in the feature notebook
MIN_R2 = 0                 # skip county-models whose held-out R2 is <= this; None = use every county-model.
                           # The paper's files were built with 0: 18 seasonal and 21 residual counties (0 raw) then
                           # have no usable ranking and use the pooled one.
EXPECTED_INTERACTIONS = 5  # per version; only used to warn if the count differs
# Which interaction terms go in: 'original', 'lag7' (Intensity side at 7 days, built below, so it shares
# no days with the 7-day trailing target), or 'both'.
INTERACTION_VERSIONS = 'lag7'
TARGET_LAG = 7
LAG7_TAG = f'_lag{TARGET_LAG}'
ADD_STANDALONE_LAG7 = False   # True also adds Intensity_*_lag7 on their own, in the lag group (L)

TARGETS = {
    # name: (target column, tag used in the importance / performance file names)
    'RAW':      ('Intensity',          'raw'),
    'RESIDUAL': ('Intensity_residual', 'residual'),
    'SEASONAL': ('Intensity_seasonal', 'seasonal'),
}
META_COLS = ['datetime', 'latitude', 'longitude', 'FIPS', 'NA_L2CODE', 'NA_L2NAME']
TARGET_COLS = ['Intensity', 'Intensity_seasonal', 'Intensity_residual']
HARMONICS = ['sin_annual', 'cos_annual']


# --- Fixed groups ---------------------------------------------------------------------
def intensity_terms(columns, target):
    """The target's own lags / EWMA plus raw Intensity's (same rule as the feature notebook)."""
    keep = []
    for base in dict.fromkeys(['Intensity', target]):      # dedupes when target is raw Intensity
        keep += [c for c in columns if c.startswith(f'{base}_lag') and c[len(base) + 4:].isdigit()]
        keep += [c for c in columns if c == f'{base}_ewma']
    return keep


def interaction_terms(columns, target):
    """Interaction columns built for this component: '_seasonal' / '_residual' in the name,
    or neither for the raw target."""
    inter = [c for c in columns if '_x_' in c]
    if INTERACTION_VERSIONS == 'original':
        inter = [c for c in inter if LAG7_TAG not in c]
    elif INTERACTION_VERSIONS == 'lag7':
        inter = [c for c in inter if LAG7_TAG in c]
    elif INTERACTION_VERSIONS != 'both':
        raise ValueError("INTERACTION_VERSIONS must be 'original', 'lag7' or 'both'")
    if target == 'Intensity_residual':
        return [c for c in inter if 'residual' in c]
    if target == 'Intensity_seasonal':
        return [c for c in inter if 'seasonal' in c]
    return [c for c in inter if 'residual' not in c and 'seasonal' not in c]


def add_lag7_interactions(data):
    """For every interaction term A_x_B, add a copy whose Intensity side ends TARGET_LAG days before day t:
         'Intensity_residual_lag1' -> Intensity_residual shifted TARGET_LAG days   (Intensity_residual_lag7)
         'Intensity_residual_ewma' -> the same EWMA, ending on day t-TARGET_LAG    (Intensity_residual_ewma_lag7)
    The meteorological side is unchanged. Shifts are within each county, in date order."""
    import re
    by_county = data.groupby('FIPS', sort=False)

    def intensity_at_lag(feature):
        # '_lag1', '_lag2', ... and the unnumbered '_lag' (the 1-day lag from the weather-lag step)
        m = re.fullmatch(r'(Intensity(?:_seasonal|_residual)?)_lag\d*', feature)
        if m:
            return f'{m.group(1)}{LAG7_TAG}', by_county[m.group(1)].shift(TARGET_LAG)
        if feature.endswith('_ewma'):                  # EWMA already ends on day t-1
            return f'{feature}{LAG7_TAG}', by_county[feature].shift(TARGET_LAG - 1)
        raise KeyError(f"don't know how to lag {feature!r}")

    new_cols = {}
    for col in [c for c in data.columns if '_x_' in c and LAG7_TAG not in c]:
        parts = col.split('_x_')
        if len(parts) != 2 or not any(p.startswith('Intensity') for p in parts):
            continue                                   # weather x weather pairs have no Intensity side
        names, values = [], []
        for part in parts:
            if part.startswith('Intensity'):
                name, vals = intensity_at_lag(part)
            else:
                name, vals = part, data[part]
            names.append(name)
            values.append(vals)
        new_cols['_x_'.join(names)] = values[0] * values[1]
    if ADD_STANDALONE_LAG7:
        for comp in TARGET_COLS:
            new_cols[f'{comp}{LAG7_TAG}'] = by_county[comp].shift(TARGET_LAG)
    print(f"Built {len(new_cols)} lag-{TARGET_LAG} columns:", list(new_cols))
    return pd.concat([data.drop(columns=[c for c in new_cols if c in data]), pd.DataFrame(new_cols)], axis=1)


def is_meteorological(feature):
    return (feature not in HARMONICS and feature not in TARGET_COLS
            and not feature.startswith('Intensity') and '_x_' not in feature)


# --- Rankings -------------------------------------------------------------------------
def load_importances(tag):
    """XGBoost and random-forest importance tables with each county-model's held-out R² attached."""
    parts = []
    for model, m in [('XGB', 'xgb'), ('RF', 'rf')]:
        imp = pd.read_csv(f'{RNR_DIR}/feature_importances_{m}_per_fips_{tag}_fast.csv')
        perf = pd.read_csv(f'{RNR_DIR}/{m}_test_set_performance_{tag}_fast.csv')
        imp = imp.drop(columns=[c for c in ['Test_R2'] if c in imp]).merge(
            perf[['FIPS', 'Test_R2']], on='FIPS', how='left')
        imp['model'] = model
        parts.append(imp)
    return pd.concat(parts, ignore_index=True)


def top10_share(imp, top_k=TOP_K):
    """Ranking of meteorological features by top-10 share over the rankings in `imp`
    (one ranking per county x model x held-out block; with MIN_R2 set, county-models with held-out
    R² <= MIN_R2 are skipped).
    Returns a DataFrame sorted best first, or an empty one if there is no usable ranking."""
    fold_cols = [c for c in imp.columns if c.startswith('importance_fold_')]
    keep = imp['feature'].map(is_meteorological)
    if MIN_R2 is not None:
        keep &= imp['Test_R2'] > MIN_R2
    use = imp[keep]
    counts, n_rankings = {}, 0
    for _, g in use.groupby(['FIPS', 'model']):
        names = g['feature'].values
        for c in fold_cols:
            v = g[c].values.astype(float)
            if np.isnan(v).all():
                continue
            n_rankings += 1
            for j in np.argsort(-np.nan_to_num(v, nan=-np.inf), kind='mergesort')[:top_k]:
                if v[j] > 0:
                    counts[names[j]] = counts.get(names[j], 0) + 1
    if n_rankings == 0:
        return pd.DataFrame(columns=['feature', 'top10_share', 'mean_importance'])
    mean_imp = use.groupby('feature')['normalized_importance'].mean()
    table = pd.DataFrame({'feature': mean_imp.index,
                          'top10_share': [counts.get(f, 0) / n_rankings for f in mean_imp.index],
                          'mean_importance': mean_imp.values})
    # ties in share (common with only 10 rankings per county) are broken by mean importance
    return table.sort_values(['top10_share', 'mean_importance'], ascending=False).reset_index(drop=True)


def pick_meteorological(ranking, columns, already, data_sel, n, threshold):
    """Walk down a ranking and keep the first n features that exist in the data, skipping any
    correlated above `threshold` (selection-year data of this county / region) with one already kept."""
    kept, skipped = [], []
    for f in ranking['feature']:
        if len(kept) == n:
            break
        if f not in columns:
            continue
        if threshold is not None:
            others = [c for c in already + kept if c in data_sel.columns]
            if others:
                with np.errstate(invalid='ignore', divide='ignore'):   # constant columns give NaN, ignored
                    r = data_sel[others].corrwith(data_sel[f]).abs().max()
                if r > threshold:
                    skipped.append(f)
                    continue
        kept.append(f)
    return kept, skipped


# --- Load the feature data once ---------------------------------------------------------
data = pd.read_csv(FEATURE_DATA)
data = data.sort_values(['FIPS', 'datetime']).reset_index(drop=True)
# Drop interaction columns with the lag on the weather side (from an earlier version of the lag-7 cell)
wrong = [c for c in data.columns if '_x_' in c
         and any(p.endswith(LAG7_TAG) and not p.startswith('Intensity') for p in c.split('_x_'))]
if wrong:
    print('Ignoring interaction columns lagged on the weather side:', wrong)
    data = data.drop(columns=wrong)
data = data[[c for c in data.columns if not c.endswith('_rollsum')]]          # rolling sums are not used
data = data.drop(columns=[c for c in ['Intensity_seasonal_lag', 'Intensity_residual_lag'] if c in data])
for c in ['snow_seasonal_ewma', 'snow_residual_ewma']:                          # as in the notebook
    if c in data:
        data[c] = data[c].fillna(0)
if INTERACTION_VERSIONS in ('lag7', 'both') or ADD_STANDALONE_LAG7:
    data = add_lag7_interactions(data)
data_sel = data[pd.to_datetime(data['datetime']).dt.year == SELECTION_YEAR]
columns = list(data.columns)
missing_h = [h for h in HARMONICS if h not in columns]
assert not missing_h, f"harmonic columns missing from {FEATURE_DATA}: {missing_h}"

fips_region = data[['FIPS', 'NA_L2NAME']].drop_duplicates().set_index('FIPS')['NA_L2NAME']
if LIST_LEVEL == 'FIPS':
    groups = {f: [f] for f in sorted(fips_region.index)}
elif LIST_LEVEL == 'NA_L2NAME':
    groups = {r: sorted(fips_region[fips_region == r].index) for r in sorted(fips_region.unique())}
elif LIST_LEVEL == 'all':
    groups = {'all': sorted(fips_region.index)}
else:
    raise ValueError("LIST_LEVEL must be 'FIPS', 'NA_L2NAME' or 'all'")

print(f"Rankings from {'every county-model' if MIN_R2 is None else f'county-models with held-out R2 > {MIN_R2}'}, "
      f"one list per {LIST_LEVEL}")

# --- One file per target ----------------------------------------------------------------
for name, (target, tag) in TARGETS.items():
    imp = load_importances(tag)
    pooled = top10_share(imp)                    # fallback for counties / regions with no usable ranking

    lags = intensity_terms(columns, target)
    inter = interaction_terms(columns, target)
    fixed = HARMONICS + lags + inter
    assert not set(fixed) & set(TARGET_COLS), "a same-day Intensity column is among the predictors"
    if len(inter) != EXPECTED_INTERACTIONS * (2 if INTERACTION_VERSIONS == 'both' else 1):
        print(f"⚠️ {name}: {len(inter)} interaction terms found, expected {EXPECTED_INTERACTIONS}: {inter}")

    rows, used_meteo, n_fallback, n_short = [], [], 0, 0
    for key, fips_in_group in groups.items():
        ranking = top10_share(imp[imp['FIPS'].isin(fips_in_group)])
        source = LIST_LEVEL
        if ranking.empty:
            ranking, source = pooled, 'all counties (fallback)'
            n_fallback += 1
        sel = data_sel[data_sel['FIPS'].isin(fips_in_group)]
        meteo, _ = pick_meteorological(ranking, columns, fixed, sel, N_METEOROLOGICAL, CORR_THRESHOLD)
        n_short += len(meteo) < N_METEOROLOGICAL
        share_of = ranking.set_index('feature')['top10_share']
        used_meteo += meteo
        for fips in fips_in_group:
            rows += [{'FIPS': fips, 'feature': f, 'group': 'H'} for f in HARMONICS]
            rows += [{'FIPS': fips, 'feature': f, 'group': 'L'} for f in lags]
            rows += [{'FIPS': fips, 'feature': f, 'group': 'X'} for f in inter]
            rows += [{'FIPS': fips, 'feature': f, 'group': 'M', 'rank': i + 1,
                      'top10_share': share_of.get(f), 'ranking_from': source}
                     for i, f in enumerate(meteo)]

    union_meteo = list(dict.fromkeys(used_meteo))
    out = data[META_COLS + TARGET_COLS + fixed + union_meteo].copy()
    out.to_csv(f'{RNR_DIR}/final_modeling_df_{name}_RnR.csv', index=False)
    by_fips = pd.DataFrame(rows)
    by_fips.to_csv(f'{RNR_DIR}/final_features_by_fips_{name}_RnR.csv', index=False)

    m = by_fips[by_fips['group'] == 'M']
    counts = m['feature'].value_counts()
    print(f"\n✅ {name} (target {target}), one list per {LIST_LEVEL}: "
          f"{len(HARMONICS)} harmonics + {len(lags)} intensity + {len(inter)} interactions "
          f"+ up to {N_METEOROLOGICAL} meteorological per county")
    print(f"   {len(union_meteo)} different meteorological features across {by_fips['FIPS'].nunique()} counties; "
          f"file has {out.shape[1]} columns")
    print(f"   lists using the all-county fallback ranking: {n_fallback}; "
          f"lists with fewer than {N_METEOROLOGICAL} meteorological features: {n_short}")
    print("   most widely used:", (counts.head(10) / by_fips['FIPS'].nunique()).round(2).to_dict())
