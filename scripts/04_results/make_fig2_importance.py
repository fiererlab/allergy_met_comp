"""
make_fig2_importance.py -- Fig. 2: per-county feature importance for the seasonal and residual components.

Same look as the published Fig. 2 (from your notebook code): two heatmaps side by side (seasonal, residual), one row
per county ordered by level I ecoregion and then north to south, ecoregion colour strip and labels on the left, 'Reds'
colour map, rows normalised to their own maximum. Features: the ones above the mean total importance (top 30 at most),
then near-duplicates removed (|r| > 0.85), as before.

Run from the outputs/ folder of the repo:  python ../scripts/04_results/make_fig2_importance.py
Writes OUT_DIR/fig2_importance.{png,pdf} (VALUE = 'importance') or OUT_DIR/fig2_top10share.{png,pdf}
(VALUE = 'top10_share'), and the matching stats/<name>_features.csv (the features shown, with their ranks and
totals, for the text and for the 'Selected' column of Table OR1). Run it once with each VALUE to compare.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.transforms import blended_transform_factory

# =============================================================================
# Settings
# =============================================================================
DATA_DIR = './ACF_RnR'
OUT_DIR = './figures_stl'
SOILTEMP10_DEPTH = '0.4m–1.0m'                         # soiltemp10 is the 0.4-1.0 m layer
ECO_MAPPING = '../data/ecoregion_mapping.csv'
COUNTY_FIPS = '../data/county_fips.csv'
FEATURES_DATA = os.path.join(DATA_DIR, 'lagged_and_ewma_features_dataset.csv')
IMPORTANCE_FILES = {'Seasonal': os.path.join(DATA_DIR, 'ensemble_feature_importances_per_fips_seasonal_fast.csv'),
                    'Residual': os.path.join(DATA_DIR, 'ensemble_feature_importances_per_fips_residual_fast.csv')}
# What the cells show:
#   'importance'   the ensemble importance, each county's row scaled to its own maximum (the published Fig. 2)
#   'top10_share'  the share of that county's feature-selection rankings (XGBoost and random forest, each held-out
#                  block; county-models with held-out R2 <= 0 skipped) in which the variable is in the top 10: the
#                  measure build_final_modeling_dfs.py used to choose the models' predictors (0-1, not rescaled)
VALUE = 'importance'
TOP_K = 10
PER_MODEL_FILES = os.path.join(DATA_DIR, 'feature_importances_{m}_per_fips_{tag}_fast.csv')
PERFORMANCE_FILES = os.path.join(DATA_DIR, '{m}_test_set_performance_{tag}_fast.csv')
IMPORTANCE = 'normalized_ensemble_importance'
IMPORTANCE_ALT = 'weighted_importance'             # also clipped at 0, as before (if present)
TOP_N = 30
CORR_THRESHOLD = 0.85
# Interaction terms. The feature notebook ranks the interactions with short Intensity lags (lag 1-3, EWMA); the models
# use lag-7 versions of them instead (build_final_modeling_dfs.py), so those ranked terms are not in any model.
# False (default) leaves them out, so the figure shows only predictors the models use; True draws them as before.
INCLUDE_INTERACTIONS = False
EXCLUDE_FIPS = [15003]
ECOREGION_ORDER = ['GREAT PLAINS', 'NORTHERN FORESTS', 'MARINE WEST COAST FOREST', 'EASTERN TEMPERATE FORESTS',
                   'NORTH AMERICAN DESERTS', 'NORTHWESTERN FORESTED MOUNTAINS', 'MEDITERRANEAN CALIFORNIA',
                   'TROPICAL WET FORESTS']     # any ecoregion not listed is added at the end
FORMATS = ('png', 'pdf')
DPI = 300

# Feature labels, built from the column names (so they also cover features that are new in this run)
BASE_LABELS = {'tempmax': 'max temperature', 'tempmin': 'min temperature', 'temp': 'temperature',
               'dew': 'dew point', 'humidity': 'humidity', 'precipcover': 'precipitation cover',
               'precip': 'precipitation', 'snowdepth': 'snow depth', 'snow': 'snow', 'windspeed': 'wind speed',
               'winddir': 'wind direction', 'pressure': 'pressure', 'cloudcover': 'cloud cover',
               'moonphase': 'moon phase', 'evapotranspiration': 'evapotranspiration', 'PAR': 'PAR',
               'shortwave_radiation': 'solar radiation', 'solarradiation': 'solar radiation', 'uvindex': 'UV index',
               'gdd': 'GDD', 'Intensity': 'intensity',
               'soiltemp01': 'soil temperature 0m–0.1m', 'soiltemp04': 'soil temperature 0.1m–0.4m',
               'soiltemp10': f'soil temperature {SOILTEMP10_DEPTH}',
               'soilmoisturevol01': 'volumetric soil moisture 0m–0.1m',
               'soilmoisturevol04': 'volumetric soil moisture 0.1m–0.4m',
               'soilmoisturevol10': 'volumetric soil moisture 0.4m–1.0m',
               'soilmoisture01': 'soil moisture 0m–0.1m', 'soilmoisture04': 'soil moisture 0.1m–0.4m',
               'soilmoisture10': 'soil moisture 0.4m–1.0m'}
LABEL_OVERRIDES = {'sin_annual': 'sin (annual)', 'cos_annual': 'cos (annual)'}   # exact names -> label


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def split_name(name):
    """'soiltemp10_residual_ewma' -> ('soil temperature ...', ['residual', 'EWMA'])."""
    base = max((b for b in BASE_LABELS if name == b or name.startswith(b + '_')), key=len, default=None)
    if base is None:
        return name, []
    quals = []
    for tok in name[len(base):].strip('_').split('_'):
        if not tok:
            continue
        if tok == 'ewma':
            quals.append('EWMA')
        elif tok.startswith('lag') and tok[3:].isdigit():
            quals.append(f'{ordinal(int(tok[3:]))} lag')
        else:
            quals.append(tok)
    return BASE_LABELS[base], quals


def feature_label(name):
    if name in LABEL_OVERRIDES:
        return LABEL_OVERRIDES[name]
    if '_x_' in name:
        (a, qa), (b, qb) = (split_name(p) for p in name.split('_x_', 1))
        comp = [q for q in qa if q in ('seasonal', 'residual')]
        form_a = [q for q in qa if q not in comp]
        form_b = [q for q in qb if q not in ('seasonal', 'residual')]
        forms = form_b if form_a == ['lag'] else form_a + form_b      # as the published labels
        return f"{a} × {b}, " + ', '.join(comp + ([' × '.join(forms)] if forms else []))
    base, quals = split_name(name)
    return ', '.join([base] + quals)


# =============================================================================
# The figure (same steps as the notebook code)
# =============================================================================
def load_importance(path):
    d = pd.read_csv(path)
    d = d[[c for c in d.columns if 'seasonal' not in c]]          # as before: drop per-component score columns
    is_x = d['feature'].str.contains('_x_', case=False, na=False)
    drop = d['feature'].str.contains('Intensity|_annual', case=False, na=False) & ~is_x
    if not INCLUDE_INTERACTIONS:
        drop |= is_x
    return d[~drop & ~d['FIPS'].isin(EXCLUDE_FIPS)].copy()


def is_meteorological(f):
    return not f.startswith('Intensity') and '_x_' not in f and f not in ('sin_annual', 'cos_annual')


def load_top10_share(tag):
    """FIPS x feature -> share of the county's rankings with the feature in the top TOP_K (as in
    build_final_modeling_dfs.top10_share, computed per county). Returned in the IMPORTANCE column so the rest of
    the figure code is unchanged."""
    parts = []
    for m in ('xgb', 'rf'):
        imp = pd.read_csv(PER_MODEL_FILES.format(m=m, tag=tag))
        perf = pd.read_csv(PERFORMANCE_FILES.format(m=m, tag=tag))
        imp = imp.drop(columns=[c for c in ['Test_R2'] if c in imp]).merge(perf[['FIPS', 'Test_R2']], on='FIPS',
                                                                            how='left')
        imp['model'] = m
        parts.append(imp)
    imp = pd.concat(parts, ignore_index=True)
    imp = imp[(imp['Test_R2'] > 0) & imp['feature'].map(is_meteorological) & ~imp['FIPS'].isin(EXCLUDE_FIPS)]
    folds = [c for c in imp.columns if c.startswith('importance_fold_')]
    rows = []
    for fips, g in imp.groupby('FIPS'):
        counts, n = {}, 0
        for _, gm in g.groupby('model'):
            names = gm['feature'].values
            for c in folds:
                v = gm[c].values.astype(float)
                if np.isnan(v).all():
                    continue
                n += 1
                for j in np.argsort(-np.nan_to_num(v, nan=-np.inf), kind='mergesort')[:TOP_K]:
                    if v[j] > 0:
                        counts[names[j]] = counts.get(names[j], 0) + 1
        if n:
            rows += [{'FIPS': fips, 'feature': f, IMPORTANCE: k / n} for f, k in counts.items()]
    return pd.DataFrame(rows)


def top_features(d, name):
    totals = d.groupby('feature')[IMPORTANCE].sum().sort_values(ascending=False)
    above = totals[totals > totals.mean()]
    print(f'{name}: mean total importance {totals.mean():.4f}; {len(above)} features above it')
    top = (above if len(above) else totals).head(TOP_N).index.tolist()
    return top, totals


def posthoc_filter(input_df, features):
    valid = [f for f in features if f in input_df.columns]
    if not valid:
        return []
    corr = input_df[valid].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop = [c for c in upper.columns if (upper[c] > CORR_THRESHOLD).any()]
    kept = [f for f in valid if f not in drop]
    print(f'  correlation filter kept {len(kept)} of {len(features)} (in data: {len(valid)})')
    return kept


def heatmap_matrix(d, metadata, features):
    p = d.pivot_table(index='FIPS', columns='feature', values=IMPORTANCE, fill_value=np.nan)
    p = p.loc[:, p.columns.intersection(features)]
    if VALUE == 'importance':
        p = p.div(p.max(axis=1).replace(0, np.nan), axis=0)
    p = p[p.sum(axis=0).sort_values(ascending=False).index]
    return p.reindex(metadata.index)


def main():
    os.makedirs(os.path.join(OUT_DIR, 'stats'), exist_ok=True)
    input_df = pd.read_csv(FEATURES_DATA)
    input_df = input_df[[c for c in input_df.columns if 'rollsum' not in c]]
    county_fips = pd.read_csv(COUNTY_FIPS)
    eco = pd.read_csv(ECO_MAPPING)
    eco = eco[~eco['FIPS'].isin(EXCLUDE_FIPS)]

    sets, shown, rows = {}, {}, []
    for name, path in IMPORTANCE_FILES.items():
        d = load_importance(path) if VALUE == 'importance' else load_top10_share(name.lower())
        top, totals = top_features(d, name)
        kept = posthoc_filter(input_df, top)
        for col in (IMPORTANCE, IMPORTANCE_ALT):                     # negatives to zero, as before
            if col in d:
                d.loc[d[col] < 0, col] = 0
        sets[name], shown[name] = d, kept
        rows += [{'component': name, 'feature': f, 'label': feature_label(f), 'rank': i + 1,
                  'total_importance': totals[f]} for i, f in enumerate(kept)]
    stem = 'fig2_importance' if VALUE == 'importance' else 'fig2_top10share'
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'stats', f'{stem}_features.csv'), index=False)

    # Rows: level I ecoregion (in ECOREGION_ORDER), then north to south, then state and county
    county_fips['State'] = county_fips['County'].str.split(', ').str[1]
    county_fips['County_name'] = county_fips['County'].str.split(', ').str[0]
    meta = eco.set_index('FIPS').merge(county_fips.set_index('FIPS'), left_index=True, right_index=True, how='left')
    meta = meta.dropna(subset=['NA_L1NAME'])
    order = ECOREGION_ORDER + sorted(set(meta['NA_L1NAME']) - set(ECOREGION_ORDER))
    meta['NA_L1NAME'] = pd.Categorical(meta['NA_L1NAME'], categories=order, ordered=True)
    meta = meta.sort_values(['NA_L1NAME', 'latitude', 'State', 'County_name'], ascending=[True, False, True, True])

    hm = {k: heatmap_matrix(sets[k], meta, shown[k]).rename(columns=feature_label) for k in sets}
    if any(h.empty or h.shape[1] == 0 for h in hm.values()):
        raise ValueError(f'empty heatmap: features shown {shown}')

    palette = sns.color_palette('tab20', n_colors=len(order))
    eco_color = {e: palette[i] for i, e in enumerate(order)}
    row_colors = meta['NA_L1NAME'].astype(str).map(eco_color)

    n_s, n_r = hm['Seasonal'].shape[1], hm['Residual'].shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(20, 22), sharey=True,
                             gridspec_kw={'wspace': 0.05, 'width_ratios': [n_s, n_r]})
    for ax, title in zip(axes, ['Seasonal', 'Residual']):
        sns.heatmap(hm[title], cmap='Reds', linewidths=0.5, cbar=(ax is axes[1]),
                    cbar_kws={'aspect': 100, 'pad': 0.02}, yticklabels=False, xticklabels=True, ax=ax)
        if ax is axes[1]:
            cbar = ax.collections[0].colorbar
            cbar.set_label('Normalized Importance' if VALUE == 'importance'
                           else f'Share of rankings in the top {TOP_K}', fontsize=20)
            cbar.ax.tick_params(labelsize=14)
            cbar.ax.set_yticklabels(cbar.ax.get_yticklabels(), rotation=45)
        else:
            for i, c in enumerate(row_colors):
                ax.add_patch(plt.Rectangle((-0.4, i), -0.4, 1, color=c, transform=ax.transData, clip_on=False))
        ax.set_ylabel('')
        ax.set_xlabel('')                                        # no 'feature' label under each heatmap
        ax.set_title(title, fontsize=18)
        ax.tick_params(axis='x', labelrotation=45, labelsize=12)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=55, ha='right', rotation_mode='anchor', fontsize=16)

    axes[0].text(-0.37, 0.5, 'County', va='center', ha='center', rotation=90, fontsize=20,
                 transform=axes[0].transAxes)
    trans = blended_transform_factory(axes[0].transAxes, axes[0].transData)
    for e, g in meta.groupby('NA_L1NAME', observed=True):
        pos = [meta.index.get_loc(f) for f in g.index]
        axes[0].text(-0.14, (min(pos) + max(pos)) / 2 + 0.5, e, va='center', ha='right', fontsize=16,
                     color=eco_color[e], rotation=55, rotation_mode='anchor', transform=trans)
    fig.text(0.4, -0.1, 'Top Features', ha='center', fontsize=20)
    plt.tight_layout(rect=[0.05, 0.08, 1, 0.95])
    for fmt in FORMATS:
        fig.savefig(os.path.join(OUT_DIR, f'{stem}.{fmt}'), dpi=DPI, bbox_inches='tight')
    print(f'saved {OUT_DIR}/{stem}.* and stats/{stem}_features.csv')
    plt.show()


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--value', choices=['importance', 'top10_share'], default=None,
                    help="override VALUE: 'importance' (published figure) or 'top10_share'")
    v = ap.parse_known_args()[0].value
    if v:
        VALUE = v
    main()