"""
make_fig4_pollen.py -- Fig. 4: pollen vs allergy intensity in the four pollen cities, now with the model's prediction.

Same figure as before (your notebook code): one panel per city, square-root pollen (7-day centred mean, shifted by
the city's best lag 0-14 days) in green on the left axis, allergy intensity (7-day centred mean) in blue on the right
axis, annotation box with the pollen fit. Added: the model's forecast for the scored years (2021 test, 2022 holdout;
out of sample) on the intensity axis, smoothed the same way as the observed line so the two are comparable, and a
second line in the annotation box with the model's skill on those years.

Run through run_fig4_stl.py (the paper's settings), from the outputs/ folder of the repo. Needs the NAB pollen counts
(df_pollen_count.csv, df_pollen_station.csv in data/), which are not included in the repository.
Writes OUT_DIR/fig4_pollen_model.{png,pdf} and OUT_DIR/stats/fig4_pollen_model.csv.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# =============================================================================
# Settings
# =============================================================================
DATA_DIR = RESULTS_DIR = './ACF_RnR'
SUFFIX = '_rnr_old_stl'
OUT_DIR = './figures_stl'
POLLEN_COUNT = '../data/df_pollen_count.csv'
POLLEN_STATION = '../data/df_pollen_station.csv'

LOCATIONS = [('San Antonio (2)', 48029, 'San Antonio, TX'),       # (station city name, FIPS, panel title)
             ('Flower Mound', 48121, 'Flower Mound, TX'),
             ('Louisville', 21111, 'Louisville, KY'),
             ('Las Vegas', 32003, 'Las Vegas, NV')]
START, END = '2016-01-01', '2022-12-31'
WINDOW = 7
LAG_RANGE = range(0, 15)

# The model line. 'direct': one run's column (e.g. the raw H+M ensemble). 'recombined': seasonal + residual
# predictions + the trend held at its last training-day value (as in make_rnr_figures.py).
MODEL_INPUTS = 'H+M'

#MODEL_SOURCE = 'direct'
#MODEL_COLUMNS = {'raw': 'ensemble'}                                   # for 'direct'

MODEL_SOURCE = 'recombined'
MODEL_COLUMNS = {'seasonal': 'lightgbm', 'residual': 'catboost'}

MODEL_SETS = ('test', 'holdout')       # out-of-sample years only (2021, 2022)
MODEL_LABEL = 'Model, H + weather (out of sample)'
MODEL_COLOR = 'tab:red'
FORMATS = ('png', 'pdf')
DPI = 300


# =============================================================================
def predictions(target, fips):
    run = f"{target}_{MODEL_INPUTS.replace('+', '')}_forward{SUFFIX}"
    path = os.path.join(RESULTS_DIR, 'outputs_forward', run, 'fips_results', f'{fips}_predictions.csv')
    if not os.path.exists(path):
        print(f'  no predictions at {path}')
        return None
    return pd.read_csv(path, parse_dates=['datetime'])


def model_series(fips):
    """Daily model prediction (all sets) and which set each day belongs to."""
    if MODEL_SOURCE == 'direct':
        (target, col), = MODEL_COLUMNS.items()
        d = predictions(target, fips)
        return None if d is None else d.set_index('datetime')[[col, 'set']].rename(columns={col: 'model'})
    sea, res = predictions('seasonal', fips), predictions('residual', fips)
    raw = predictions('raw', fips)
    if sea is None or res is None or raw is None:
        return None
    m = raw.set_index('datetime')[['set', 'y_true']]
    s, r = sea.set_index('datetime'), res.set_index('datetime')
    trend = (m['y_true'] - s['y_true'] - r['y_true'])[m['set'] == 'train'].dropna()
    m['model'] = s[MODEL_COLUMNS['seasonal']] + r[MODEL_COLUMNS['residual']] + (trend.iloc[-1] if len(trend) else 0)
    return m[['model', 'set']]


def city_frame(intensity, pollen, city, fips):
    d = intensity[intensity['FIPS'] == fips][['datetime', 'Intensity']]
    p = pollen[(pollen['city'] == city) & (pollen['group'].str.lower() == 'pollen')][['date', 'count']]
    m = d.merge(p, left_on='datetime', right_on='date', how='left').sort_values('datetime').reset_index(drop=True)
    m['intensity_sm'] = m['Intensity'].rolling(WINDOW, min_periods=1, center=True).mean()
    m['pollen_t'] = np.sqrt(m['count']).rolling(WINDOW, min_periods=1, center=True).mean()
    return m


def best_lag(m):
    best = {'r2': -np.inf}
    for lag in LAG_RANGE:
        v = pd.DataFrame({'x': m['pollen_t'].shift(lag), 'y': m['intensity_sm']}).dropna()
        if len(v) > 1:
            reg = LinearRegression().fit(v[['x']], v['y'])
            r2 = r2_score(v['y'], reg.predict(v[['x']]))
            if r2 > best['r2']:
                best = {'r2': r2, 'r': np.corrcoef(v['x'], v['y'])[0, 1], 'lag': lag, 'n': len(v)}
    return best


def main():
    os.makedirs(os.path.join(OUT_DIR, 'stats'), exist_ok=True)
    intensity = pd.read_csv(os.path.join(DATA_DIR, 'final_modeling_df_RAW_RnR.csv'),
                            usecols=['datetime', 'FIPS', 'Intensity'], parse_dates=['datetime'])
    intensity = intensity[intensity['datetime'].between(START, END)]
    pollen = pd.read_csv(POLLEN_COUNT).merge(pd.read_csv(POLLEN_STATION), left_on='stationid', right_on='id',
                                             how='left').drop(columns=['id']).dropna(subset=['stationid'])
    pollen['date'] = pd.to_datetime(pollen['date'])
    pollen = pollen[pollen['date'].between(START, END)]

    fig, axes = plt.subplots(len(LOCATIONS), 1, figsize=(14, 4 * len(LOCATIONS)), sharex=True, squeeze=False)
    rows = []
    for ax, (city, fips, title) in zip(axes[:, 0], LOCATIONS):
        m = city_frame(intensity, pollen, city, fips)
        b = best_lag(m)
        m['pollen_plot'] = m['pollen_t'].shift(b['lag'])
        ax.plot(m['datetime'], m['pollen_plot'], color='tab:green', alpha=0.7, linewidth=1,
                label=f"√Pollen (lag={b['lag']}d)")
        ax.set_ylabel('√Pollen Count (7d avg)', color='tab:green')
        ax.tick_params(axis='y', labelcolor='tab:green')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax2 = ax.twinx()
        ax2.plot(m['datetime'], m['intensity_sm'], color='tab:blue', alpha=0.8, linewidth=1, label='Allergy Intensity')
        ax2.set_ylabel('Allergy Intensity (7d avg)', color='tab:blue')
        ax2.tick_params(axis='y', labelcolor='tab:blue')
        ann = f"lag={b['lag']}d  |  R²={b['r2']:.2f}  |  r={b['r']:.2f}  |  n={b['n']:,}"
        row = {'city': title, 'FIPS': fips, 'pollen_lag': b['lag'], 'pollen_r2': b['r2'], 'pollen_r': b['r'],
               'pollen_n': b['n']}

        ms = model_series(fips)
        if ms is not None:
            ms = ms.reindex(m['datetime'])
            scored = ms['set'].isin(MODEL_SETS).to_numpy()
            pred_sm = ms['model'].rolling(WINDOW, min_periods=1, center=True).mean().where(scored)
            ax2.plot(m['datetime'], pred_sm.to_numpy(), color=MODEL_COLOR, alpha=0.9, linewidth=1.1,
                     label=MODEL_LABEL)
            start = m.loc[scored, 'datetime'].min()
            if pd.notna(start):
                ax.axvline(start, color='0.4', lw=0.8, ls=':')
            # Skill on the scored days, on the series the model was fitted to (7-day trailing Intensity)
            y, p = m.loc[scored, 'Intensity'].to_numpy(float), ms.loc[scored, 'model'].to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(p)
            if ok.sum() > 2:
                r2 = 1 - np.sum((y[ok] - p[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)
                r = np.corrcoef(y[ok], p[ok])[0, 1]
                years = '–'.join(sorted({str(t.year)[2:] for t in m.loc[scored, 'datetime']}))
                ann += f"\nmodel, 20{years}: R²={r2:.2f}  |  r={r:.2f}  |  n={ok.sum():,}"
                row.update({'model_r2': r2, 'model_r': r, 'model_n': int(ok.sum())})
        rows.append(row)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.text(0.98, 0.95, ann, transform=ax.transAxes, fontsize=10, va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))
        if ax is axes[0, 0]:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=9, framealpha=0.85)

    fig.text(0.5, 0.02, 'Date', ha='center', fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0.02, 0.04, 0.98, 0.98])
    for fmt in FORMATS:
        fig.savefig(os.path.join(OUT_DIR, f'fig4_pollen_model.{fmt}'), dpi=DPI, bbox_inches='tight')
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT_DIR, 'stats', 'fig4_pollen_model.csv'), index=False)
    print(t.round(3).to_string(index=False))
    print(f'saved {OUT_DIR}/fig4_pollen_model.*')
    plt.show()


if __name__ == '__main__':
    main()