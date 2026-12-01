"""
make_pollen_ladder_rows.py -- Supplement figure: the pollen ladder (skill over climatology, direct and combined, for
H, H+P, H+M, H+M+P) with one ROW per year (2021 on top, 2022 below) instead of side by side.

Run from the outputs/ folder of the repo (after the pollen runs; nothing is retrained):
    python ../scripts/04_results/make_pollen_ladder_rows.py
Writes ./figures_stl_pollen/figOR_pollen_ladder_rows.{png,svg,pdf} and the pollen tables in ./figures_stl_pollen/stats/.

It runs make_rnr_figures.py (same folder) with the same settings as run_results_stl.py, changes only the layout of
the pollen ladder, and draws only that figure (the rest of make_rnr_figures is not run).
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = {
    'RNR_DIR': './ACF_RnR',
    'RESULTS_DIR': './ACF_RnR',
    'SUFFIX': '_rnr_old_stl',
    'POLLEN_SUFFIX': '_rnr_old_stl_pollen_wk',         # pollen runs with two weekly terms
    'OUT_DIR': './figures_stl_pollen',
    'FORMATS': ('png', 'svg', 'pdf'),
    'ENSEMBLE_MODELS': {'seasonal': ['lightgbm'], 'residual': ['catboost']},   # raw: full ensemble
    'PILOT_FILE': None,                                # the pollen comparison ignores the pilot rule
    'PILOT_COUNTIES': 'all',
    'EVAL_SET': 'holdout',
    'POLLEN_FIPS': [48029, 48121, 21111, 32003],
    'POLLEN_FILE': '../data/pollen_daily.csv',
}

src = open(os.path.join(HERE, 'make_rnr_figures.py')).read()
edits = [
    ('def violin_panel(',
     '# --- settings from make_pollen_ladder_rows.py ---\n'
     + '\n'.join(f'{k} = {v!r}' for k, v in SETTINGS.items()) + '\n\n' + 'def violin_panel('),
    # one row per year, same y-axis
    ("    fig, axes = plt.subplots(1, len(POLLEN_YEARS), figsize=(2 * (1.45 * n_v + 0.8), 4.8), sharey=True)",
     "    fig, axes = plt.subplots(len(POLLEN_YEARS), 1, figsize=(1.45 * n_v + 0.8, 4.2 * len(POLLEN_YEARS)),\n"
     "                             sharey=True)"),
    # x-axis title only under the bottom row; new file name
    ("    fig.tight_layout()\n    save(fig, 'fig4_pollen_ladder')",
     "    for a_ in np.atleast_1d(axes)[:-1]:\n        a_.set_xlabel('')\n"
     "    fig.tight_layout()\n    save(fig, 'figOR_pollen_ladder_rows')"),
]
for old, new in edits:
    assert src.count(old) == 1, f'make_rnr_figures.py has changed; anchor not found: {old[:60]!r}'
    src = src.replace(old, new, 1)

glb = {'__name__': 'make_rnr_figures', '__file__': os.path.join(HERE, 'make_rnr_figures.py')}
exec(compile(src, glb['__file__'], 'exec'), glb)          # defines everything; the __main__ block does not run
os.makedirs(glb['STATS_DIR'], exist_ok=True)
glb['pollen_ladder'](glb['load_pollen_summary']())
glb['write_report']()
print(f"saved {os.path.abspath(SETTINGS['OUT_DIR'])}/figOR_pollen_ladder_rows.*")