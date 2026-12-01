"""
run_fig4_stl.py -- Fig. 4 (main text): pollen and allergy intensity in the four pollen counties, with the model's
out-of-sample prediction (2021-2022) overlaid. Runs make_fig4_pollen.py (same folder) unchanged except for the
settings below.

Run from the outputs/ folder of the repo:
    python ../scripts/04_results/run_fig4_stl.py
Writes ./figures_stl/fig4_pollen_model.{png,pdf} and ./figures_stl/stats/fig4_pollen_model.csv.
Copy fig4_pollen_model.pdf to the chapter as figures/ch2/fig4_rnr.pdf.
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = {
    'DATA_DIR': './ACF_RnR',
    'RESULTS_DIR': './ACF_RnR',
    'SUFFIX': '_rnr_old_stl',
    'OUT_DIR': './figures_stl',
    # the paper's lead forecast: LightGBM seasonal + CatBoost residual (H+M) + trend held at the end of training
    'MODEL_SOURCE': 'recombined',
    'MODEL_INPUTS': 'H+M',
    'MODEL_COLUMNS': {'seasonal': 'lightgbm', 'residual': 'catboost'},
    'MODEL_LABEL': 'Combined forecast, H + weather (2021-2022, out of sample)',
    'FORMATS': ('png', 'pdf'),
}

src = open(os.path.join(HERE, 'make_fig4_pollen.py')).read()
anchor = 'def predictions('
assert src.count(anchor) == 1, 'make_fig4_pollen.py has changed: settings anchor not found'
src = src.replace(anchor, '# --- settings from run_fig4_stl.py ---\n'
                  + '\n'.join(f'{k} = {v!r}' for k, v in SETTINGS.items()) + '\n\n' + anchor, 1)
# Label boxes: show only the pollen lag. The pollen R2 (2016-2022, best lag) and the model R2 (2021-2022) cover
# different periods and are not comparable; the fair comparison is the pollen ladder in the Supplement. The numbers
# are still written to stats/fig4_pollen_model.csv.
# Legend: the legend is drawn from the first panel only, so it drops the lag (each panel's box gives its own).
for old, new in [
        ('ann = f"lag={b[\'lag\']}d  |  R²={b[\'r2\']:.2f}  |  r={b[\'r\']:.2f}  |  n={b[\'n\']:,}"',
         'ann = f"pollen lag {b[\'lag\']} d"'),
        ('ann += f"\\nmodel, 20{years}: R²={r2:.2f}  |  r={r:.2f}  |  n={ok.sum():,}"',
         'pass'),
        ('label=f"√Pollen (lag={b[\'lag\']}d)"',
         'label="√Pollen"'),
]:
    assert src.count(old) == 1, f'make_fig4_pollen.py has changed; not found: {old[:50]!r}'
    src = src.replace(old, new, 1)
glb = {'__name__': '__main__', '__file__': os.path.join(HERE, 'make_fig4_pollen.py')}
exec(compile(src, glb['__file__'], 'exec'), glb)