# Allergy intensity, meteorology and pollen

Code for:

> Stallard-Olivera E, Song Y, Zhu K, Fierer N. Multi-model prediction of seasonal allergy intensities across major
> metropolitan areas in the United States using meteorological features.

AI disclosure: LLMs were used to refactor, organize, and comment the project's original code for both efficiency and clarity.

The study models daily county-level allergy intensity (a social-media proxy validated against emergency department
visits; Stallard-Olivera & Fierer 2024) in the 143 most populous counties of the contiguous United States,
2016–2022. Each county's series is decomposed (STL) into seasonal, trend and residual components. LightGBM,
CatBoost and Elastic Net models are fitted to the total intensity and to each component, with annual harmonics (H),
meteorological features (M) and weather × lagged-intensity interactions (X). The models are scored against
climatology and persistence on 2021 (test) and 2022 (holdout).

## Repository layout

```
data/                     inputs (see "Data" below; columns in DATA_DICTIONARY.md)
environment/              Dockerfile and full package list of the analysis environment
scripts/
  01_download/            Visual Crossing weather download
  02_features/            feature building, feature selection, modelling files
  03_models/              model training (all batches behind the paper)
  04_results/             figures, statistics, peak/trough timing, pollen comparison, proxy ceiling
outputs/                  everything the scripts write (created when you run them)
  ACF_RnR/                features, importance files, modelling files, model runs (outputs_forward/)
```

## Data

| File | In the repository | Notes |
|---|---|---|
| `data/county_fips.csv` | yes | County name and FIPS code for the 143 study counties |
| `data/ecoregion_mapping.csv` | yes | Population-center coordinates and EPA level I/II ecoregion per county |
| `data/pilot_fips.csv` | yes | The 19 pilot counties used to choose the model set (from `select_pilot_counties.py`) |
| `data/FIPS_and_LatLongs.csv` | yes | Population-center coordinates used for the weather download |
| `data/stl_decomposed_data_better_all_RnR.csv` | no | Daily allergy intensity, its STL components and the weather variables per county: the input to `02_features` |
| `data/weather_data_vc_2016_2022.csv` | no | Visual Crossing records are not redistributed; download them with `01_download` (needs your own API key) |
| `data/pollen_daily.csv`, `data/df_pollen_count.csv`, `data/df_pollen_station.csv` | no | AAAAI National Allergy Bureau pollen counts; request them from the NAB |
| `data/California_counties.csv` | no | California HCAI emergency department visits (for the proxy ceiling only); available from HCAI under a data use agreement |
| `data/tl_2024_us_state.shp` | no | US Census TIGER/Line state boundaries (2024), used only for the map; a plain scatter is drawn without it |

**Weather variables.** All meteorological variables come from the Visual Crossing Weather API (daily; mean of the
three stations nearest each county's population center; soil temperature and moisture from ERA5). Evapotranspiration
is Visual Crossing's `et0`. Photosynthetically active radiation (PAR) is calculated as 0.45 × daily mean solar
radiation (`solarradiation`). <!-- TODO: point to the script that computes PAR and the STL decomposition -->

**Weather revisions.** Visual Crossing revises its historical records, and its soil variables changed depth labels
in 2025. A new download may therefore differ slightly from the one used in the paper (downloaded in 2026).

## Software

Python 3.8 with the packages in `requirements.txt` (`pip install -r requirements.txt`), pinned to the versions used for the paper. `environment/` rebuilds the full environment the analysis ran in, on the CPU: a Dockerfile (Ubuntu 20.04, Python 3.8) and the complete package list. Column definitions are in `DATA_DICTIONARY.md`. XGBoost (feature selection)
runs on the CPU by default; set `XGB_DEVICE=cuda` to use a GPU. The paper's runs used a GPU for XGBoost; CPU runs
give the same results up to floating-point differences. LightGBM, CatBoost and Elastic Net (the models in the paper)
run on the CPU.

## How to reproduce

Run the steps in order. Every step skips work that is already finished, so an interrupted step can be restarted.

### 1. Weather (optional: only to rebuild the weather data)

```
export VISUALCROSSING_API_KEY=...        # your own key; never commit it
jupyter nbconvert --execute scripts/01_download/visualcrossing_download.ipynb
```
Writes `data/weather_data_vc_2016_2022.csv`.

### 2. Features and feature selection

```
cd scripts/02_features
jupyter nbconvert --execute feature_building_and_selection.ipynb
python build_final_modeling_dfs.py
```
The notebook builds lagged, smoothed (EWMA) and interaction features from `data/stl_decomposed_data_better_all_RnR.csv`
and ranks the meteorological features for each county and target with XGBoost and random-forest importance models
fitted on 2016 only. `build_final_modeling_dfs.py` then writes one modelling file per target
(`outputs/ACF_RnR/final_modeling_df_{RAW,SEASONAL,RESIDUAL}_RnR.csv`) and each county's predictors
(`final_features_by_fips_*_RnR.csv`): the two harmonics, up to 20 meteorological features ranked within the county
(the pooled ranking where a county has none), and the interactions with intensity seven days earlier.

### 3. Models

```
cd scripts/03_models
python run_paper.py                      # all batches; or e.g.  python run_paper.py local regional
```

| Batch | Runs | Used for |
|---|---|---|
| `local` | raw, seasonal, residual × H, H+M, H+M+X; one model per county | main results, Fig. 3, Online Resources 2, 4, 5 and 6 |
| `regional`, `national` | raw, seasonal, residual × H+M; one model per level II ecoregion / for all counties | Online Resource 8 |
| `trend` | the STL trend × H+M | modelled-trend check |
| `pollen` | raw, seasonal, residual × H, H+P, H+M, H+M+P; the four counties with >90% daily pollen coverage | Fig. 4, Online Resource 10 (needs `data/pollen_daily.csv`, step 4a) |

Settings shared by every batch are listed in `run_paper.py`. Training: 2017–2020, test 2021, holdout 2022. Every
run fits all three models; which model each target uses in the paper (LightGBM for the seasonal component,
CatBoost for the residual, the inverse-MSE ensemble of all three for total intensity) is chosen in step 4 from the
stored predictions.

### 4. Results

Run everything from `outputs/`:
```
cd outputs
S=../scripts/04_results
```

**a. Pollen input** (needs the NAB counts; before the `pollen` batch of step 3)
```
python $S/build_pollen_daily.py
```

**b. Model choice on the 19 pilot counties, 2021**
```
python $S/run_results_stl.py --pilot ensemble
python $S/run_results_stl.py --pilot pair
python $S/compare_pilot_models.py
python $S/scenarios.py                   # also: every model combination and the trend variants
```

**c. Main results and statistics** (2021 without the pilot counties; 2022 all counties)
```
python $S/run_results_stl.py --year 2022
python $S/run_results_stl.py --year 2021
```
Writes `figures_stl_<year>/` and `figures_stl_<year>/stats/stats_report.md` (the numbers in the text and
Online Resources 2, 4 and 8).

**d. Peak and trough timing**
```
for Y in 2022 2021; do
  python $S/run_peaks_stl.py --year $Y
  python $S/run_peaks_stl.py --year $Y --recombined-hmx-only
  python $S/merge_peaks.py --year $Y
done
python $S/make_fig3_headline.py          # Fig. 3 (2022)
python $S/make_peak_examples.py          # Online Resource 6 (Online Resource 5: peaks_all/ tables)
```

**e. Feature importance**
```
python $S/make_fig2_importance.py        # Fig. 2
python $S/table_or1_counts.py            # Online Resource 1: share of counties using each variable
```

**f. Pollen comparison** (needs the `pollen` batch and the NAB counts)
```
python $S/make_pollen_ladder_rows.py     # Online Resource 10
python $S/run_fig4_stl.py                # Fig. 4
```

**g. Proxy ceiling** (needs the HCAI data; not reproducible from this repository alone)
```
python $S/run_ceiling.py
python $S/ceiling_far.py
python $S/ceiling_summary.py             # Online Resource 7
```

`select_pilot_counties.py` regenerates `data/pilot_fips.csv` (seeded, so the result is the same).

Online Resources 3 and 9 (pollen station coverage) are unchanged from the original submission and were made from
the NAB station data.

## What cannot be rerun from this repository alone

- The weather download needs a Visual Crossing API key, and its records may have been revised since 2026.
- The pollen comparison (step 3 `pollen`, Fig. 4, Online Resource 10) needs NAB pollen counts.
- The proxy ceiling (Online Resource 7) needs HCAI emergency department data.
<!-- TODO: the STL decomposition step, if it is not added -->

## License

See `LICENSE`.
