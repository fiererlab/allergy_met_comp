# Data dictionary

One row per county and day, 1 January 2016 to 31 December 2022, unless stated otherwise. Counties are identified by
5-digit FIPS codes, stored as integers without the leading zero (e.g. Los Angeles = 6037).

## `data/stl_decomposed_data_better_all_RnR.csv` (not included in the repository)

The input to `scripts/02_features`. It has 144 counties; Honolulu (15003) lacks several weather variables and is
dropped by the feature notebook, leaving the 143 study counties. It has 117 columns.

### Identifiers

| Column | Description |
|---|---|
| `datetime` | Date (YYYY-MM-DD) |
| `FIPS` | County FIPS code |
| `latitude`, `longitude` | County population center (decimal degrees), the location used for the weather download |
| `NA_L2CODE`, `NA_L2NAME` | EPA level II ecoregion of the population center (code, name) |
| `NA_L1CODE`, `NA_L1NAME` | EPA level I ecoregion (code, name) |

### Allergy intensity (target)

| Column | Description |
|---|---|
| `Intensity` | Allergy intensity: the share of geotagged posts on X (formerly Twitter) from the county that a classifier identified as related to seasonal allergies, out of all geotagged posts from the county,, in percent, as a 7-day trailing mean (the day and the six days before). Validated against allergy-related emergency department visits in California (Stallard-Olivera & Fierer 2024) |
| `Intensity_trend`, `Intensity_seasonal`, `Intensity_residual` | STL components of `Intensity` (below). `Intensity` = trend + seasonal + residual |

### Weather variables

From the Visual Crossing Weather API: daily values, each the mean of the three stations nearest the county's
population center. Soil variables come from ERA5 reanalysis through Visual Crossing.

| Column | Description | Units |
|---|---|---|
| `tempmax`, `tempmin`, `temp` | Maximum, minimum and mean air temperature | °C |
| `dew` | Dew point temperature | °C |
| `humidity` | Relative humidity | % |
| `precip` | Precipitation | mm |
| `precipcover` | Share of hours with precipitation | % |
| `snow` | Snowfall | cm |
| `windspeed` | Wind speed | km h⁻¹ |
| `winddir` | Wind direction | degrees |
| `pressure` | Sea-level pressure | hPa |
| `cloudcover` | Cloud cover | % |
| `moonphase` | Moon phase | fraction of cycle |
| `conditions` | Text summary of the day's weather (not used) | — |
| `soiltemp01`, `soiltemp04`, `soiltemp10` | Soil temperature, 0–0.1, 0.1–0.4 and 0.4–1.0 m | °C |
| `soilmoisture01`, `soilmoisture04`, `soilmoisture10` | Soil moisture, same layers | mm |
| `soilmoisturevol01`, `soilmoisturevol04`, `soilmoisturevol10` | Volumetric soil moisture, same layers | m³ m⁻³ |
| `evapotranspiration` | Reference evapotranspiration (Visual Crossing `et0`) | mm d⁻¹ |
| `shortwave_radiation` | Solar (shortwave) radiation | MJ m⁻² d⁻¹ |
| `PAR` | Photosynthetically active radiation, 0.45 × daily mean solar radiation | W m⁻² |
| `gdd` | Growing degree days, base 10 °C, from daily maximum and minimum temperature | °C d |

Every weather variable except `conditions` also has `_trend`, `_seasonal` and `_residual` columns: its STL components.

**STL decomposition.** Each county's full 2016–2022 series of each variable is decomposed separately, with a period
of 365 days and a seasonal smoother spanning 91 cycles. See Methods, Data Preparation, which also explains why the
components use data from both sides of each day.

**Not used in the models:** `conditions`, `precipcover`, `winddir`, `cloudcover`, `moonphase`, the volumetric soil
moisture variables (and their components), and the level I ecoregion columns. The feature notebook drops them first.

## Lookup files in `data/`

| File | Columns |
|---|---|
| `county_fips.csv` | `County` ("County name, ST"), `FIPS`. The 143 study counties |
| `ecoregion_mapping.csv` | `FIPS`, `latitude`, `longitude` (population center), `NA_L2NAME`, `NA_L1NAME` (EPA ecoregions); 144 counties, Honolulu without an ecoregion |
| `pilot_fips.csv` | `FIPS`, `NA_L2CODE`, `NA_L2NAME`, `ecoregion_size` (study counties in that ecoregion). The 19 counties used to choose the model set |
| `FIPS_and_LatLongs.csv` | Tab-separated; `FIPS` and `LatLong` ("lat,lon" of the population center), three counties per row separated by `|` (one Visual Crossing request per row); 144 counties |

## Files the scripts write (`outputs/ACF_RnR/`)

| File | Contents |
|---|---|
| `lagged_and_ewma_features_dataset.csv` | All candidate features: lags (`_lag`, `_lag1`…), exponentially weighted moving averages (`_ewma`, ending the day before), interaction terms (`A_x_B`), annual harmonics (`sin_annual`, `cos_annual`) |
| `feature_importances_{xgb,rf}_per_fips_{raw,seasonal,residual}_fast.csv` | Per county and feature: importance on each of five held-out blocks of 2016 (`importance_fold_1`…`_5`), mean normalized importance, number of folds in the top 10 |
| `{xgb,rf}_test_set_performance_*_fast.csv` | Per county: held-out R² and RMSE of the importance models |
| `top10_share_*.csv`, `ensemble_feature_importances_per_fips_*.csv` | Feature rankings pooled over counties |
| `final_modeling_df_{RAW,SEASONAL,RESIDUAL}_RnR.csv` | Modelling files: identifiers, the three `Intensity` columns, and every predictor at least one county uses |
| `final_features_by_fips_{RAW,SEASONAL,RESIDUAL}_RnR.csv` | Per county: `feature`, `group` (H harmonics, L lagged intensity, X interactions, M meteorological), `rank` and `top10_share` (M only), `ranking_from` (the county's own ranking or the pooled fallback) |
| `outputs_forward/<run>/fips_results/<FIPS>_predictions.csv` | Per county and day: `set` (train, test = 2021, holdout = 2022), `y_true`, each model's prediction (`lightgbm`, `catboost`, `elastic_net`), the quantiles (`*_q10`, `*_q50`, `*_q90`), `ensemble`, and the reference forecasts (`climatology`, `persistence_lag1`, `persistence_lag7`) |
| `outputs_forward/<run>/fips_results/<FIPS>_summary.json` | Per county: metrics (R², RMSE, MAE, skill over climatology and persistence) per model and set, tuned hyperparameters, ensemble weights, predictors used |
| `outputs_forward/<run>/run_metadata.json` | The run's settings |
| `outputs_forward/all_runs_summary_rnr_old_stl.csv` | One row per county and run, with every metric |

Run folder names are `<target>_<inputs>[_<scale>]_forward_rnr_old_stl[_pollen_wk]`, e.g. `raw_HM_forward_rnr_old_stl`
or `seasonal_HMX_forward_rnr_old_stl`.
