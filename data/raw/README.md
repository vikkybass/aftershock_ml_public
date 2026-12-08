# Raw inputs

| File | Source | Included? |
|---|---|---|
| `han2024_fig4a_slip_digitized.csv` | Tewksbury slip distribution of Han et al. (2024), *The Seismic Record* 4(3), 214–222, doi:10.1785/0320240020, digitized from their Fig. 4a (nodal plane 1, strike 13°, dip 45°, rake 172°; 4 × 4 km grid of 0.1 km cells centred on the hypocentre; x along strike, z up dip, km). Rescaled to their seismic moment, 2.01 × 10¹⁶ N m, by `make_features.py`. | Yes (digitized for this project; please cite Han et al. 2024) |
| `beauce2025_tewksbury_catalog.csv` | Tewksbury aftershock catalogue of Beaucé et al. (2025), *GRL*, doi:10.1029/2024GL113598. Download from Zenodo, doi:10.5281/zenodo.14058325, and save the relocated catalogue here under this name (columns used: `origin_time`, `latitude`, `longitude`, `depth`). | No: download it from the source |
| `usgs_ffm_ci38457511_M7.1.fsp` | USGS NEIC finite-fault model of the 2019 Mw 7.1 Ridgecrest earthquake (Hayes), file `complete_inversion.fsp` from the ComCat event page `ci38457511` → Finite Fault. Single plane, strike 139°, dip 85°, 28 × 12 subfaults of 5 × 2.23 km. | Yes (US Government work) |
| `comcat_ridgecrest_aftershocks_M2.5_2019-2020.csv` | USGS ComCat catalogue, M ≥ 2.5, 4 Jul 2019 – 27 Jun 2020, 35.3–36.3° N, 118.1–117.1° W. | Yes (US Government work) |
| `ridgecrest_class_source.json` | Uniform-slip fault traces for both Ridgecrest events, fitted to the ComCat aftershock bands, with rupture lengths from DuRoss et al. (2020, *BSSA* 110(4)) and slip from the ComCat moments (μ = 32 GPa). Only the Mw 6.4 fault is used (there is no USGS finite-fault model for it); its trace is copied into `configs/ridgecrest.json`. | Yes |

The model-ready datasets built from these files are in `data/<sequence>/` and are enough to run every notebook. Rebuild one with `python scripts/make_features.py configs/<sequence>.json`.
