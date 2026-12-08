# Raw inputs

| File | Source | Included? |
|---|---|---|
| `han2024_fig4a_slip_digitized.csv` | Slip distribution of Han et al. (2024), *The Seismic Record* 4(3), 214–222, doi:10.1785/0320240020, digitized from their Fig. 4a (nodal plane 1, strike 13°, dip 45°, rake 172°; 4 × 4 km grid of 0.1 km cells centred on the hypocentre; x along strike, z up dip, km). Rescaled to their seismic moment, 2.01 × 10¹⁶ N m, by `make_features.py`. | Yes (digitized for this project; please cite Han et al. 2024) |
| `beauce2025_tewksbury_catalog.csv` | Aftershock catalogue of Beaucé et al. (2025), *GRL*, doi:10.1029/2024GL113598. Download from Zenodo, doi:10.5281/zenodo.14058325, and save the relocated catalogue here under this name (columns used: `origin_time`, `latitude`, `longitude`, `depth`). | No: download it from the source |

The model-ready datasets built from these files are in `data/<sequence>/` and are enough to run every notebook.
