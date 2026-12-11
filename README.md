# aftershock-ml

Can a neural network tell **where aftershocks will occur** from the stress change of the mainshock? This project explores that question step by step alongside the DeepLearning.AI Deep Learning Specialization. The first four notebooks implement models, gradients, and metrics in NumPy. The optimization notebook ports the small ReLU network to TensorFlow/Keras.

The first case study is the **5 April 2024 Mw 4.8 Tewksbury, New Jersey, earthquake**, a well-recorded sequence in the interior of a continent. It repeats the test of DeVries et al. (2018) and Mignan & Broccardo (2019), where one neuron matched a deep network on global data, on a single sequence with careful validation.

Author: Victor T. Olawoyin (Boston College / Weston Observatory)

## Results

Each 0.5 km cell of a 12 × 12 × 8 km volume around the rupture is one example: five features from the mainshock's static stress change, and a label saying whether the cell hosted at least one aftershock. Models are compared by ROC AUC on held-out 2 km blocks, with 95% block-bootstrap intervals; model choices (sizes, depths) are made by block cross-validation inside the training cells, so the test set is used once.

| Notebook | Model | Test ROC AUC (95% interval) |
|---|---|---|
| [`01_one_neuron_baseline`](notebooks/01_one_neuron_baseline.ipynb) | ΔCFS only, one neuron | 0.60 (0.43–0.74) |
| | Distance to rupture only | 0.82 (0.71–0.88) |
| | All five features, one neuron | 0.81 (0.70–0.88) |
| [`02_one_hidden_layer`](notebooks/02_one_hidden_layer.ipynb) | One tanh hidden layer (n_h = 2) | 0.84 (0.76–0.89) |
| [`03_deep_network`](notebooks/03_deep_network.ipynb) | Deep ReLU networks, 1–4 hidden layers; `[5, 4, 1]` chosen | **0.84 (0.76–0.89)** |
| [`04_regularization`](notebooks/04_regularization.ipynb) | Deep network `[5, 32, 16, 8, 4, 1]` with L2 or dropout; L2 λ = 30 chosen | 0.84 (0.75–0.89) |
| [`06_tensorflow_adam`](notebooks/06_tensorflow_adam.ipynb) | Keras `[5, 4, 1]` with mini-batch Adam | 0.846 (0.764–0.898) |

**What the networks learned**
- **Distance to the rupture is the best single predictor**; the signed Coulomb stress change (ΔCFS) alone is weak (0.60).
- **The size of the stress change matters more than its sign.** With a hidden layer, ΔCFS alone rises from 0.60 to 0.79: the fraction of cells with aftershocks is V-shaped in ΔCFS (55% below −0.3 MPa, 67% above +0.3 MPa, ~2% near zero). At a given size, a positive sign still roughly doubles the rate.
- **One small hidden layer gives a small but real gain** (+0.03 AUC over one neuron; significant for the ReLU network, borderline for the tanh one). **More layers add nothing**, and they begin to overfit: train AUC rises with depth while test AUC stays flat.
- **Regularization cures overfitting but adds no skill.** L2 and dropout close the deep network's train–validation gap (0.14 → 0.015 with L2, λ = 30) and rescue its hardest cross-validation fold (0.62 → 0.72), but the regularized network only matches the small one (−0.008, 95%: −0.021 to +0.004).
- **Initialization matters** in deep networks: with `randn × 0.01` weights the deepest network stalls at the cost of predicting the average rate; He initialization fixes it.
- **The TensorFlow port reproduces the NumPy benchmark closely.** Adam reached 0.846 test AUC versus 0.842 for the NumPy network. The paired gain was small (+0.003, 95% interval +0.000 to +0.008, rounded).
- The limit is the **information in five static-stress features from one sequence**, not the model: no network, however large or regularized, fits even the training cells beyond an AUC of about 0.88. Further gains need new information: more sequences and the timing of aftershocks.

## Data

**Tewksbury**, built from published sources only (`data/raw/README.md`):
- **Slip model:** Han et al. (2024), digitized from their Fig. 4a, on their preferred fault plane (strike 13°, dip 45°, rake 172°), at the Beaucé et al. (2025) hypocentre.
- **Stresses:** elastic half-space, triangular dislocations (`cutde`; Nikkhoo & Walter 2015), E = 80 GPa, ν = 0.25.
- **Features:** ΔCFS on planes parallel to the fault (μ′ = 0.4), maximum shear-stress change, von Mises stress change, sum of |stress-change components|, distance to the nearest slipping element.
- **Labels:** Beaucé et al. (2025) catalogue, 74 days: 689 of 9,216 cells contain aftershocks.
- **Split:** checkerboard of 2 km × 2 km columns (train / test).

`data/tewksbury/` holds the model-ready arrays (`dataset.npz`) and the cell table (`cells.csv`). To rebuild them:

```bash
python scripts/make_features.py configs/tewksbury.json
```

The builder is driven entirely by a JSON config (slip models, catalogue, grid, receiver orientation), so other sequences only need a new config. It reads digitized slip grids, SRCMOD/USGS `.fsp` finite-fault files and uniform rectangular faults.

**Ridgecrest (2019, Mw 6.4 and 7.1), for the transfer test:** USGS finite-fault model of the Mw 7.1, a uniform-slip fault for the Mw 6.4, ComCat M ≥ 2.5 aftershocks for 355 days after the Mw 7.1, 2.5 km cells (9,288 cells, 491 with aftershocks): `data/ridgecrest/`, built with `configs/ridgecrest.json`. A first look already shows why the transfer test is interesting: the size of the stress change predicts aftershock cells in both sequences (|ΔCFS| AUC 0.77 and 0.78), but the signed ΔCFS on mainshock-parallel receivers works the opposite way at Ridgecrest (AUC 0.63 at Tewksbury, 0.31 at Ridgecrest).

## How to run

```bash
conda env create -f environment.yml
conda activate aftershock-ml
jupyter lab notebooks/
```

Shared helpers (data loading, preprocessing, ROC AUC, block bootstrap, plots, baselines) are in `src/aftershock_utils.py`.

## Roadmap

1. Phase 1: one neuron (done)
2. Phase 1b: one hidden layer (done)
3. Phase 1c: deep networks (done)
4. Phase 2a: regularization, L2 and dropout (done)
5. Phase 2b: [TensorFlow and optimization](notebooks/06_tensorflow_adam.ipynb), comparing mini-batch gradient descent, momentum, and Adam with spatial block cross-validation (done)
6. Transfer test: train on Tewksbury, test on the 2019 Ridgecrest, California, sequence (dataset built: `data/ridgecrest/`); then other sequences
7. Later: neural point-process models of aftershock timing, compared with ETAS

## References

- Beaucé, E., Waldhauser, F., Schaff, D., Kim, W.-Y., & Kolawole, F. (2025). The 5 April 2024 Mw 4.8 Tewksbury, New Jersey, aftershock sequence resolved with machine-learning-enhanced detection methods. *Geophysical Research Letters*. doi:10.1029/2024GL113598. Data: doi:10.5281/zenodo.14058325
- DeVries, P. M. R., Viégas, F., Wattenberg, M., & Meade, B. J. (2018). Deep learning of aftershock patterns following large earthquakes. *Nature* 560, 632–634.
- Han, S., Kim, W.-Y., Park, J. Y., Seo, M.-S., & Kim, Y. (2024). Rupture model of the 5 April 2024 Tewksbury, New Jersey, earthquake based on regional Lg-wave data. *The Seismic Record* 4(3), 214–222. doi:10.1785/0320240020
- Mignan, A., & Broccardo, M. (2019). One neuron versus deep learning in aftershock prediction. *Nature* 574, E1–E3.
- Nikkhoo, M., & Walter, T. R. (2015). Triangular dislocation: an analytical, artefact-free solution. *Geophysical Journal International* 201(2), 1119–1141.

## License

Code: MIT (see `LICENSE`). If you use the data, please cite the sources above.
