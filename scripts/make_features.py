"""
make_features.py - build a model-ready dataset for one aftershock sequence:
"which grid cells around the rupture host aftershocks?"

    python scripts/make_features.py configs/tewksbury.json [--check-okada]

Everything comes from the JSON config: the published slip model, the published
aftershock catalogue, the grid and the receiver orientation. Nothing else is read.

Each grid cell is one EXAMPLE with 5 FEATURES:
  0 dcfs        Coulomb stress change on receiver planes (MPa; receiver strike/dip/rake
                and effective friction mu' from the config)
  1 max_shear   maximum shear-stress change, (s1 - s3) / 2 of the stress-change tensor (MPa)
  2 von_mises   sqrt(3 J2) of the stress-change tensor (MPa)
  3 ms          sum of |components| of the 6 independent tensor terms (MPa)
                (the "MS" metric of DeVries et al. 2018 / Mignan & Broccardo 2019)
  4 dist_km     distance from the cell centre to the nearest slipping source element (km)
Label y = 1 if the cell contains >= 1 catalogue aftershock in the time window, else 0
(also y_early / y_late, split at config["split_days"]).

Stresses: triangular dislocations in an elastic half-space (cutde; Nikkhoo & Walter 2015).
Frame: x east, y north (km) from the mainshock epicentre, z up (km); depth positive down
in the output table.

Outputs (data/<name>/):
  cells.csv      one row per cell: centre, features, labels, block id
  dataset.npz    X_train (5, m_train), Y_train (1, m_train), X_test, Y_test, feature_names
Split: checkerboard of block_km x block_km columns (train 0, test 1), so neighbouring
cells, which share aftershock clusters, are never split between training and testing.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FEATURES = ["dcfs", "max_shear", "von_mises", "ms", "dist_km"]
KM_PER_DEG_LAT = 111.195


# ---------------------------------------------------------------- geometry
def fault_vectors(strike, dip):
    """Unit along-strike, up-dip and upward-normal vectors (E, N, Up)."""
    f, d = np.radians(strike), np.radians(dip)
    s = np.array([np.sin(f), np.cos(f), 0.0])
    h = np.array([np.cos(f), -np.sin(f), 0.0])                  # horizontal, down-dip direction
    up = -h * np.cos(d) + np.array([0.0, 0.0, np.sin(d)])
    n = h * np.sin(d) + np.array([0.0, 0.0, np.cos(d)])
    return s, up, n


def to_local_km(lat, lon, lat0, lon0):
    """Equirectangular projection about (lat0, lon0): x east, y north, km."""
    x = (np.asarray(lon) - lon0) * KM_PER_DEG_LAT * np.cos(np.radians(lat0))
    y = (np.asarray(lat) - lat0) * KM_PER_DEG_LAT
    return x, y


# ---------------------------------------------------------------- slip models
def source_plane_grid(cfg, hypo_km, mu):
    """Slip on square cells of a planar grid, coordinates along strike / up dip (km)
    relative to the hypocentre (e.g. a digitized figure). Returns triangles (m) and
    slip vectors (strike-slip, dip-slip, opening) in m, as cutde expects."""
    sm = cfg["slip_model"]
    H = pd.read_csv(os.path.join(ROOT, sm["file"]))
    H = H[H[sm["slip_col"]] > sm.get("min_fraction", 0.0) * H[sm["slip_col"]].max()].copy()
    dx = sm["cell_km"]
    slip = H[sm["slip_col"]].values
    if "M0" in cfg["mainshock"]:                                  # rescale to the published moment
        slip = slip * cfg["mainshock"]["M0"] / (mu * slip.sum() * (dx * 1e3) ** 2)
    s, up, _ = fault_vectors(sm["strike"], sm["dip"])
    rk = np.radians(sm["rake"])
    tris, vec = [], []
    for a, b, u in zip(H[sm["along_strike_col"]].values, H[sm["up_dip_col"]].values, slip):
        c = hypo_km + a * s + b * up
        A, B = c - dx / 2 * s - dx / 2 * up, c + dx / 2 * s - dx / 2 * up
        C, D = c + dx / 2 * s + dx / 2 * up, c - dx / 2 * s + dx / 2 * up
        v = [u * np.cos(rk), u * np.sin(rk), 0.0]
        tris += [[A, B, C], [A, C, D]]
        vec += [v, v]
    info = dict(n_cells=len(H), max_slip_m=float(slip.max()),
                moment_Nm=float(mu * slip.sum() * (dx * 1e3) ** 2))
    return np.array(tris) * 1e3, np.array(vec), info


SLIP_READERS = {"plane_grid": source_plane_grid}      # add "fsp" (SRCMOD / USGS) for Ridgecrest


# ---------------------------------------------------------------- stresses
def stress_tensors(obs_km, tris, slip, E, nu):
    """Stress-change tensors (Pa, tension positive), shape (n, 3, 3)."""
    import cutde.halfspace as HS
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    obs = np.ascontiguousarray(np.asarray(obs_km, float) * 1e3)
    e = HS.strain_free(obs, tris, slip, nu)                       # (n, 6): xx yy zz xy xz yz
    S = np.zeros((len(obs), 3, 3))
    for k, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
        S[:, i, j] = S[:, j, i] = 2 * mu * e[:, k]
    S[:, [0, 1, 2], [0, 1, 2]] += (lam * (e[:, 0] + e[:, 1] + e[:, 2]))[:, None]
    return S


def coulomb(S, strike, dip, rake, mu_eff):
    """dCFS = dtau (rake direction) + mu' dsigma_n (tension +), MPa."""
    s, up, n = fault_vectors(strike, dip)
    u = np.cos(np.radians(rake)) * s + np.sin(np.radians(rake)) * up
    t = S @ n
    return ((t @ u) + mu_eff * (t @ n)) / 1e6


def okada_check(E, nu, strike, dip, rake):
    """Compare cutde with Okada (1992) DC3D for one rectangle (needs okada_wrapper)."""
    from okada_wrapper import dc3dwrapper
    mu = E / (2 * (1 + nu)); lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    alpha = (lam + mu) / (lam + 2 * mu)
    ctr = np.array([1.0, 1.0, -4.5]); L, W, u = 1.0, 0.8, 0.2
    s, up, n = fault_vectors(strike, dip)
    A, B = ctr - L * s - W * up, ctr + L * s - W * up
    C, D = ctr + L * s + W * up, ctr - L * s + W * up
    v = [u * np.cos(np.radians(rake)), u * np.sin(np.radians(rake)), 0.0]
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-3, 5, 400), rng.uniform(-3, 5, 400), -rng.uniform(0.5, 9, 400)]
    P = P[np.abs((P - ctr) @ n) > 0.2][:80]
    Sc = stress_tensors(P, np.array([[A, B, C], [A, C, D]]) * 1e3, np.array([v, v]), E, nu)
    R = np.array([s, np.cross([0, 0, 1], s), [0, 0, 1]])          # rows: Okada axes in E, N, U
    So = []
    for p in P:
        q = R @ ((p - np.r_[ctr[:2], 0]) * 1e3)
        _, _, g = dc3dwrapper(alpha, list(q), -ctr[2] * 1e3, dip, [-L * 1e3, L * 1e3],
                              [-W * 1e3, W * 1e3], [v[0], v[1], 0.0])
        e = 0.5 * (g + g.T)
        So.append(R.T @ (lam * np.trace(e) * np.eye(3) + 2 * mu * e) @ R)
    err = np.abs(Sc - np.array(So)).max() / np.abs(np.array(So)).max()
    print(f"cutde vs Okada DC3D: max relative error {err:.1e} over {len(P)} points")
    assert err < 1e-4, "cutde and Okada disagree"


# ---------------------------------------------------------------- main
def build(cfg, check_okada=False):
    E, nu = cfg["elastic"]["E_Pa"], cfg["elastic"]["nu"]
    mu = E / (2 * (1 + nu))
    ms = cfg["mainshock"]
    lat0, lon0 = ms["lat"], ms["lon"]
    hypo = np.array([0.0, 0.0, -ms["depth_km"]])                  # epicentre is the origin
    rc = cfg["receiver"]
    if check_okada:
        okada_check(E, nu, rc["strike"], rc["dip"], rc["rake"])

    tris, slip, info = SLIP_READERS[cfg["slip_model"]["format"]](cfg, hypo, mu)
    print(f"source: {info['n_cells']} cells, max slip {info['max_slip_m']:.2f} m, "
          f"M0 {info['moment_Nm']:.2e} N m")

    g = cfg["grid"]; dx = g["cell_km"]
    xs = np.arange(g["x_km"][0], g["x_km"][1], dx) + dx / 2
    ys = np.arange(g["y_km"][0], g["y_km"][1], dx) + dx / 2
    zs = np.arange(g["depth_km"][0], g["depth_km"][1], dx) + dx / 2
    GX, GY, GZ = np.meshgrid(xs, ys, zs, indexing="ij")
    P = np.c_[GX.ravel(), GY.ravel(), -GZ.ravel()]
    print(f"cells: {len(P)} ({len(xs)} x {len(ys)} x {len(zs)}, {dx} km)")

    S = stress_tensors(P, tris, slip, E, nu)
    dcfs = coulomb(S, rc["strike"], rc["dip"], rc["rake"], rc["mu_eff"])
    ev = np.linalg.eigvalsh(S) / 1e6
    max_shear = (ev[:, 2] - ev[:, 0]) / 2
    dev = S / 1e6 - np.trace(S, axis1=1, axis2=2)[:, None, None] / 3e6 * np.eye(3)
    von_mises = np.sqrt(1.5 * np.einsum("nij,nij->n", dev, dev))
    ms_sum = sum(np.abs(S[:, i, j]) for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]) / 1e6
    centres = tris.mean(axis=1) / 1e3
    dist = np.array([np.min(np.linalg.norm(centres - p, axis=1)) for p in P])

    # labels from the catalogue
    c = cfg["catalogue"]
    A = pd.read_csv(os.path.join(ROOT, c["file"]))
    t0 = pd.Timestamp(ms["time"])
    A["days"] = (pd.to_datetime(A[c["time_col"]]) - t0).dt.total_seconds() / 86400
    A = A[(A.days > 0) & (A.days <= c["window_days"])]
    A["x"], A["y"] = to_local_km(A[c["lat_col"]], A[c["lon_col"]], lat0, lon0)
    A["z"] = A[c["depth_col"]]
    inside = ((A.x >= g["x_km"][0]) & (A.x < g["x_km"][1]) & (A.y >= g["y_km"][0]) &
              (A.y < g["y_km"][1]) & (A.z >= g["depth_km"][0]) & (A.z < g["depth_km"][1]))
    print(f"aftershocks in window: {len(A)}, inside the volume: {inside.sum()}")
    A = A[inside]
    idx = np.ravel_multi_index((((A.x - g["x_km"][0]) // dx).astype(int),
                                ((A.y - g["y_km"][0]) // dx).astype(int),
                                ((A.z - g["depth_km"][0]) // dx).astype(int)), GX.shape)
    n_all = np.bincount(idx, minlength=len(P))
    early = A.days.values <= cfg["split_days"]
    n_early = np.bincount(idx[early], minlength=len(P))
    n_late = np.bincount(idx[~early], minlength=len(P))

    b = g["block_km"]
    block = ((np.floor((P[:, 0] - g["x_km"][0]) / b) + np.floor((P[:, 1] - g["y_km"][0]) / b)) % 2).astype(int)
    T = pd.DataFrame(dict(x_km=P[:, 0], y_km=P[:, 1], depth_km=-P[:, 2], dcfs=dcfs, max_shear=max_shear,
                          von_mises=von_mises, ms=ms_sum, dist_km=dist, n_events=n_all,
                          y_all=(n_all > 0).astype(int), y_early=(n_early > 0).astype(int),
                          y_late=(n_late > 0).astype(int), block=block))

    out = os.path.join(ROOT, "data", cfg["name"])
    os.makedirs(out, exist_ok=True)
    T.to_csv(os.path.join(out, "cells.csv"), index=False)
    X = T[FEATURES].values.T
    Y = T.y_all.values[None, :]
    tr, te = block == 0, block == 1
    np.savez(os.path.join(out, "dataset.npz"), X_train=X[:, tr], Y_train=Y[:, tr],
             X_test=X[:, te], Y_test=Y[:, te], feature_names=np.array(FEATURES))
    print(f"positive cells: {T.y_all.sum()} of {len(T)} ({100 * T.y_all.mean():.1f}%); "
          f"train {tr.sum()} ({Y[:, tr].sum()} positive), test {te.sum()} ({Y[:, te].sum()} positive)")
    print(T[FEATURES].describe().round(3).to_string())
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("config", help="path to a JSON config, e.g. configs/tewksbury.json")
    ap.add_argument("--check-okada", action="store_true", help="benchmark cutde against Okada (needs okada_wrapper)")
    args = ap.parse_args()
    with open(args.config) as f:
        build(json.load(f), args.check_okada)
