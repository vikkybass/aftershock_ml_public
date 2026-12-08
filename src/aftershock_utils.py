"""
aftershock_utils.py - shared helpers for the aftershock-ml notebooks
(data loading, preprocessing, ROC AUC, block bootstrap, plots, the Phase 1 and 1b baselines).
numpy / pandas / matplotlib only.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FEATURES = ["dcfs", "max_shear", "von_mises", "ms", "dist_km"]


# ------------------------------------------------------------------ data
def load_data(data_dir="../data/tewksbury"):
    """Raw arrays (X: (5, m), Y: (1, m)) for train and test, and the cell tables with coordinates."""
    d = np.load(os.path.join(data_dir, "dataset.npz"))
    cells = pd.read_csv(os.path.join(data_dir, "cells.csv"))
    train_cells = cells[cells.block == 0].reset_index(drop=True)
    test_cells = cells[cells.block == 1].reset_index(drop=True)
    assert np.allclose(train_cells[FEATURES].values.T, d["X_train"])
    assert np.allclose(test_cells[FEATURES].values.T, d["X_test"])
    return d["X_train"], d["Y_train"], d["X_test"], d["Y_test"], cells, train_cells, test_cells


def log_transform(X):
    """Signed log for dCFS (row 0), log10 for the positive stress metrics (rows 1-3), distance unchanged."""
    assert np.all(X[1:4, :] > 0), "rows 1-3 must be positive before log10"
    L = X.copy()
    L[0, :] = np.sign(X[0, :]) * np.log10(1 + np.abs(X[0, :]) / 0.01)
    L[1:4, :] = np.log10(X[1:4, :])
    return L


def standardize(train, *others):
    """Standardize rows with the TRAINING mean and std; returns (train_std, *others_std, mu, sigma)."""
    mu = train.mean(axis=1, keepdims=True)
    sigma = train.std(axis=1, keepdims=True)
    return ((train - mu) / sigma, *[(o - mu) / sigma for o in others], mu, sigma)


# ------------------------------------------------------------------ scores
def roc_auc(y, score):
    """ROC AUC (Mann-Whitney, ties share an average rank)."""
    y = np.asarray(y).ravel().astype(bool)
    r = pd.Series(np.asarray(score, float).ravel()).rank().values
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def roc_curve(y, score):
    """False and true positive rates, highest score first."""
    y = np.asarray(y).ravel().astype(bool)
    order = np.argsort(-np.asarray(score, float).ravel(), kind="mergesort")
    tp, fp = np.cumsum(y[order]), np.cumsum(~y[order])
    return np.r_[0, fp / (~y).sum()], np.r_[0, tp / y.sum()]


def block_ids(cell_table, size_km=2.0):
    """One id per size_km x size_km column of cells (all depths), as in the checkerboard split."""
    x0 = cell_table.x_km.min() - 0.25
    y0 = cell_table.y_km.min() - 0.25
    return (np.floor((cell_table.x_km - x0) / size_km).astype(int) * 1000 +
            np.floor((cell_table.y_km - y0) / size_km).astype(int)).values


def block_bootstrap(Y, scores, blocks, n_boot=1000, seed=0):
    """Resample whole blocks; returns {name: array of AUCs} for a dict of score arrays (1, m)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(blocks)
    members = [np.where(blocks == k)[0] for k in ids]
    y = np.asarray(Y).ravel()
    out = {k: [] for k in scores}
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
        if y[idx].sum() == 0:
            continue
        for k, s in scores.items():
            out[k].append(roc_auc(y[idx], np.asarray(s).ravel()[idx]))
    return {k: np.array(v) for k, v in out.items()}


# ------------------------------------------------------------------ Phase 1 baseline
def train_logistic(X, Y, num_iterations=3000, learning_rate=0.5):
    """Phase 1 one-neuron model (logistic regression by gradient descent). Returns (w, b)."""
    m = X.shape[1]
    w, b = np.zeros((X.shape[0], 1)), 0.0
    for _ in range(num_iterations):
        A = 1 / (1 + np.exp(-(w.T @ X + b)))
        w -= learning_rate * (X @ (A - Y).T) / m
        b -= learning_rate * np.sum(A - Y) / m
    return w, b


def logistic_proba(w, b, X):
    return 1 / (1 + np.exp(-(w.T @ X + b)))


# ------------------------------------------------------------------ plots
def plot_boundary(proba_fn, X2, Y, xlabel, ylabel, ax=None, title="", levels=21):
    """Predicted probability over a 2-feature plane (standardized units), with the cells on top.
    proba_fn takes a (2, n) array and returns (1, n) probabilities."""
    ax = ax or plt.gca()
    x0, x1 = np.percentile(X2[0], [0.5, 99.5]); y0, y1 = np.percentile(X2[1], [0.5, 99.5])
    xx, yy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
    P = np.asarray(proba_fn(np.vstack([xx.ravel(), yy.ravel()]))).reshape(xx.shape)
    cf = ax.contourf(xx, yy, P, levels=levels, cmap="viridis")
    y = np.asarray(Y).ravel().astype(bool)
    ax.scatter(X2[0, ~y], X2[1, ~y], s=2, c="w", alpha=0.25, label="no aftershock")
    ax.scatter(X2[0, y], X2[1, y], s=6, c="r", alpha=0.8, label="aftershock cell")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(loc="upper right", fontsize=7, markerscale=2)
    return cf


# ------------------------------------------------------------------ Phase 1b model (for comparisons)
def train_one_hidden(X, Y, n_h=2, num_iterations=5000, learning_rate=1.2, seed=0):
    """Phase 1b network: one tanh hidden layer of n_h units, sigmoid output (same as nn_model in notebook 02).
    Returns the parameter dictionary."""
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((n_h, X.shape[0])) * 0.01
    b1 = np.zeros((n_h, 1))
    W2 = rng.standard_normal((1, n_h)) * 0.01
    b2 = np.zeros((1, 1))
    m = X.shape[1]
    for _ in range(num_iterations):
        A1 = np.tanh(W1 @ X + b1)
        A2 = 1 / (1 + np.exp(-(W2 @ A1 + b2)))
        dZ2 = A2 - Y
        dZ1 = (W2.T @ dZ2) * (1 - A1 ** 2)
        W2 -= learning_rate * (dZ2 @ A1.T) / m
        b2 -= learning_rate * dZ2.sum(axis=1, keepdims=True) / m
        W1 -= learning_rate * (dZ1 @ X.T) / m
        b1 -= learning_rate * dZ1.sum(axis=1, keepdims=True) / m
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def one_hidden_proba(parameters, X):
    p = parameters
    return 1 / (1 + np.exp(-(p["W2"] @ np.tanh(p["W1"] @ X + p["b1"]) + p["b2"])))
