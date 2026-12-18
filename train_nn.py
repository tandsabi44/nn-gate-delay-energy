# -*- coding: utf-8 -*-
"""
Neural-network surrogate models for logic-gate delay and energy (PyTorch).

One network per gate (inv, nand2, nor2, xor2), each with:
    inputs  : wn, beta, l, vdd, slew, freq, cload, temp        (8)
    outputs : tphl, tplh, energy_cycle  [+ p_leak if enabled]
    derived : tpd = (tphl + tplh) / 2   (always consistent with the two edges)

[EDGE-START] Optional delay target (setting EDGE_START_TARGET): the network learns
    T = delay + 0.625 * slew, the time from the START of the input ramp to the
    output's 50% crossing, instead of the usual 50%-to-50% delay. T never comes
    near zero, so the slow-input / tiny-delay cases become a smooth function.
    Predictions are converted back to ordinary 50%-to-50% delays before any
    metric, table, plot or saved prediction, so all reported numbers keep the
    standard definition. Search this file for "[EDGE-START]" to see every place
    it is implemented.

Data:
    ptm45v5_<gate>.csv       -> split into train / validation  (70 : 15 of total)
    ptm45v5_test_<gate>.csv  -> independent test set           (~15 of total)
    Only rows with status == "ok" are used.

[SIZE-STUDY] Training-set size study (setting TRAIN_SIZES): trains every gate
    several times in one go, each time on a smaller part of the training set,
    with validation and test sets unchanged. Each size gets its own folder
    nn_results/n<size>/, and the combined results go to nn_results/size_study.csv
    and nn_results/size_study.png. Set TRAIN_SIZES = None for a normal single run.
    Search this file for "[SIZE-STUDY]" to see every place it is implemented.

[ENSEMBLE] Seed ensemble (setting ENSEMBLE): instead of keeping only the seed
    with the best validation loss, the predictions of all seeds are averaged
    (in log space = geometric mean). The spread between seeds is saved as an
    uncertainty estimate for every test point. Search for "[ENSEMBLE]".

[LBFGS] L-BFGS fine-tuning (setting LBFGS_ITERS): after Adam, every network is
    trained further with full-batch L-BFGS in 64-bit precision. The fine-tuned
    weights are kept only if the validation loss improves. Search for "[LBFGS]".

[EXTRA-DATA] Extra training data (setting EXTRA_TRAIN_FILE): rows from a
    second, separately generated file are added to the TRAINING set only. The
    validation and test sets stay exactly the same, so results remain
    comparable with every earlier run. Search for "[EXTRA-DATA]".

[EXTRAPOLATION] Extrapolation test (setting EXTRAP): training and validation
    rows beyond a threshold of one input are removed; the test set is kept
    whole, so the model is scored on points inside AND outside the range it was
    trained on. Search "[EXTRAPOLATION]".

[EXPERIMENTS] Several training configurations in one go (setting EXPERIMENTS):
    each entry changes some settings, trains all gates into its own folder
    nn_results.../<name>/, and the results are combined in experiments.csv.
    Used for a clean ladder in which each step changes exactly one thing.
    Search for "[EXPERIMENTS]".

    Every run reports four variants side by side (ablation, file variants.csv):
    best seed / ensemble, each with Adam only and with Adam + L-BFGS.

How to run in Spyder:
    Put this file next to the CSV files and run it cell by cell (Ctrl+Enter)
    or all at once (F5). Plots appear in the Plots pane. Results, models and
    figures are written to the folder "nn_results" next to this script
    (in a subfolder per size when TRAIN_SIZES is a list).

Requires: numpy, pandas, matplotlib, torch  (install "pytorch" via Anaconda Navigator)
"""

# %% ========================================================================
# 0. SETTINGS -- edit these
# ===========================================================================
import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

GATES = ["inv", "nand2", "nor2", "xor2"]
TRAIN_FILE = "ptm45v5_{gate}.csv"          # train + validation data
TEST_FILE = "ptm45v5_test_{gate}.csv"      # independent test data
# [EXTRA-DATA] 1/3: extra TRAINING rows from another generator run (None = off).
# Generated with a different seed; their sample_ids get EXTRA_ID_OFFSET added so
# they cannot be confused with the original ones (e.g. in worst_predictions.csv).
EXTRA_TRAIN_FILE = None                     # e.g. "ptm45v5_extra_{gate}.csv"
EXTRA_ID_OFFSET = 100000
# [EXTRAPOLATION] 1/3: hold out part of one input's range from training AND
# validation, e.g. ("vdd", "<=", 0.7). None = off. Units as in the CSV files
# (V, degrees C, farads, ...). The test set is not filtered.
EXTRAP = None
OUT_DIR = HERE / "nn_results_extrapolation"

# Network
HIDDEN = [64, 64]               # hidden layer sizes
ACTIVATION = "silu"             # "silu", "tanh" or "relu"
INCLUDE_LEAKAGE = False         # True = also predict p_leak (4th output)

# [EDGE-START] 1/6: setting. True = learn delays measured from the START of the
# input ramp (delay + EDGE_START_FRACTION * slew) instead of 50%-to-50% delays.
# The input ramp lasts slew/0.8 (slew is 10-90%), so its 50% point comes
# 0.5/0.8 = 0.625 * slew after it starts.
EDGE_START_TARGET = False
EDGE_START_FRACTION = 0.5 / 0.8
DELAY_TARGETS = ["tphl", "tplh"]

# Training
LEARNING_RATE = 1e-3            # starting learning rate
BATCH_SIZE = 128
MAX_EPOCHS = 10000              # upper limit; early stopping normally ends training first
PATIENCE = None                 # early stopping: epochs without validation improvement (None = off)
# Learning-rate scheduler: halve the learning rate when the validation loss has
# not improved for LR_PATIENCE epochs (must be well below PATIENCE).
USE_LR_SCHEDULER = False       # final model: constant learning rate, then L-BFGS
LR_FACTOR = 0.5
LR_PATIENCE = 300
MIN_LR = 1e-6
N_WORST = 10                    # rows per gate in the worst-predictions table
SEEDS = [0, 1, 2]               # one network trained per seed; best (by validation) is kept
SPLIT_SEED = 42                 # fixed train/validation split
VAL_FRACTION = 15 / 85          # 70:15 of the total -> 15/85 of the train+val file

# [SIZE-STUDY] 1/7: training-set sizes. None = normal single run on the full
# training set (results in nn_results/). A list = one full run per size, one
# after the other, with no need to restart the script; "all" = full training set.
# Smaller sets are nested: the 500-row set contains the 250-row set, and so on.
# Validation and test sets are the same for every size.
TRAIN_SIZES = None
SUBSET_SEED = 7                 # fixed order in which training rows are taken

# [ENSEMBLE] 1/6: True = the reported model is the average of all SEEDS;
# False = the single seed with the best validation loss (the old behaviour).
ENSEMBLE = True
# [LBFGS] 1/5: L-BFGS iterations after Adam (0 = off). Checked against the
# validation loss every LBFGS_CHUNK iterations; the best weights are kept.
LBFGS_ITERS = 2000
LBFGS_CHUNK = 50

# [EXPERIMENTS] 1/5: several training configurations, run one after another in
# one go (None = a single run with the settings above). Each entry: a folder
# name and the settings it changes; everything not listed keeps the value set
# above. Earlier use (folder nn_results_ladder): A = 3,000 epochs, B = 10,000
# epochs, both at a constant learning rate; B is the final training recipe,
# which is now the default above (constant rate, no early stopping, L-BFGS,
# ensemble). The weights with the best validation loss are always kept.
EXPERIMENTS = {
    # Extrapolation test: each holds out ~20% of one input's sampled range.
    # Earlier use (nn_results_bigdata): the 2x2 study, e.g.
    #   "h128_8k": {"HIDDEN": [128, 128], "EXTRA_TRAIN_FILE": "ptm45v5_extra_{gate}.csv"}
    "extrap_vdd_low":    {"EXTRAP": ("vdd", "<=", 0.70)},       # 0.6-1.1 V: bottom 20%
    "extrap_temp_high":  {"EXTRAP": ("temp", ">=", 92.0)},      # -40..125 C: top 20%
    "extrap_cload_high": {"EXTRAP": ("cload", ">=", 20e-15)},   # 0.5-50 fF (log): top 20%
}

# Inputs. LOG_INPUTS were sampled on a log scale, so they are log10-transformed.
INPUTS = ["wn", "beta", "l", "vdd", "slew", "freq", "cload", "temp"]
LOG_INPUTS = {"wn", "slew", "freq", "cload"}

TARGETS = ["tphl", "tplh", "energy_cycle"] + (["p_leak"] if INCLUDE_LEAKAGE else [])
# Quantities that are reported (tpd is derived from tphl and tplh)
REPORTED = ["tphl", "tplh", "tpd", "energy_cycle"] + (["p_leak"] if INCLUDE_LEAKAGE else [])
UNITS = {"tphl": ("ps", 1e12), "tplh": ("ps", 1e12), "tpd": ("ps", 1e12),
         "energy_cycle": ("fJ", 1e15), "p_leak": ("nW", 1e9)}

OUT_DIR.mkdir(exist_ok=True)


# %% ========================================================================
# 1. DATA: load, filter, split, scale
# ===========================================================================
def load_gate(gate, n_train="all"):
    """Return (train, val, test) DataFrames with only status == 'ok' rows.

    n_train: number of training rows to keep ("all" = every training row)."""
    trval = pd.read_csv(HERE / TRAIN_FILE.format(gate=gate))
    test = pd.read_csv(HERE / TEST_FILE.format(gate=gate))
    trval = trval[trval.status == "ok"].sort_values("sample_id").reset_index(drop=True)
    test = test[test.status == "ok"].sort_values("sample_id").reset_index(drop=True)
    rng = np.random.default_rng(SPLIT_SEED)
    idx = rng.permutation(len(trval))
    n_val = round(len(trval) * VAL_FRACTION)
    val, train = trval.iloc[idx[:n_val]], trval.iloc[idx[n_val:]]
    if EXTRA_TRAIN_FILE:
        # [EXTRA-DATA] 2/3: extra rows go to the training set only (after the split)
        extra = pd.read_csv(HERE / EXTRA_TRAIN_FILE.format(gate=gate))
        extra = extra[extra.status == "ok"].sort_values("sample_id").copy()
        extra["sample_id"] += EXTRA_ID_OFFSET
        clash = set(extra.sample_id) & (set(trval.sample_id) | set(test.sample_id))
        if clash:
            raise ValueError(f"{gate}: extra sample_ids clash with existing ones; raise EXTRA_ID_OFFSET")
        def key(df):    # inputs rounded to 10 significant digits (CSV round-off)
            return df[INPUTS].apply(lambda c: c.map(lambda v: float(f"{v:.10g}")))
        same = key(extra).merge(key(pd.concat([trval, test])), on=INPUTS, how="inner")
        if len(same):
            raise ValueError(f"{gate}: {len(same)} extra rows are identical to existing rows; use another seed")
        train = pd.concat([train, extra], ignore_index=True)
    if EXTRAP:
        # [EXTRAPOLATION] 2/3: drop the held-out range from training and validation
        train, val = train[~held_out(train)], val[~held_out(val)]
    if n_train != "all":
        # [SIZE-STUDY] 2/7: first n_train rows of a fixed shuffle (nested subsets)
        if n_train > len(train):
            raise ValueError(f"{gate}: asked for {n_train} training rows, only {len(train)} exist")
        order = np.random.default_rng(SUBSET_SEED).permutation(len(train))
        train = train.iloc[np.sort(order[:n_train])]
    return train.reset_index(drop=True), val.reset_index(drop=True), test


def held_out(df):
    """[EXTRAPOLATION] True for rows in the range held out by EXTRAP."""
    col, op, value = EXTRAP
    ops = {"<=": np.less_equal, ">=": np.greater_equal, "<": np.less, ">": np.greater}
    if op not in ops:
        raise ValueError(f"EXTRAP operator must be one of {list(ops)}")
    return ops[op](df[col].values, value)


def input_features(df):
    """Raw inputs -> feature matrix (log10 for log-sampled inputs)."""
    cols = [np.log10(df[c].values) if c in LOG_INPUTS else df[c].values for c in INPUTS]
    return np.column_stack(cols).astype(np.float64)


def delay_offset(df):
    """[EDGE-START] 2/6: time from the start of the input ramp to its 50% point (s)."""
    return EDGE_START_FRACTION * df["slew"].values.astype(np.float64)


def target_matrix(df):
    """Targets -> log10 (relative errors become absolute errors in log space)."""
    Y = df[TARGETS].values.astype(np.float64)
    if EDGE_START_TARGET:
        # [EDGE-START] 3/6: delays become edge-start times T = delay + 0.625*slew
        off = delay_offset(df)
        for j, t in enumerate(TARGETS):
            if t in DELAY_TARGETS:
                Y[:, j] = Y[:, j] + off
    return np.log10(Y)


class Scaler:
    """Standardize columns: (x - mean) / std, fitted on the training set only."""
    def fit(self, a):
        self.mean, self.std = a.mean(axis=0), a.std(axis=0)
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, a):
        return (a - self.mean) / self.std

    def inverse(self, a):
        return a * self.std + self.mean


# %% ========================================================================
# 2. MODEL + TRAINING (PyTorch)
# ===========================================================================
def make_model(n_in, n_out, hidden=None, activation=None):
    """Fully connected network; defaults to the HIDDEN / ACTIVATION settings."""
    import torch.nn as nn
    hidden = HIDDEN if hidden is None else hidden
    activation = ACTIVATION if activation is None else activation
    act = {"silu": nn.SiLU, "tanh": nn.Tanh, "relu": nn.ReLU}[activation]
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), act()]
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


def train_one(Xtr, Ytr, Xva, Yva, seed):
    """Train one network on scaled data. Returns (model, history dict)."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    xtr = torch.tensor(Xtr, dtype=torch.float32)
    ytr = torch.tensor(Ytr, dtype=torch.float32)
    xva = torch.tensor(Xva, dtype=torch.float32)
    yva = torch.tensor(Yva, dtype=torch.float32)

    model = make_model(Xtr.shape[1], Ytr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = torch.nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR)
        if USE_LR_SCHEDULER else None)

    best_val, best_state, best_epoch, wait = float("inf"), None, 0, 0
    hist = {"train": [], "val": [], "lr": []}
    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(xtr), generator=gen)
        tot = 0.0
        for i in range(0, len(xtr), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(xtr[b]), ytr[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(xva), yva).item()
        hist["train"].append(tot / len(xtr))
        hist["val"].append(v)
        hist["lr"].append(opt.param_groups[0]["lr"])
        if sched is not None:
            sched.step(v)
        if v < best_val:
            best_val, best_epoch, wait = v, epoch, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if PATIENCE is not None and wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    hist["best_epoch"], hist["best_val"] = best_epoch, best_val
    hist["epochs_run"], hist["stopped_early"] = len(hist["val"]), len(hist["val"]) < MAX_EPOCHS
    return model, hist


def predict_scaled(model, X):
    import torch
    model.eval()
    dtype = next(model.parameters()).dtype      # float32 (Adam) or float64 (L-BFGS)
    with torch.no_grad():
        return model(torch.tensor(X, dtype=dtype)).numpy().astype(np.float64)


def lbfgs_finetune(model, Xtr, Ytr, Xva, Yva):
    """[LBFGS] 2/5: full-batch L-BFGS after Adam, in 64-bit precision.

    Works on a copy; returns (fine-tuned copy, info). The copy starts from the
    Adam weights and only weights that LOWER the validation loss are kept, so
    the result is never worse on validation than Adam alone."""
    import copy
    import torch
    m = copy.deepcopy(model).double()
    xtr = torch.tensor(Xtr, dtype=torch.float64)
    ytr = torch.tensor(Ytr, dtype=torch.float64)
    xva = torch.tensor(Xva, dtype=torch.float64)
    yva = torch.tensor(Yva, dtype=torch.float64)
    loss_fn = torch.nn.MSELoss()

    def val_loss():
        m.eval()
        with torch.no_grad():
            return loss_fn(m(xva), yva).item()

    opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=LBFGS_CHUNK, history_size=50,
                            tolerance_grad=1e-12, tolerance_change=1e-15,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn(m(xtr), ytr)
        loss.backward()
        return loss

    val_start = val_loss()
    best_val, best_state, best_iter = val_start, copy.deepcopy(m.state_dict()), 0
    prev_train, done = None, 0
    while done < LBFGS_ITERS:
        m.train()
        opt.step(closure)
        done += LBFGS_CHUNK
        with torch.no_grad():
            train_loss = loss_fn(m(xtr), ytr).item()
        v = val_loss()
        if not (np.isfinite(v) and np.isfinite(train_loss)):
            break                              # diverged: keep the best weights so far
        if v < best_val:
            best_val, best_state, best_iter = v, copy.deepcopy(m.state_dict()), done
        if prev_train is not None and abs(prev_train - train_loss) <= 1e-12 * max(train_loss, 1e-30):
            break                              # converged: nothing changes any more
        prev_train = train_loss
    m.load_state_dict(best_state)
    return m, {"val_before": val_start, "val_after": best_val, "best_iter": best_iter,
               "iters_run": done, "improved": best_val < val_start}


def save_model(models, gate, xs, ys, hist, seed, out_dir):
    """[ENSEMBLE] 2/6: models is a list (all seeds for an ensemble, else one)."""
    import torch
    torch.save({
        "state_dicts": [mm.state_dict() for mm in models],
        "dtype": "float64" if next(models[0].parameters()).dtype == torch.float64 else "float32",
        "hidden": HIDDEN, "activation": ACTIVATION,
        "inputs": INPUTS, "log_inputs": sorted(LOG_INPUTS), "targets": TARGETS,
        # [EDGE-START] 5/6: saved so load_surrogate() converts back the same way
        "edge_start_target": EDGE_START_TARGET, "edge_start_fraction": EDGE_START_FRACTION,
        "delay_targets": DELAY_TARGETS,
        "x_mean": xs.mean.tolist(), "x_std": xs.std.tolist(),
        "y_mean": ys.mean.tolist(), "y_std": ys.std.tolist(),
        "seed": seed, "best_epoch": hist["best_epoch"],
    }, out_dir / "models" / f"{gate}.pt")


# %% ========================================================================
# 3. EVALUATION HELPERS
# ===========================================================================
def to_physical(Y_log, df):
    """log10 targets -> DataFrame of physical values incl. derived tpd.

    df: the rows the predictions belong to (needed for their input slew)."""
    d = pd.DataFrame(10 ** Y_log, columns=TARGETS)
    if EDGE_START_TARGET:
        # [EDGE-START] 4/6: back to ordinary 50%-to-50% delays: delay = T - 0.625*slew
        off = delay_offset(df)
        for t in DELAY_TARGETS:
            d[t] = d[t].values - off
    d["tpd"] = 0.5 * (d.tphl + d.tplh)
    return d


def metrics(true_df, pred_df):
    """Relative-error metrics per reported quantity."""
    rows = {}
    for q in REPORTED:
        t, p = true_df[q].values, pred_df[q].values
        ape = np.abs(p / t - 1)
        # [EDGE-START] a predicted delay can be <= 0 after the back-conversion;
        # clip it for the log-based 1-R2 only (APE above uses the true value)
        lt, lp = np.log10(t), np.log10(np.clip(p, 1e-18, None))
        one_minus_r2 = np.sum((lt - lp) ** 2) / np.sum((lt - lt.mean()) ** 2)
        rows[q] = {"MAPE_%": 100 * ape.mean(), "median_APE_%": 100 * np.median(ape),
                   "p95_APE_%": 100 * np.quantile(ape, 0.95), "max_APE_%": 100 * ape.max(),
                   "1-R2_log": one_minus_r2}
    return pd.DataFrame(rows).T


def linear_baseline(Xtr, Ytr, Xte):
    """Least-squares linear model in the same (log, standardized) feature space."""
    A = np.column_stack([Xtr, np.ones(len(Xtr))])
    W, *_ = np.linalg.lstsq(A, Ytr, rcond=None)
    return np.column_stack([Xte, np.ones(len(Xte))]) @ W


# %% ========================================================================
# 4. TRAIN ALL GATES
# ===========================================================================
def train_all_gates(n_train, out_dir):
    """Train every gate on n_train training rows; save models and results in out_dir.

    [SIZE-STUDY] 3/7: section 4 is a function so it can run once per training size.
    Returns (summary DataFrame, results, histories, predictions)."""
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    (out_dir / "predictions").mkdir(exist_ok=True)
    (out_dir / "histories").mkdir(exist_ok=True)
    results, histories, predictions, spreads = {}, {}, {}, {}
    summary_rows, variant_rows, log_rows = [], [], []
    t_all = time.time()

    for gate in GATES:
        train, val, test = load_gate(gate, n_train)
        print(f"\n=== {gate}: train {len(train)}, validation {len(val)}, test {len(test)}"
              f"  | hidden {HIDDEN}, edge-start target {'ON' if EDGE_START_TARGET else 'off'} ===")

        xs = Scaler().fit(input_features(train))
        ys = Scaler().fit(target_matrix(train))
        Xtr, Xva, Xte = (xs.transform(input_features(d)) for d in (train, val, test))
        Ytr, Yva = (ys.transform(target_matrix(d)) for d in (train, val))
        true_test = test[TARGETS].copy().reset_index(drop=True)
        true_test["tpd"] = 0.5 * (true_test.tphl + true_test.tplh)

        # --- neural network, several seeds ---
        stage_names = ["adam"] + (["lbfgs"] if LBFGS_ITERS > 0 else [])
        runs = []                    # one dict per seed
        for seed in SEEDS:
            t0 = time.time()
            model, hist = train_one(Xtr, Ytr, Xva, Yva, seed)
            t_adam = time.time() - t0
            r = {"seed": seed, "hist": hist,
                 "adam": {"model": model, "val": hist["best_val"], "Y": predict_scaled(model, Xte)}}
            line = ""
            if LBFGS_ITERS > 0:
                # [LBFGS] 3/5: fine-tune a copy of the Adam network
                t1 = time.time()
                ft, info = lbfgs_finetune(model, Xtr, Ytr, Xva, Yva)
                r["lbfgs"] = {"model": ft, "val": info["val_after"], "Y": predict_scaled(ft, Xte)}
                r["lbfgs_info"] = info
                mf = metrics(true_test, to_physical(ys.inverse(r["lbfgs"]["Y"]), test))
                line = (f"\n          L-BFGS: val loss {info['val_before']:.2e} -> {info['val_after']:.2e}"
                        f" ({'kept, best at iter ' + str(info['best_iter']) if info['improved'] else 'no gain, Adam kept'}),"
                        f" test MAPE tpd {mf.loc['tpd', 'MAPE_%']:.2f}%, energy {mf.loc['energy_cycle', 'MAPE_%']:.2f}%"
                        f" ({time.time() - t1:.0f}s)")
            ma = metrics(true_test, to_physical(ys.inverse(r["adam"]["Y"]), test))
            runs.append(r)
            # loss curves of every seed, for make_figures.py
            pd.DataFrame({"train": hist["train"], "val": hist["val"], "lr": hist["lr"]}).to_csv(
                out_dir / "histories" / f"{gate}_seed{seed}.csv", index_label="epoch")
            # [EXPERIMENTS] 2/5: one row per trained network, for comparing runs
            log_rows.append({"gate": gate, "seed": seed, "best_epoch": hist["best_epoch"],
                             "epochs_run": hist["epochs_run"],
                             "hit_epoch_limit": not hist["stopped_early"],
                             "final_lr": hist["lr"][-1], "val_loss_adam": hist["best_val"],
                             "val_loss_lbfgs": r["lbfgs"]["val"] if LBFGS_ITERS > 0 else None,
                             "train_seconds": round(t_adam)})
            end = "early stop" if hist["stopped_early"] else "EPOCH LIMIT"
            print(f"  seed {seed}: best epoch {hist['best_epoch']:5d} of {hist['epochs_run']:5d} ({end}), "
                  f"final lr {hist['lr'][-1]:.1e}, val loss {hist['best_val']:.2e}, "
                  f"test MAPE tpd {ma.loc['tpd', 'MAPE_%']:.2f}%, energy {ma.loc['energy_cycle', 'MAPE_%']:.2f}% "
                  f"({t_adam:.0f}s)" + line)

        # [ENSEMBLE] 3/6: the four variants. Best seed = lowest VALIDATION loss
        # (the test set is never used for selection); ensemble = mean of the
        # scaled log predictions of all seeds (= geometric mean of the values).
        variants = {}
        for st_name in stage_names:
            best = min(runs, key=lambda r: r[st_name]["val"])
            variants[f"best seed, {st_name}"] = {
                "Y": best[st_name]["Y"], "models": [best[st_name]["model"]], "seed": best["seed"]}
            variants[f"ensemble, {st_name}"] = {
                "Y": np.mean([r[st_name]["Y"] for r in runs], axis=0),
                "models": [r[st_name]["model"] for r in runs], "seed": None}
        for v in variants.values():
            v["pred"] = to_physical(ys.inverse(v["Y"]), test)
            v["m"] = metrics(true_test, v["pred"])
        final_stage = stage_names[-1]
        main_name = f"{'ensemble' if ENSEMBLE else 'best seed'}, {final_stage}"
        main = variants[main_name]
        pred, m = main["pred"], main["m"]
        best_seed = min(runs, key=lambda r: r[final_stage]["val"])["seed"]
        hist = min(runs, key=lambda r: r[final_stage]["val"])["hist"]
        save_model(main["models"], gate, xs, ys, hist, best_seed, out_dir)
        print("  " + " | ".join(f"{k}: tpd {v['m'].loc['tpd', 'MAPE_%']:.3f}%, "
                                f"energy {v['m'].loc['energy_cycle', 'MAPE_%']:.3f}%"
                                for k, v in variants.items()))
        print(f"  -> reported model: {main_name}")
        for k, v in variants.items():
            for q in REPORTED:
                variant_rows.append({"gate": gate, "quantity": q, "variant": k,
                                     "MAPE_%": v["m"].loc[q, "MAPE_%"],
                                     "p95_APE_%": v["m"].loc[q, "p95_APE_%"],
                                     "max_APE_%": v["m"].loc[q, "max_APE_%"]})

        # [ENSEMBLE] 4/6: uncertainty = spread of the seeds' predictions, as a
        # relative % (std of log10 predictions -> 10**std - 1). tpd uses the
        # mean of the tphl and tplh spreads.
        Ylog = np.array([ys.inverse(r[final_stage]["Y"]) for r in runs])     # seeds x rows x targets
        spread = pd.DataFrame(100 * (10 ** Ylog.std(axis=0) - 1), columns=TARGETS)
        spread["tpd"] = 0.5 * (spread.tphl + spread.tplh)

        # spread over seeds of each single network's error (robustness of the result)
        seed_mape = pd.DataFrame({r["seed"]: metrics(true_test, to_physical(ys.inverse(r[final_stage]["Y"]), test))["MAPE_%"]
                                  for r in runs})

        # --- linear baseline ---
        base = to_physical(ys.inverse(linear_baseline(Xtr, Ytr, Xte)), test)
        mb = metrics(true_test, base)

        # test-set predictions of the kept network, for plots made later (e.g. parity plots)
        keep = test[["sample_id"] + INPUTS].reset_index(drop=True)
        for q in REPORTED:
            keep[f"{q}_spice"] = true_test[q].values
            keep[f"{q}_nn"] = pred[q].values
            keep[f"{q}_seed_spread_%"] = spread[q].values      # [ENSEMBLE] uncertainty
        keep.to_csv(out_dir / "predictions" / f"test_predictions_{gate}.csv", index=False)
        # every single network (each seed, Adam and L-BFGS) and the linear baseline,
        # so any variant can be analysed or plotted later without retraining
        allv = test[["sample_id"]].reset_index(drop=True).copy()
        for r in runs:
            for st_name in stage_names:
                pr = to_physical(ys.inverse(r[st_name]["Y"]), test)
                for q in REPORTED:
                    allv[f"{q}_seed{r['seed']}_{st_name}"] = pr[q].values
        for q in REPORTED:
            allv[f"{q}_linear"] = base[q].values
        allv.to_csv(out_dir / "predictions" / f"all_networks_{gate}.csv", index=False)

        results[gate] = {"nn": m, "baseline": mb, "seed_mape": seed_mape, "best_seed": best_seed}
        histories[gate] = hist
        predictions[gate] = (test, true_test, pred)
        spreads[gate] = spread
        for q in REPORTED:
            summary_rows.append({
                "gate": gate, "quantity": q, "size_setting": str(n_train), "n_train": len(train),
                "NN_MAPE_%": m.loc[q, "MAPE_%"],
                "NN_MAPE_%_seed_mean": seed_mape.loc[q].mean(),
                "NN_MAPE_%_seed_std": seed_mape.loc[q].std(),
                "NN_p95_APE_%": m.loc[q, "p95_APE_%"], "NN_max_APE_%": m.loc[q, "max_APE_%"],
                "NN_1-R2_log": m.loc[q, "1-R2_log"],
                "linear_MAPE_%": mb.loc[q, "MAPE_%"], "linear_max_APE_%": mb.loc[q, "max_APE_%"],
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "test_results.csv", index=False)
    # [ENSEMBLE] 5/6 / [LBFGS] 4/5: ablation of the four variants
    pd.DataFrame(variant_rows).to_csv(out_dir / "variants.csv", index=False)
    pd.DataFrame(log_rows).to_csv(out_dir / "training_log.csv", index=False)
    # settings of this run, so every results folder says how it was made
    with open(out_dir / "run_settings.json", "w") as f:
        json.dump({"experiment": out_dir.name if EXPERIMENTS else None,
                   "n_train": n_train, "hidden": HIDDEN, "activation": ACTIVATION,
                   "edge_start_target": EDGE_START_TARGET, "learning_rate": LEARNING_RATE,
                   "ensemble": ENSEMBLE, "lbfgs_iters": LBFGS_ITERS,
                   "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                   "use_lr_scheduler": USE_LR_SCHEDULER, "lr_patience": LR_PATIENCE,
                   "seeds": SEEDS, "split_seed": SPLIT_SEED, "subset_seed": SUBSET_SEED,
                   "train_file": TRAIN_FILE, "test_file": TEST_FILE,
                   "extra_train_file": EXTRA_TRAIN_FILE,   # [EXTRA-DATA] 3/3
                   "extrap": EXTRAP}, f, indent=2)          # [EXTRAPOLATION] 3/3
    print(f"\nTraining time for this run: {time.time() - t_all:.0f}s  -> {out_dir}")
    return summary, results, histories, predictions, spreads


# [SIZE-STUDY] 4/7: one run per training size, one after the other
t_study = time.time()
if EXPERIMENTS and TRAIN_SIZES is not None:
    raise ValueError("Use EXPERIMENTS or TRAIN_SIZES, not both: set one of them to None")
if EXPERIMENTS:
    # [EXPERIMENTS] 3/5: run each configuration in turn
    for name, changes in EXPERIMENTS.items():
        unknown = [k for k in changes if not (k.isupper() and k in globals())]
        if unknown:
            raise ValueError(f"{name}: unknown setting(s) {unknown}")
    base = {k: globals()[k] for ch in EXPERIMENTS.values() for k in ch}
    for name, changes in EXPERIMENTS.items():
        globals().update(base)          # back to the settings at the top ...
        globals().update(changes)       # ... then this experiment's changes
        RUN_DIR = OUT_DIR / name
        print(f"\n################ EXPERIMENT {name}: {changes} ################")
        summary, results, histories, predictions, spreads = train_all_gates("all", RUN_DIR)
        # [EXPERIMENTS] 4/5: combined table of ALL experiment folders in OUT_DIR,
        # also ones from earlier sessions (listed ones first, then the rest)
        others = sorted(d.name for d in OUT_DIR.iterdir()
                        if d.is_dir() and (d / "variants.csv").exists() and d.name not in EXPERIMENTS)
        parts = []
        for nm in list(EXPERIMENTS) + others:
            d = OUT_DIR / nm
            if (d / "variants.csv").exists():
                v = pd.read_csv(d / "variants.csv")
                lg = pd.read_csv(d / "training_log.csv")
                v.insert(0, "experiment", nm)
                v["runs_at_epoch_limit"] = v.gate.map(lg.groupby("gate").hit_epoch_limit.sum())
                v["mean_best_epoch"] = v.gate.map(lg.groupby("gate").best_epoch.mean())
                parts.append(v)
        pd.concat(parts).to_csv(OUT_DIR / "experiments.csv", index=False)
    # Sections 5-7 below then show the LAST experiment, with its settings.
elif TRAIN_SIZES is None:
    RUN_DIR = OUT_DIR
    summary, results, histories, predictions, spreads = train_all_gates("all", RUN_DIR)
else:
    for n in TRAIN_SIZES:
        RUN_DIR = OUT_DIR / f"n{n}"
        print(f"\n################ TRAINING-SET SIZE: {n} ################")
        summary, results, histories, predictions, spreads = train_all_gates(n, RUN_DIR)
        # [SIZE-STUDY] 5/7: combined table, rebuilt after every size from ALL
        # n*/ folders in OUT_DIR (also sizes from earlier sessions), so a crash
        # or a stopped run keeps everything finished so far. Folders made with
        # another network size or target are left out, with a message.
        study, skipped = [], []
        for d in sorted(OUT_DIR.glob("n*")):
            f, js = d / "test_results.csv", d / "run_settings.json"
            if not (f.exists() and js.exists()):
                continue
            cfg = json.load(open(js))
            theirs = (cfg.get("hidden"), cfg.get("edge_start_target"),
                      cfg.get("ensemble", False), cfg.get("lbfgs_iters", 0))
            ours = (HIDDEN, EDGE_START_TARGET, ENSEMBLE, LBFGS_ITERS)
            if theirs != ours:
                skipped.append(f"{d.name} (hidden {theirs[0]}, edge-start {theirs[1]}, "
                               f"ensemble {theirs[2]}, L-BFGS {theirs[3]})")
                continue
            study.append(pd.read_csv(f, dtype={"size_setting": str}))
        pd.concat(study).to_csv(OUT_DIR / "size_study.csv", index=False)
    if skipped:
        print("\nNot in size_study.csv (other settings): " + ", ".join(skipped))
    # Sections 5-7 below then show the LAST size in TRAIN_SIZES (RUN_DIR).
print(f"\nTotal training time: {time.time() - t_study:.0f}s")


# %% ========================================================================
# 4b. [SIZE-STUDY] 6/7: ACCURACY VS TRAINING-SET SIZE (only when TRAIN_SIZES is a list)
# ===========================================================================
if TRAIN_SIZES is not None:
    st = pd.read_csv(OUT_DIR / "size_study.csv", dtype={"size_setting": str})
    order = list(st.groupby("size_setting").n_train.median().sort_values().index)
    print("\nTest MAPE % vs training-set size (mean ± std over seeds; full table in size_study.csv)")
    for q in ["tpd", "energy_cycle"]:
        sub = st[st.quantity == q].copy()
        sub["cell"] = [f"{a:.3f} ± {b:.3f}" for a, b in
                       zip(sub["NN_MAPE_%_seed_mean"], sub["NN_MAPE_%_seed_std"])]
        tab = sub.pivot(index="size_setting", columns="gate", values="cell").reindex(order)[GATES]
        tab.index.name = "training rows"
        print(f"\n{q}:")
        print(tab.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, q in zip(axes, ["tpd", "energy_cycle"]):
        for gate in GATES:
            g = st[(st.quantity == q) & (st.gate == gate)].sort_values("n_train")
            ax.errorbar(g.n_train, g["NN_MAPE_%_seed_mean"], yerr=g["NN_MAPE_%_seed_std"],
                        marker="o", ms=4, capsize=3, label=gate)
        ax.set_xscale("log")
        ax.set_yscale("log")
        sizes = sorted(st.groupby("size_setting").n_train.median())
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{x:.0f}" for x in sizes])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("training rows")
        ax.set_title(f"{q}: test MAPE (mean ± std over {len(SEEDS)} seeds)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("test MAPE [%]")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "size_study.png", dpi=150)
    plt.show()


# %% ========================================================================
# 4c. [EXPERIMENTS] 5/5: COMPARISON OF THE EXPERIMENTS (only when EXPERIMENTS is set)
# ===========================================================================
if EXPERIMENTS:
    ex = pd.read_csv(OUT_DIR / "experiments.csv")
    order = list(dict.fromkeys(ex.experiment))
    final_variant = f"{'ensemble' if ENSEMBLE else 'best seed'}, {'lbfgs' if LBFGS_ITERS > 0 else 'adam'}"
    for variant in dict.fromkeys(["best seed, adam", final_variant]):
        for q in ["tpd", "energy_cycle"]:
            tab = (ex[(ex.variant == variant) & (ex.quantity == q)]
                   .pivot(index="experiment", columns="gate", values="MAPE_%").reindex(order)[GATES])
            print(f"\nTest MAPE % of {q}, variant '{variant}', by experiment:")
            print(tab.to_string(float_format=lambda x: f"{x:.3f}"))
    first = ex[(ex.variant == "best seed, adam") & (ex.quantity == "tpd")]
    print(f"\nNetworks that hit the epoch limit (of {len(SEEDS)} per gate) / mean best epoch:")
    print(first.assign(cell=[f"{a:.0f} / {b:.0f}" for a, b in
                             zip(first.runs_at_epoch_limit, first.mean_best_epoch)])
          .pivot(index="experiment", columns="gate", values="cell").reindex(order)[GATES].to_string())


# %% ========================================================================
# 5. RESULTS TABLE (test set)
# ===========================================================================
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
show = summary.copy()
show["NN MAPE % (mean±std over seeds)"] = [
    f"{a:.2f} ± {b:.2f}" for a, b in zip(show["NN_MAPE_%_seed_mean"], show["NN_MAPE_%_seed_std"])]
print("\nTest-set relative errors (APE = |predicted / SPICE - 1|)")
show["NN 1-R2 (log)"] = [f"{v:.1e}" for v in show["NN_1-R2_log"]]
print(show[["gate", "quantity", "NN_MAPE_%", "NN MAPE % (mean±std over seeds)", "NN_p95_APE_%",
            "NN_max_APE_%", "NN 1-R2 (log)", "linear_MAPE_%", "linear_max_APE_%"]]
      .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("(NN columns = the reported model; mean±std = the single networks, one per seed)")

# [ENSEMBLE] 6/6 / [LBFGS] 5/5: the four variants side by side (variants.csv)
var = pd.read_csv(RUN_DIR / "variants.csv")
for q in ["tpd", "energy_cycle"]:
    for col in ["MAPE_%", "max_APE_%"]:
        tab = var[var.quantity == q].pivot(index="variant", columns="gate", values=col)
        tab = tab.reindex(list(dict.fromkeys(var.variant)))[GATES]
        print(f"\n{q}, test {col.replace('_', ' ')} by variant:")
        print(tab.to_string(float_format=lambda x: f"{x:.3f}"))


# %% ========================================================================
# 5b + 6. WORST PREDICTIONS AND FIGURES -- for EVERY run (make_figures.py)
# ===========================================================================
# Built from the files each run saved, so every experiment / size folder gets
# its own worst_predictions.csv and figures. Tables and plots are shown for the
# last run only; the others are just saved. make_figures.py must be next to
# this file. It can also be run on its own for folders that already exist.
# Optional: skipped (with a message) when make_figures.py is not next to this file.
# All results are already saved above; only the extra figures are missing then.
import sys
import importlib
sys.path.insert(0, str(HERE))
try:
    import make_figures
    importlib.reload(make_figures)      # pick up edits without restarting Spyder
except ImportError:
    make_figures = None
    print("\nmake_figures.py not found: figures and worst_predictions.csv skipped "
          "(all results are saved).")

if make_figures is not None:
    if EXPERIMENTS:
        report_dirs = [OUT_DIR / n for n in EXPERIMENTS]
    elif TRAIN_SIZES is not None:
        report_dirs = [OUT_DIR / f"n{n}" for n in TRAIN_SIZES]
    else:
        report_dirs = [OUT_DIR]
    for d in report_dirs:
        make_figures.make_report(d, show=(d == RUN_DIR), n_worst=N_WORST)
    print("\nFigures and worst_predictions.csv saved in: " + ", ".join(d.name for d in report_dirs))


# %% ========================================================================
# 7. USING A TRAINED MODEL AS A "SIMULATOR"
# ===========================================================================
def load_surrogate(gate):
    """Load a saved model; returns a function params(dict) -> predictions(dict)."""
    import torch
    # [SIZE-STUDY] 7/7: models of the last run (the last size in TRAIN_SIZES)
    ck = torch.load(RUN_DIR / "models" / f"{gate}.pt", weights_only=False)
    # [ENSEMBLE] all saved networks are averaged (one network if ENSEMBLE was off)
    models = []
    for sd in ck.get("state_dicts", [ck.get("state_dict")]):
        mm = make_model(len(ck["inputs"]), len(ck["targets"]), ck["hidden"], ck["activation"])
        if ck.get("dtype") == "float64":
            mm = mm.double()                  # [LBFGS] fine-tuned in 64-bit
        mm.load_state_dict(sd)
        mm.eval()
        models.append(mm)
    xm, xsd = np.array(ck["x_mean"]), np.array(ck["x_std"])
    ym, ysd = np.array(ck["y_mean"]), np.array(ck["y_std"])

    def predict(**p):
        x = np.array([[np.log10(p[c]) if c in ck["log_inputs"] else p[c] for c in ck["inputs"]]])
        xz = (x - xm) / xsd
        y = 10 ** ((np.mean([predict_scaled(mm, xz) for mm in models], axis=0) * ysd + ym)[0])
        out = dict(zip(ck["targets"], y))
        if ck.get("edge_start_target", False):
            # [EDGE-START] 6/6: edge-start time -> ordinary 50%-to-50% delay
            for t in ck["delay_targets"]:
                out[t] -= ck["edge_start_fraction"] * p["slew"]
        out["tpd"] = 0.5 * (out["tphl"] + out["tplh"])
        return out
    return predict


# Example: a NAND2 with Wn = 400 nm, beta = 2, L = 50 nm, VDD = 0.9 V,
# 30 ps input slew, 500 MHz, 5 fF load, 25 C
nand2 = load_surrogate("nand2")
y = nand2(wn=400e-9, beta=2.0, l=50e-9, vdd=0.9, slew=30e-12, freq=500e6, cload=5e-15, temp=25)
print("\nExample NAND2 prediction:")
for k, v in y.items():
    unit, s = UNITS.get(k, ("", 1))
    print(f"  {k:13} {v * s:10.3f} {unit}")
