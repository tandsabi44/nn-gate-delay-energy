# -*- coding: utf-8 -*-
"""
Gaussian process baseline vs the neural network, on exactly the same data.

Runs in Spyder with F5 (no command line). Put it next to train_nn.py.

To guarantee an identical comparison, this script runs the first part of
train_nn.py (sections 0-3: settings, data loading and the train/validation
split, scaling, error metrics). Nothing is trained there; PyTorch is not needed.
The baseline therefore sees the same training rows, the same input scaling,
the same log10 targets and is scored by the same metrics() as the network.

Baseline: Gaussian process, Matern 5/2 kernel with one length scale per input
(ARD) + noise, one GP per target; kernel hyper-parameters fitted on GP_HYPER_ROWS
training rows, then the GP is conditioned on all training rows. The test set is
never used for fitting.

Output (folder OUT_DIR):
    baselines.csv                MAPE / p95 / max error per gate and quantity
    tuning.csv                   fitted length scales and fit / prediction times
    predictions/gp_<gate>.csv    test-set predictions
"""
import re
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd

# %% ========================================================================
# SETTINGS
# ===========================================================================
# Everything (train_nn.py, nn_results_ladder/, baselines_results/) sits in the same folder as this script.
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
os.chdir(HERE)
TRAIN_SCRIPT = HERE / "train_nn.py"
NN_RUN = HERE / "nn_results_ladder" / "B_10000ep_constLR"   # final network, for the comparison
OUT_DIR = HERE / "baselines_results"
GP_HYPER_ROWS = 1500        # rows used to fit the GP kernel (all rows are used to predict)
GP_SEED = 0

# %% ========================================================================
# LOAD train_nn.py SECTIONS 0-3 (same data, split, scaling, metrics)
# ===========================================================================
src = TRAIN_SCRIPT.read_text(encoding="utf-8")
cut = re.search(r"\n# %% =+\n# 4\. TRAIN ALL GATES", src)
if cut is None:
    raise RuntimeError("could not find section 4 in train_nn.py")
nn_ns = {"__file__": str(TRAIN_SCRIPT), "__name__": "train_nn_sections_0_3"}
exec(compile(src[:cut.start()], str(TRAIN_SCRIPT), "exec"), nn_ns)
GATES, TARGETS, REPORTED = nn_ns["GATES"], nn_ns["TARGETS"], nn_ns["REPORTED"]
load_gate, input_features, target_matrix = nn_ns["load_gate"], nn_ns["input_features"], nn_ns["target_matrix"]
Scaler, to_physical, metrics = nn_ns["Scaler"], nn_ns["to_physical"], nn_ns["metrics"]
if nn_ns.get("EDGE_START_TARGET"):
    raise RuntimeError("train_nn.py has EDGE_START_TARGET = True; set it to False for the baselines")

OUT_DIR.mkdir(exist_ok=True)
(OUT_DIR / "predictions").mkdir(exist_ok=True)


def mse(a, b):
    return float(np.mean((a - b) ** 2))


# %% ========================================================================
# THE BASELINE. Returns (test predictions in scaled log space, info dict)
# ===========================================================================
def fit_gp(Xtr, Ytr, Xva, Yva, Xte):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    t0 = time.time()
    rng = np.random.default_rng(GP_SEED)
    sub = rng.choice(len(Xtr), size=min(GP_HYPER_ROWS, len(Xtr)), replace=False)
    Y, chosen, t_pred, val_mse = np.zeros((len(Xte), Ytr.shape[1])), [], 0.0, []
    for j in range(Ytr.shape[1]):                     # one GP per target
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                  * Matern(length_scale=np.ones(Xtr.shape[1]), length_scale_bounds=(1e-2, 1e3), nu=2.5)
                  + WhiteKernel(1e-5, (1e-12, 1e-1)))
        # 1) kernel hyper-parameters on a subset (cost grows with rows cubed)
        hyper = GaussianProcessRegressor(kernel, normalize_y=False, random_state=GP_SEED).fit(Xtr[sub], Ytr[sub, j])
        # 2) the same kernel, now conditioned on every training row
        m = GaussianProcessRegressor(hyper.kernel_, optimizer=None, normalize_y=False).fit(Xtr, Ytr[:, j])
        val_mse.append(mse(m.predict(Xva), Yva[:, j]))
        t1 = time.time()
        Y[:, j] = m.predict(Xte)
        t_pred += time.time() - t1
        ls = hyper.kernel_.k1.k2.length_scale
        chosen.append(f"{TARGETS[j]}: length scales " + " ".join(f"{v:.2g}" for v in ls))
    return Y, {"settings": "; ".join(chosen), "fit_s": time.time() - t0 - t_pred, "predict_s": t_pred,
               "val_mse": float(np.mean(val_mse))}



# %% ========================================================================
# RUN THE GAUSSIAN PROCESS ON ALL GATES
# ===========================================================================
rows, tuning = [], []
t_all = time.time()
for gate in GATES:
    train, val, test = load_gate(gate)
    xs = Scaler().fit(input_features(train))
    ys = Scaler().fit(target_matrix(train))
    Xtr, Xva, Xte = (xs.transform(input_features(d)) for d in (train, val, test))
    Ytr, Yva = (ys.transform(target_matrix(d)) for d in (train, val))
    true_test = test[TARGETS].copy().reset_index(drop=True)
    true_test["tpd"] = 0.5 * (true_test.tphl + true_test.tplh)
    print(f"\n=== {gate}: train {len(train)}, validation {len(val)}, test {len(test)} ===")

    name = "gp"
    Y, info = fit_gp(Xtr, Ytr, Xva, Yva, Xte)
    pred = to_physical(ys.inverse(Y), test)
    m = metrics(true_test, pred)
    print(f"  {name:7s} tpd MAPE {m.loc['tpd', 'MAPE_%']:7.3f}%, energy {m.loc['energy_cycle', 'MAPE_%']:7.3f}%"
          f"  (fit {info['fit_s']:.1f}s, predict {1e3 * info['predict_s'] / len(test):.3f} ms/point)  {info['settings']}")
    for q in REPORTED:
        rows.append({"gate": gate, "quantity": q, "model": name, "MAPE_%": m.loc[q, "MAPE_%"],
                     "p95_APE_%": m.loc[q, "p95_APE_%"], "max_APE_%": m.loc[q, "max_APE_%"]})
    tuning.append({"gate": gate, "model": name, **info,
                   "predict_ms_per_point": 1e3 * info["predict_s"] / len(test)})
    keep = test[["sample_id"]].reset_index(drop=True)
    for q in REPORTED:
        keep[f"{q}_spice"] = true_test[q].values
        keep[f"{q}_pred"] = pred[q].values
    keep.to_csv(OUT_DIR / "predictions" / f"{name}_{gate}.csv", index=False)
    # rewritten every time, so a stopped run keeps what is finished
    pd.DataFrame(rows).to_csv(OUT_DIR / "baselines.csv", index=False)
    pd.DataFrame(tuning).to_csv(OUT_DIR / "tuning.csv", index=False)
print(f"\nTotal time: {time.time() - t_all:.0f}s")

# %% ========================================================================
# COMPARISON WITH THE NEURAL NETWORK (final model)
# ===========================================================================
res = pd.read_csv(OUT_DIR / "baselines.csv")
if (NN_RUN / "test_results.csv").exists():
    nn = pd.read_csv(NN_RUN / "test_results.csv")
    nn = nn.rename(columns={"NN_MAPE_%": "MAPE_%", "NN_p95_APE_%": "p95_APE_%", "NN_max_APE_%": "max_APE_%"})
    nn["model"] = "neural net"
    res = pd.concat([res, nn[["gate", "quantity", "model", "MAPE_%", "p95_APE_%", "max_APE_%"]]])
else:
    print(f"(No network results found in {NN_RUN}; showing baselines only.)")
order = [m for m in ["gp", "neural net"] if m in set(res.model)]
for q in ["tpd", "energy_cycle"]:
    for col in ["MAPE_%", "p95_APE_%", "max_APE_%"]:
        tab = res[res.quantity == q].pivot(index="model", columns="gate", values=col).reindex(order)[GATES]
        print(f"\n{q}: test {col.replace('_', ' ')}")
        print(tab.to_string(float_format=lambda x: f"{x:.3f}"))
