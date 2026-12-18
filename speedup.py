# -*- coding: utf-8 -*-
"""
Speed of the neural-network surrogate vs SPICE, on the same computer.

Spyder: put next to train_nn.py (same folder as nn_results_ladder/ and baselines_results/)
and press F5. Needs PyTorch (as train_nn.py). Takes about 1 - 2 minutes.

NN timing (final model: 3-network ensemble, as load_surrogate() uses it):
  * batch  : time per point when predicting BATCH points at once (sizing sweeps,
             optimisation) -- includes input transform, all 3 networks, averaging
             and conversion back to physical units
  * single : time for ONE point per call, i.e. one prediction in place of one SPICE simulation
             (interactive use; Python overhead dominates). Printed as its own summary at the end.
  Both with 1 CPU thread (fair against one SPICE run on one core) and with all threads.

SPICE timing: seconds per simulation per CPU core, measured while generating the
extra dataset on this computer (gen_dataset.py log: elapsed / samples x workers).
Change SPICE_S_PER_SIM if your numbers differ.
"""
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Everything (train_nn.py, nn_results_ladder/, baselines_results/) sits in the same folder as this script.
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
os.chdir(HERE)
TRAIN_SCRIPT = HERE / "train_nn.py"
MODEL_DIR = HERE / "nn_results_ladder" / "B_10000ep_constLR" / "models"   # final model
BASELINE_TUNING = HERE / "baselines_results" / "tuning.csv"              # optional
BATCH = 10000
SINGLE_CALLS = 200
REPEATS = 5

# From the gen_dataset.py run of 4,500 samples per gate with 4 workers:
# elapsed seconds / 4500 * 4  ->  seconds of one simulation on one core
SPICE_S_PER_SIM = {"inv": 1129 / 4500 * 4, "nand2": 1291 / 4500 * 4,
                   "nor2": 1278 / 4500 * 4, "xor2": 1683 / 4500 * 4}

# --- reuse train_nn.py sections 0-3 (model definition, input transform) ----
if not TRAIN_SCRIPT.exists():
    sys.exit(f"train_nn.py not found in {HERE}. Put speedup.py in the same folder as train_nn.py.")
if not MODEL_DIR.exists():
    sys.exit(f"Final model not found: {MODEL_DIR}")
src = TRAIN_SCRIPT.read_text(encoding="utf-8")
cut = re.search(r"\n# %% =+\n# 4\. TRAIN ALL GATES", src)
if cut is None:
    sys.exit("Could not find the '# 4. TRAIN ALL GATES' section header in train_nn.py.")
ns = {"__file__": str(TRAIN_SCRIPT), "__name__": "train_nn_sections_0_3"}
exec(compile(src[:cut.start()], str(TRAIN_SCRIPT), "exec"), ns)
make_model, input_features, load_gate = ns["make_model"], ns["input_features"], ns["load_gate"]

import torch


def load_ensemble(gate):
    ck = torch.load(MODEL_DIR / f"{gate}.pt", weights_only=False)
    models = []
    sds = ck.get("state_dicts", [ck.get("state_dict")])
    if len(sds) == 1:
        print(f"  note: {gate}.pt holds one network, so this times one network, not the 3-network ensemble")
    for sd in sds:
        m = make_model(len(ck["inputs"]), len(ck["targets"]), ck["hidden"], ck["activation"])
        if ck.get("dtype") == "float64":
            m = m.double()
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return ck, models


def make_predictor(ck, models):
    xm, xsd = np.array(ck["x_mean"]), np.array(ck["x_std"])
    ym, ysd = np.array(ck["y_mean"]), np.array(ck["y_std"])
    dtype = next(models[0].parameters()).dtype

    def predict(df):
        x = torch.tensor((input_features(df) - xm) / xsd, dtype=dtype)
        with torch.no_grad():
            y = torch.stack([m(x) for m in models]).mean(0).numpy()
        return 10 ** (y * ysd + ym)          # physical units (s, J)
    return predict


def best_time(fn, repeats=REPEATS):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


rows = []
threads_all = torch.get_num_threads()
for gate in ns["GATES"]:
    ck, models = load_ensemble(gate)
    predict = make_predictor(ck, models)
    test = load_gate(gate)[-1]                          # last returned frame = test set
    inputs = test[ns["INPUTS"]]
    batch = inputs.sample(BATCH, replace=True, random_state=0).reset_index(drop=True)
    one = inputs.iloc[[0]]
    for threads in [1, threads_all]:
        torch.set_num_threads(threads)
        predict(batch)                                   # warm-up
        t_batch = best_time(lambda: predict(batch)) / BATCH
        t_single = best_time(lambda: [predict(one) for _ in range(SINGLE_CALLS)]) / SINGLE_CALLS
        s = SPICE_S_PER_SIM[gate]
        rows.append({"gate": gate, "threads": threads, "spice_s_per_sim": s,
                     "nn_batch_us_per_point": 1e6 * t_batch, "nn_single_ms_per_call": 1e3 * t_single,
                     "speedup_batch": s / t_batch, "speedup_single": s / t_single})
torch.set_num_threads(threads_all)

res = pd.DataFrame(rows)
res.to_csv(HERE / "speedup_results.csv", index=False)
pd.set_option("display.width", 200)
print(f"\nNN ensemble (3 networks, hidden {ck['hidden']}) vs one SPICE simulation on one core")
print(res.to_string(index=False, float_format=lambda v: f"{v:,.3g}"))

if BASELINE_TUNING.exists():
    tb = pd.read_csv(BASELINE_TUNING)
    tb = tb[tb.model == "gp"]
    print("\nGaussian process, prediction time per point (from baselines.py, default threads):")
    print(tb.pivot(index="model", columns="gate", values="predict_ms_per_point")
          .to_string(float_format=lambda v: f"{v:.4f} ms"))
print("\nOne simulation vs one prediction (one point per call, 1 CPU thread):")
for _, r in res[res.threads == 1].iterrows():
    print(f"  {r.gate:6s} SPICE {r.spice_s_per_sim:.2f} s   network {r.nn_single_ms_per_call:.2f} ms   "
          f"-> {r.speedup_single:,.0f}x faster")
print(f"\nSaved {HERE / 'speedup_results.csv'}")
