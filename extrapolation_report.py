# -*- coding: utf-8 -*-
"""
Extrapolation test: report for the runs made by train_nn.py with EXTRAP set.

Each run held out part of one input's range from training and validation, but
kept the whole test set. This script splits every run's test predictions into
    inside  = test points in the range the network was trained on
    outside = test points in the held-out range (extrapolation)
and reports, per gate, for tpd and energy:
    MAPE, p95 and max error inside vs outside, and the ratio outside / inside
    MAPE outside by distance beyond the threshold (nearest / middle / farthest third)
    seed spread inside vs outside, and how many outside points the flag catches.
      The flag threshold is the 95th percentile of the spread of the INSIDE
      points, so 5% of inside points are flagged by construction; the question
      is how many OUTSIDE points exceed it.
Output in the results folder:
    extrapolation_summary.csv, extrapolation_<run>.png
Needs only the saved files (no PyTorch). Spyder: press F5.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RESULTS = HERE / "nn_results_extrapolation"
GATE_ORDER = ["inv", "nand2", "nor2", "xor2"]
LOG_INPUTS = {"wn", "slew", "freq", "cload"}
QUANTITIES = ["tpd", "energy_cycle"]
UNIT = {"vdd": (1, "V"), "temp": (1, "°C"), "cload": (1e15, "fF"), "l": (1e9, "nm"),
        "wn": (1e9, "nm"), "slew": (1e12, "ps"), "freq": (1e-6, "MHz"), "beta": (1, "")}
OPS = {"<=": np.less_equal, ">=": np.greater_equal, "<": np.less, ">": np.greater}


def ape(d, q):
    return 100 * np.abs(d[f"{q}_nn"].values / d[f"{q}_spice"].values - 1)


rows = []
runs = sorted(d for d in RESULTS.iterdir()
              if d.is_dir() and (d / "run_settings.json").exists()
              and json.load(open(d / "run_settings.json")).get("extrap"))
if not runs:
    raise SystemExit(f"No extrapolation runs found in {RESULTS}")

for run in runs:
    col, op, thr = json.load(open(run / "run_settings.json"))["extrap"]
    k, unit = UNIT.get(col, (1, ""))
    files = {p.stem.replace("test_predictions_", ""): p
             for p in (run / "predictions").glob("test_predictions_*.csv")}
    gates = [g for g in GATE_ORDER if g in files]
    print(f"\n=========== {run.name}: trained without {col} {op} {thr * k:g} {unit} ===========")

    fig, axes = plt.subplots(2, len(gates), figsize=(4 * len(gates), 6.4), sharex=True, squeeze=False)
    for c, gate in enumerate(gates):
        d = pd.read_csv(files[gate])
        out = OPS[op](d[col].values, thr)
        inside = ~out
        x = d[col].values * k
        # distance beyond the threshold, in thirds of the held-out band
        lo, hi = (thr, d[col].max()) if op in (">=", ">") else (d[col].min(), thr)
        if col in LOG_INPUTS:
            frac = (np.log(d[col].values) - np.log(lo)) / (np.log(hi) - np.log(lo))
        else:
            frac = (d[col].values - lo) / (hi - lo)
        if op in ("<=", "<"):
            frac = 1 - frac                      # 0 = at the threshold, 1 = farthest
        spread = d["tpd_seed_spread_%"].values if "tpd_seed_spread_%" in d else None

        for q in QUANTITIES:
            e = ape(d, q)
            row = {"run": run.name, "held_out": f"{col} {op} {thr * k:g} {unit}", "gate": gate,
                   "quantity": q, "n_inside": int(inside.sum()), "n_outside": int(out.sum()),
                   "MAPE_inside_%": e[inside].mean(), "MAPE_outside_%": e[out].mean(),
                   "p95_inside_%": np.percentile(e[inside], 95), "p95_outside_%": np.percentile(e[out], 95),
                   "max_inside_%": e[inside].max(), "max_outside_%": e[out].max()}
            row["outside/inside"] = row["MAPE_outside_%"] / row["MAPE_inside_%"]
            for i, (a, b) in enumerate([(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01)]):
                m = out & (frac >= a) & (frac < b)
                row[f"MAPE_outside_third{i + 1}_%"] = e[m].mean() if m.any() else np.nan
            sp_col = f"{q}_seed_spread_%"
            if sp_col in d:
                sp = d[sp_col].values
                cut = np.percentile(sp[inside], 95)
                row["spread_median_inside_%"] = np.median(sp[inside])
                row["spread_median_outside_%"] = np.median(sp[out])
                row["outside_flagged_%"] = 100 * np.mean(sp[out] > cut)
                worst = np.argsort(-np.where(out, e, -1))[:10]          # 10 largest outside errors
                row["worst10_outside_flagged"] = int(np.sum(sp[worst] > cut))
            rows.append(row)

        # figure: error and seed spread vs the held-out input (tpd)
        e = ape(d, "tpd")
        for r, (yv, lab) in enumerate([(e, "|error| of tpd [%]"), (spread, "seed spread of tpd [%]")]):
            ax = axes[r, c]
            if yv is None:
                ax.set_visible(False)
                continue
            ax.semilogy(x[inside], yv[inside], ".", ms=2.5, alpha=0.5, label="inside training range")
            ax.semilogy(x[out], yv[out], ".", ms=2.5, alpha=0.6, color="tab:red", label="held out")
            ax.axvline(thr * k, color="k", ls="--", lw=0.8)
            if col in LOG_INPUTS:
                ax.set_xscale("log")
            if c == 0:
                ax.set_ylabel(lab)
            if r == 0:
                ax.set_title(gate)
            else:
                ax.set_xlabel(f"{col} [{unit}]")
        if c == 0:
            axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Extrapolation: trained without {col} {op} {thr * k:g} {unit} (test set, ensemble)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"extrapolation_{run.name}.png", dpi=150)
    plt.show()

summary = pd.DataFrame(rows)
summary.to_csv(RESULTS / "extrapolation_summary.csv", index=False)

pd.set_option("display.width", 200)
for q in QUANTITIES:
    s = summary[summary.quantity == q]
    print(f"\n{q}: MAPE % inside vs outside the training range")
    print(s[["held_out", "gate", "n_outside", "MAPE_inside_%", "MAPE_outside_%", "outside/inside",
             "MAPE_outside_third1_%", "MAPE_outside_third2_%", "MAPE_outside_third3_%",
             "max_outside_%"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if "outside_flagged_%" in s:
        print(f"\n{q}: seed-spread flag (threshold = 95th percentile of inside spread; 5% of inside flagged)")
        print(s[["held_out", "gate", "spread_median_inside_%", "spread_median_outside_%",
                 "outside_flagged_%", "worst10_outside_flagged"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print(f"\nSaved: {RESULTS / 'extrapolation_summary.csv'} and extrapolation_<run>.png")
