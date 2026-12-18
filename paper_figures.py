# -*- coding: utf-8 -*-
"""
All paper figures and tables, from the saved result files (no training, no PyTorch).

Spyder: put this file next to the results folders (as in the repository) and
press F5. The folders are set in PATHS, relative to this file. A figure or table
whose input folder is missing is skipped with a message, so it can be run at any
time and again when new results arrive.

Output folder OUT (default paper_figures/):
    fig1_pipeline   fig2_parity   fig3_error_vs_delay_slew   fig4_training_size
    fig5_scaling_2x2   fig6_uncertainty_flag   fig7_extrapolation   fig8_baseline_comparison
        (.pdf for the paper, .png for slides; sized for the 4.8 in LNCS text width)
    tables.md       every table, ready to paste (Markdown)
    table_*.csv     the same tables as CSV
"""
import json
from pathlib import Path

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# All result folders (nn_results_ladder, nn_results_bigdata, baselines_results, ...) sit in the
# SAME folder as this script, and paper_figures/ is written there too.
try:
    HERE = Path(__file__).resolve().parent
except NameError:                     # e.g. code pasted into the console: fall back to the working folder
    HERE = Path.cwd()
os.chdir(HERE)

# %% ========================================================================
# SETTINGS: where each result lives
# ===========================================================================
PATHS = {
    "final":     "nn_results_ladder/B_10000ep_constLR",   # final model (64-64, ~4k rows)
    "ladder_A":  "nn_results_ladder/A_3000ep_constLR",    # 3,000 epochs, constant learning rate
    "ladder_C":  "nn_results_ensemble",                   # schedule + early stopping
    "size":      "nn_results_size_final",                 # n250 ... n2000 (final recipe)
    "bigdata":   "nn_results_bigdata",                    # h64_8k, h128_4k, h128_8k
    "baselines": "baselines_results",                     # baselines.py
    "extrap":    "nn_results_extrapolation",              # train_nn.py with EXTRAP + extrapolation_report.py
}
OUT = HERE / "paper_figures"
FINAL_VARIANT = "ensemble, lbfgs"
GATES = ["inv", "nand2", "nor2", "xor2"]
GATE_LABEL = {"inv": "INV", "nand2": "NAND2", "nor2": "NOR2", "xor2": "XOR2"}

# %% ========================================================================
# STYLE: matplotlib's default look, to match the training curves from train_nn.py
# (default colours, full box around each plot, no grid, black text), sized for the LNCS page
# ===========================================================================
INK, INK2, GRID = "black", "#555555", "#d9d9d9"
C = {"blue": "tab:blue", "orange": "tab:orange", "aqua": "tab:green", "yellow": "tab:red", "gray": "tab:gray"}
GATE_COLOR = {"inv": C["blue"], "nand2": C["orange"], "nor2": C["aqua"], "xor2": C["yellow"]}
GATE_MARK = {"inv": "o", "nand2": "s", "nor2": "^", "xor2": "D"}
FULL_W, COL_W = 4.8, 4.8           # inches: LNCS text width (12.2 cm); single-column layout
mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "lines.linewidth": 1.5, "lines.markersize": 4,
    "savefig.dpi": 300, "pdf.fonttype": 42,
})


def path(key):
    return HERE / PATHS[key]


def have(key, *files):
    p = path(key)
    missing = [f for f in files if not (p / f).exists()] if files else ([] if p.exists() else [""])
    if missing:
        print(f"  (skipped: {key} -> {p / missing[0]} not found)")
        return False
    return True


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.show()
    print(f"  saved {name}.pdf / .png")



def grouped_bars(series, name, value_labels=False, ncol=4):
    """Delay and energy MAPE per gate as grouped bars. series: [(label, {quantity: {gate: value}})]."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.5))
    x = np.arange(len(GATES))
    w = 0.8 / len(series)
    for ax, (q, title) in zip(axes, [("tpd", "delay $t_{pd}$: test MAPE [%]"),
                                     ("energy_cycle", "energy per cycle: test MAPE [%]")]):
        for i, (label, vals) in enumerate(series):
            bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, [vals[q][g] for g in GATES], w,
                          color=f"C{i}", label=label)
            if value_labels:
                ax.bar_label(bars, fmt="%.2f", fontsize=5.5, padding=1)
        ax.set_xticks(x)
        ax.set_xticklabels([GATE_LABEL[g] for g in GATES])
        ax.set_title(title)
        ax.margins(y=0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.1 if ncol >= len(series) else 0.16, 1, 1))
    save(fig, name)


def predictions(run_dir, gate):
    return pd.read_csv(run_dir / "predictions" / f"test_predictions_{gate}.csv")


def ape(d, q):
    return 100 * np.abs(d[f"{q}_nn"].values / d[f"{q}_spice"].values - 1)


def variant_mape(run_dir, q="tpd", variant=FINAL_VARIANT, col="MAPE_%"):
    v = pd.read_csv(run_dir / "variants.csv")
    v = v[(v.quantity == q) & (v.variant == variant)]
    return v.set_index("gate")[col]


def n_train(run_dir):
    return pd.read_csv(run_dir / "test_results.csv").groupby("gate").n_train.first()


tables = []                                  # (title, DataFrame, note)


def add_table(name, title, df, note=""):
    df.to_csv(OUT / f"table_{name}.csv", index=False)
    tables.append((title, df, note))
    print(f"\n{title}\n" + df.to_string(index=False))


def fmt(v, d=3):
    return "" if pd.isna(v) else f"{v:.{d}f}"


OUT.mkdir(exist_ok=True)
print(f"Reading results from {HERE}")
print(f"Writing to {OUT}")

# %% ========================================================================
# FIG 1: PIPELINE
# ===========================================================================
print("\nFig 1: pipeline")
LNCS_W = 4.8   # inches: LNCS text width (12.2 cm)
rows = [("Data generation (SPICE)", "#f47230", "#fdf3ee",
         ["Sampling", "ngspice simulation", "Quality filter"]),
        ("Model training", "#257de0", "#f1f6fc",
         ["Data pre-processing", "MLP \u00d7 3 seeds", "Ensemble"])]
bw, bh, gap = 1.36, 0.40, 0.22     # box width/height, gap between boxes (inches)
x0 = (LNCS_W - (3 * bw + 2 * gap)) / 2
ys = [0.84, 0.06]                  # bottom of each row
H = 1.42
fig = plt.figure(figsize=(LNCS_W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, LNCS_W); ax.set_ylim(0, H); ax.axis("off")
arrow = dict(arrowstyle="-|>", color="#666666", lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7)
for (label, ec, fc, steps), y in zip(rows, ys):
    ax.text(x0 + 3 * bw + 2 * gap, y + bh + 0.035, label, ha="right", va="bottom", fontsize=7.2, color=ec, weight="bold")
    for i, title in enumerate(steps):
        x = x0 + i * (bw + gap)
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=0.8))
        ax.text(x + bw / 2, y + bh / 2, title, ha="center", va="center", fontsize=7.5, weight="bold", color=INK)
        if i < 2:
            ax.annotate("", xy=(x + bw + gap, y + bh / 2), xytext=(x + bw, y + bh / 2), arrowprops=arrow)
# elbow: quality filter (row 1, right) -> data pre-processing (row 2, left)
xr = x0 + 2 * (bw + gap) + bw / 2; xl = x0 + bw / 2
ym = ys[0] - 0.075
ax.plot([xr, xr, xl], [ys[0], ym, ym], color="#666666", lw=0.8)
ax.annotate("", xy=(xl, ys[1] + bh), xytext=(xl, ym), arrowprops=arrow)
save(fig, "fig1_pipeline")

# %% ========================================================================
# FINAL MODEL: TABLE 1 + FIG 2 (parity) + FIG 3 (error vs delay/slew)
# ===========================================================================
if have("final", "test_results.csv", "variants.csv"):
    fin = path("final")
    tr = pd.read_csv(fin / "test_results.csv")
    rows = []
    for _, r in tr.iterrows():
        rows.append({"Gate": GATE_LABEL[r.gate], "Quantity": r.quantity,
                     "MAPE %": fmt(r["NN_MAPE_%"]), "p95 %": fmt(r["NN_p95_APE_%"]),
                     "max %": fmt(r["NN_max_APE_%"], 2),
                     "single network MAPE % (mean ± std, 3 seeds)":
                         f"{r['NN_MAPE_%_seed_mean']:.3f} ± {r['NN_MAPE_%_seed_std']:.3f}"})
    add_table("final_accuracy", "Table 1. Final model (64-64 ensemble + L-BFGS, ~4,000 training rows): test-set accuracy",
              pd.DataFrame(rows), "MAPE = mean absolute percentage error; p95 = 95th percentile of the absolute percentage error.")

    print("\nFig 2: parity")
    fig, axes = plt.subplots(2, 4, figsize=(FULL_W, 3.0))
    for c, gate in enumerate(GATES):
        d = predictions(fin, gate)
        for r, (q, unit, k) in enumerate([("tpd", "ps", 1e12), ("energy_cycle", "fJ", 1e15)]):
            ax = axes[r, c]
            t, p = d[f"{q}_spice"].values * k, d[f"{q}_nn"].values * k
            lim = [min(t.min(), p.min()) / 1.3, max(t.max(), p.max()) * 1.3]
            ax.plot(lim, lim, color=INK2, lw=0.7, zorder=1)
            ax.loglog(t, p, "o", ms=1.8, mew=0, alpha=0.55, color=C["blue"], zorder=2)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_aspect("equal")
            ax.text(0.05, 0.93, f"MAPE {np.mean(np.abs(p / t - 1)) * 100:.2f}%", transform=ax.transAxes,
                    fontsize=6, va="top")
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(GATE_LABEL[gate])
            ax.set_xlabel(f"SPICE {'$t_{pd}$' if q == 'tpd' else 'energy'} [{unit}]", fontsize=6.5)
            if c == 0:
                ax.set_ylabel(f"NN [{unit}]")
    fig.tight_layout(w_pad=0.3, h_pad=0.6)
    save(fig, "fig2_parity")

    print("\nFig 3: error vs delay/slew")
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.7), sharey=True)
    axes = axes.ravel()
    for i, (ax, gate) in enumerate(zip(axes, GATES)):
        d = predictions(fin, gate)
        ratio = np.concatenate([d.tphl_spice / d.slew, d.tplh_spice / d.slew])
        err = np.concatenate([ape(d, "tphl"), ape(d, "tplh")])
        ax.loglog(ratio, err, "o", ms=1.6, mew=0, alpha=0.45, color=C["blue"], label="single-edge delay")
        bins = np.logspace(np.log10(ratio.min()), np.log10(ratio.max()), 13)
        idx = np.digitize(ratio, bins)
        centers, p95 = [], []
        for b in range(1, len(bins)):
            m = idx == b
            if m.sum() >= 10:
                centers.append(np.sqrt(bins[b - 1] * bins[b]))
                p95.append(np.percentile(err[m], 95))
        ax.plot(centers, p95, color=C["orange"], lw=1.5, label="95th percentile")
        ax.axvspan(ratio.min() / 1.2, 0.1, color="#f2f2f2", zorder=0, lw=0)
        ax.set_title(GATE_LABEL[gate])
        if i >= 2:
            ax.set_xlabel("delay / input slew")
        if i % 2 == 0:
            ax.set_ylabel("|error| [%]")
    axes[0].text(0.03, 0.97, "slow-input\nregime", transform=axes[0].transAxes, fontsize=6.3,
                 va="top", color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.6, markerscale=2.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=0.8, h_pad=0.6, rect=(0, 0.07, 1, 1))
    save(fig, "fig3_error_vs_delay_slew")

# %% ========================================================================
# GAUSSIAN PROCESS BASELINE: TABLE 2
# ===========================================================================
if have("baselines", "baselines.csv") and have("final", "test_results.csv"):
    b = pd.read_csv(path("baselines") / "baselines.csv")
    nn = pd.read_csv(path("final") / "test_results.csv").rename(
        columns={"NN_MAPE_%": "MAPE_%", "NN_p95_APE_%": "p95_APE_%", "NN_max_APE_%": "max_APE_%"})
    nn["model"] = "neural network"
    allm = pd.concat([b, nn[["gate", "quantity", "model", "MAPE_%", "p95_APE_%", "max_APE_%"]]])
    names = {"gp": "Gaussian process", "neural network": "Neural network (ours)"}
    rows = []
    for m in names:                              # only the GP and the network; other rows are ignored
        if m not in set(allm.model):
            continue
        r = {"Model": names[m]}
        for q, ql in [("tpd", "tpd"), ("energy_cycle", "energy")]:
            s = allm[(allm.model == m) & (allm.quantity == q)].set_index("gate")
            r[f"{ql} MAPE % (INV / NAND2 / NOR2 / XOR2)"] = " / ".join(fmt(s.loc[g, "MAPE_%"], 2) for g in GATES)
            r[f"{ql} p95 % (worst gate)"] = fmt(s["p95_APE_%"].max(), 2)
        rows.append(r)
    add_table("baselines", "Table 2. Gaussian process baseline on identical data, split and metrics (test set)", pd.DataFrame(rows),
              "Baseline tuned on the validation set only. Same ~4,000 training rows as the network.")

    print("\nFig 8: Gaussian process vs. neural network")
    bars = []
    for m, label in [("gp", "Gaussian process"), ("neural network", "Neural network (ours)")]:
        if m in set(allm.model):
            s = allm[allm.model == m]
            bars.append((label, {q: s[s.quantity == q].set_index("gate")["MAPE_%"].to_dict()
                                 for q in ["tpd", "energy_cycle"]}))
    if len(bars) == 2:
        grouped_bars(bars, "fig8_baseline_comparison", value_labels=True)

# %% ========================================================================
# ABLATIONS: TABLE 3 (training ladder, ensemble / L-BFGS, edge-start)
# ===========================================================================
rows = []
for key, label in [("ladder_A", "A: 3,000 epochs, constant LR"), ("final", "B: 10,000 epochs, constant LR (final)"),
                   ("ladder_C", "C: 10,000 epochs, LR schedule + early stopping")]:
    if have(key, "variants.csv"):
        for var in ["best seed, adam", "ensemble, adam", "best seed, lbfgs", FINAL_VARIANT]:
            r = {"Training": label, "Variant": var}
            for q, ql in [("tpd", "tpd"), ("energy_cycle", "energy")]:
                s = variant_mape(path(key), q, var)
                r[f"{ql} MAPE % (INV / NAND2 / NOR2 / XOR2)"] = " / ".join(fmt(s[g], 3) for g in GATES)
            rows.append(r)
if rows:
    add_table("ablation_training", "Table 3. Training ablations (64-64, ~4,000 rows; test MAPE)", pd.DataFrame(rows),
              "A -> B changes only the number of epochs. B -> C changes the learning-rate schedule and early "
              "stopping together. Variants: best seed (lowest validation loss) or 3-seed ensemble; Adam only or "
              "Adam + L-BFGS.")

# %% ========================================================================
# FIG 4: TRAINING-SET SIZE (+ TABLE 5)
# ===========================================================================
print("\nFig 4: training-set size")
if have("size") and have("final", "variants.csv"):
    pts = {g: [] for g in GATES}                 # (n, tpd, energy)
    for d in sorted(path("size").glob("n*")):
        if (d / "variants.csv").exists():
            n = n_train(d)
            t, e = variant_mape(d, "tpd"), variant_mape(d, "energy_cycle")
            for g in GATES:
                pts[g].append((n[g], t[g], e[g]))
    n, t, e = n_train(path("final")), variant_mape(path("final"), "tpd"), variant_mape(path("final"), "energy_cycle")
    for g in GATES:
        pts[g].append((n[g], t[g], e[g]))
    big = path("bigdata") / "h64_8k"
    has8k = (big / "variants.csv").exists()
    if has8k:
        n8, t8, e8 = n_train(big), variant_mape(big, "tpd"), variant_mape(big, "energy_cycle")
    gp = None
    if (path("baselines") / "baselines.csv").exists():
        bl = pd.read_csv(path("baselines") / "baselines.csv")
        gp = bl[bl.model == "gp"]

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.6))
    for ax, (col, qname, qkey) in zip(axes, [(1, "delay $t_{pd}$", "tpd"), (2, "energy per cycle", "energy_cycle")]):
        for g in GATES:
            arr = np.array(sorted(pts[g]))
            ax.loglog(arr[:, 0], arr[:, col], marker=GATE_MARK[g], color=GATE_COLOR[g], lw=1.5, ms=4,
                      label=GATE_LABEL[g])
            if has8k:
                y8 = (t8 if col == 1 else e8)[g]
                ax.loglog([arr[-1, 0], n8[g]], [arr[-1, col], y8], ls=(0, (2, 1.5)), color=GATE_COLOR[g], lw=1.2)
                ax.loglog(n8[g], y8, marker=GATE_MARK[g], mfc="white", mec=GATE_COLOR[g], mew=1.1, ls="none", ms=4)
        # 1/N guide through the middle of the data
        x0 = np.array([300, 3000])
        y_ref = np.median([np.array(sorted(pts[g]))[1, col] for g in GATES]) * 1.6
        ax.loglog(x0, y_ref * (x0 / 500) ** -1, color=C["gray"], lw=0.8, ls="--")
        ax.text(x0[1], y_ref * (x0[1] / 500) ** -1, "  slope −1", fontsize=6.3, color=INK2, va="center")
        if gp is not None:
            gmean = gp[gp.quantity == qkey]["MAPE_%"].mean()
            ax.axhline(gmean, color=C["gray"], lw=0.8, ls=":")
            ax.text(170, gmean, "Gaussian process, ~4k rows", fontsize=5.8, color=INK2, va="bottom")
        ax.set_xlabel("training rows")
        ax.set_title(f"{qname}: test MAPE [%]", fontsize=7.5)
        ax.set_xlim(150, 11000)
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_major_locator(mpl.ticker.LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    if has8k:
        axes[1].plot([], [], marker="o", mfc="white", mec=INK2, ls=(0, (2, 1.5)), color=INK2,
                     label="+ 4,500 extra samples")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.3, handlelength=1.8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.14, 1, 1))
    save(fig, "fig4_training_size")

    rows = []
    for g in GATES:
        for nn_, tt_, ee_ in sorted(pts[g]):
            rows.append({"Gate": GATE_LABEL[g], "training rows": int(nn_), "tpd MAPE %": fmt(tt_), "energy MAPE %": fmt(ee_)})
        if has8k:
            rows.append({"Gate": GATE_LABEL[g], "training rows": int(n8[g]), "tpd MAPE %": fmt(t8[g]),
                         "energy MAPE %": fmt(e8[g])})
    add_table("training_size", "Table 5. Test MAPE vs training-set size (final recipe, 64-64 ensemble + L-BFGS)",
              pd.DataFrame(rows), "Nested subsets; validation and test sets fixed. Largest size uses the extra samples.")

# %% ========================================================================
# FIG 5: 2x2 SCALING (+ TABLE 6)
# ===========================================================================
print("\nFig 5: scaling 2x2")
cells = {("64-64", "~4k"): path("final"), ("64-64", "~8k"): path("bigdata") / "h64_8k",
         ("128-128", "~4k"): path("bigdata") / "h128_4k", ("128-128", "~8k"): path("bigdata") / "h128_8k"}
if all((p / "variants.csv").exists() for p in cells.values()):
    val = {(k, q): variant_mape(p, q) for k, p in cells.items() for q in ["tpd", "energy_cycle"]}
    order = [("64-64", "~4k"), ("128-128", "~4k"), ("64-64", "~8k"), ("128-128", "~8k")]
    grouped_bars([(f"{net}, ~{'4,000' if d == '~4k' else '8,300'} rows",
                   {q: val[((net, d), q)] for q in ["tpd", "energy_cycle"]}) for net, d in order],
                 "fig5_scaling_2x2", ncol=2)

    rows = []
    for (net, data), p in cells.items():
        r = {"Network": net, "Training rows": data}
        for q, ql in [("tpd", "tpd"), ("energy_cycle", "energy")]:
            r[f"{ql} MAPE % (INV / NAND2 / NOR2 / XOR2)"] = " / ".join(fmt(val[((net, data), q)][g]) for g in GATES)
        r["tpd max % (worst gate)"] = fmt(variant_mape(p, "tpd", col="max_APE_%").max(), 2)
        r["tpd p95 % (worst gate)"] = fmt(variant_mape(p, "tpd", col="p95_APE_%").max(), 2)
        rows.append(r)
    add_table("scaling_2x2", "Table 6. Scaling study: network size x training data (ensemble + L-BFGS, test set)",
              pd.DataFrame(rows), "Same validation and test sets in all four cells; extra rows from an independent run (seed 1000).")
else:
    print("  (skipped: needs the final run and nn_results_bigdata/h64_8k, h128_4k, h128_8k)")

# %% ========================================================================
# FIG 6: UNCERTAINTY FLAG
# ===========================================================================
print("\nFig 6: seed spread as an error flag")
if have("final", "predictions/test_predictions_inv.csv"):
    fin = path("final")
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.7), sharex=True, sharey=True)
    axes = axes.ravel()
    flag_rows = []
    for i, (ax, g) in enumerate(zip(axes, GATES)):
        d = predictions(fin, g)
        if "tpd_seed_spread_%" not in d:
            continue
        e, sp = ape(d, "tpd"), d["tpd_seed_spread_%"].values
        cut = np.percentile(sp, 95)
        worst = np.argsort(-e)[:10]
        caught = int(np.sum(sp[worst] > cut))
        ax.loglog(sp, e, "o", ms=1.6, mew=0, alpha=0.45, color=C["blue"], label="test points")
        ax.loglog(sp[worst], e[worst], "o", ms=3.8, mfc="none", mec=C["orange"], mew=1.0, label="10 largest errors")
        ax.axvline(cut, color=INK2, lw=0.8, ls="--")
        ax.text(0.97, 0.05, f"{caught}/10 flagged", transform=ax.transAxes, ha="right", fontsize=6.6)
        ax.set_title(GATE_LABEL[g])
        if i >= 2:
            ax.set_xlabel("seed spread [%]")
        if i % 2 == 0:
            ax.set_ylabel("|error| of $t_{pd}$ [%]")
        rho = pd.Series(sp).corr(pd.Series(e), method="spearman")
        flag_rows.append({"Gate": GATE_LABEL[g], "flag threshold (95th pct spread) %": fmt(cut, 2),
                          "10 largest errors flagged": f"{caught}/10", "Spearman rank correlation": fmt(rho, 2)})
    axes[0].plot([], [], color=INK2, lw=0.8, ls="--", label="flag threshold (top 5% spread)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=0.8, h_pad=0.6, rect=(0, 0.07, 1, 1))
    save(fig, "fig6_uncertainty_flag")
    add_table("uncertainty_flag", "Table 7. Seed spread as an error flag (final model, tpd, test set)",
              pd.DataFrame(flag_rows), "Flag = the 5% of predictions with the largest spread between the 3 networks.")

# %% ========================================================================
# FIG 7: EXTRAPOLATION (+ TABLE 8)
# ===========================================================================
print("\nFig 7: extrapolation")
if have("extrap", "extrapolation_summary.csv"):
    ex = pd.read_csv(path("extrap") / "extrapolation_summary.csv")
    splits = list(dict.fromkeys(ex.held_out))
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.9), sharey=True)
    labels = [f"{s}   {GATE_LABEL[g]}" for s in splits for g in GATES]
    ypos = np.arange(len(labels))[::-1]
    for ax, (q, qname) in zip(axes, [("tpd", "$t_{pd}$ MAPE [%]"), ("energy_cycle", "energy MAPE [%]")]):
        s = ex[ex.quantity == q].set_index(["held_out", "gate"])
        inside = [s.loc[(sp, g), "MAPE_inside_%"] for sp in splits for g in GATES]
        outside = [s.loc[(sp, g), "MAPE_outside_%"] for sp in splits for g in GATES]
        for y, a, b in zip(ypos, inside, outside):
            ax.plot([a, b], [y, y], color=GRID, lw=2, zorder=1)
        ax.scatter(inside, ypos, s=18, color=C["blue"], zorder=2, label="inside training range")
        ax.scatter(outside, ypos, s=18, color=C["orange"], zorder=2, label="held-out range")
        ax.set_xscale("log")
        ax.tick_params(labelsize=6)
        ax.set_xlabel(qname)
        ax.grid(axis="y", visible=False)
        for k in range(1, len(splits)):
            ax.axhline(len(labels) - k * len(GATES) - 0.5, color=GRID, lw=0.6)
        ax.xaxis.set_major_locator(mpl.ticker.LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels, fontsize=6.5)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.07, 1, 1))
    save(fig, "fig7_extrapolation")

    rows = []
    for _, r in ex.iterrows():
        rows.append({"Held out": r.held_out, "Gate": GATE_LABEL.get(r.gate, r.gate), "Quantity": r.quantity,
                     "MAPE inside %": fmt(r["MAPE_inside_%"]), "MAPE outside %": fmt(r["MAPE_outside_%"]),
                     "ratio": fmt(r["outside/inside"], 1),
                     "outside by distance (near / mid / far) %": " / ".join(
                         fmt(r[f"MAPE_outside_third{i}_%"], 2) for i in (1, 2, 3)),
                     "outside points flagged %": fmt(r.get("outside_flagged_%"), 0)})
    add_table("extrapolation", "Table 8. Extrapolation: model retrained without ~20% of one input's range (test set)",
              pd.DataFrame(rows), "Flag threshold = 95th percentile of the seed spread of inside points (5% of inside points flagged).")

# %% ========================================================================
# 95% CONFIDENCE INTERVALS (percentile bootstrap over test points): TABLES 9-11
# ===========================================================================
BOOT_RESAMPLES = 2000
rng = np.random.default_rng(0)


def boot_mean_ci(e):
    idx = rng.integers(0, len(e), (BOOT_RESAMPLES, len(e)))
    return np.percentile(e[idx].mean(1), [2.5, 97.5])


def boot_ratio_ci(e_other, e_ref):
    """Paired: the same resampled test points for both models. Ratio = other MAPE / reference MAPE."""
    idx = rng.integers(0, len(e_ref), (BOOT_RESAMPLES, len(e_ref)))
    return np.percentile(e_other[idx].mean(1) / e_ref[idx].mean(1), [2.5, 97.5])


def ci_txt(m, lo, hi, d=3):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


QS = [("tpd", "tpd"), ("energy_cycle", "energy")]
if have("final", "predictions/test_predictions_inv.csv"):
    fin = path("final")
    ref = {g: predictions(fin, g) for g in GATES}

    rows = []
    for g in GATES:
        r = {"Gate": GATE_LABEL[g]}
        for q, ql in QS:
            e = ape(ref[g], q)
            r[f"{ql} MAPE % [95% CI]"] = ci_txt(e.mean(), *boot_mean_ci(e))
        rows.append(r)
    add_table("ci_final", "Table 9. Final model: test MAPE with 95% bootstrap confidence intervals", pd.DataFrame(rows),
              f"Percentile bootstrap over test points, {BOOT_RESAMPLES} resamples.")

    # paired ratios against the final model (ratio > 1: the final model is more accurate)
    others = []
    bdir = path("baselines") / "predictions"
    if (bdir / "gp_inv.csv").exists():
        others.append(("Gaussian process", {g: pd.read_csv(bdir / f"gp_{g}.csv").rename(
            columns={f"{q}_pred": f"{q}_nn" for q, _ in QS}) for g in GATES}))
    for key, label in [("ladder_A", "A: 3,000 epochs"), ("ladder_C", "C: LR schedule + early stop")]:
        if (path(key) / "predictions" / "test_predictions_inv.csv").exists():
            others.append((label, {g: predictions(path(key), g) for g in GATES}))
    for sub, label in [("h64_8k", "64-64, ~8,300 rows"), ("h128_4k", "128-128, ~4,000 rows"),
                       ("h128_8k", "128-128, ~8,300 rows")]:
        if (path("bigdata") / sub / "predictions" / "test_predictions_inv.csv").exists():
            others.append((label, {g: predictions(path("bigdata") / sub, g) for g in GATES}))
    rows = []
    for label, pred in others:
        r = {"Compared with final model (B)": label}
        for q, ql in QS:
            cells = []
            for g in GATES:
                a = ref[g][["sample_id", f"{q}_spice", f"{q}_nn"]].merge(
                    pred[g][["sample_id", f"{q}_spice", f"{q}_nn"]], on="sample_id", suffixes=("_ref", "_oth"))
                e_ref = 100 * np.abs(a[f"{q}_nn_ref"] / a[f"{q}_spice_ref"] - 1).values
                e_oth = 100 * np.abs(a[f"{q}_nn_oth"] / a[f"{q}_spice_oth"] - 1).values
                ratio = e_oth.mean() / e_ref.mean()
                lo, hi = boot_ratio_ci(e_oth, e_ref)
                cells.append(f"{ratio:.2f} [{lo:.2f}, {hi:.2f}]" + ("*" if lo <= 1 <= hi else ""))
            r[f"{ql} MAPE ratio (INV / NAND2 / NOR2 / XOR2)"] = " / ".join(cells)
        rows.append(r)
    if rows:
        add_table("ci_ratios", "Table 10. MAPE ratio to the final model, with paired 95% bootstrap intervals",
                  pd.DataFrame(rows), "Ratio = other model's MAPE / final model's MAPE on the same test points; "
                  "> 1 means the final model is more accurate. * = interval includes 1 (difference not clear).")

if have("extrap"):
    OPS = {"<=": np.less_equal, ">=": np.greater_equal, "<": np.less, ">": np.greater}
    rows = []
    for run in sorted(p for p in path("extrap").iterdir() if (p / "run_settings.json").exists()):
        ex_set = json.load(open(run / "run_settings.json")).get("extrap")
        if not ex_set or not (run / "predictions" / "test_predictions_inv.csv").exists():
            continue
        col, op, thr = ex_set
        for g in GATES:
            d = predictions(run, g)
            out = OPS[op](d[col].values, thr)
            for q, ql in QS:
                e = ape(d, q)
                rows.append({"Held out": f"{col} {op} {thr:g}", "Gate": GATE_LABEL[g], "Quantity": ql,
                             "MAPE inside % [95% CI]": ci_txt(e[~out].mean(), *boot_mean_ci(e[~out])),
                             "MAPE outside % [95% CI]": ci_txt(e[out].mean(), *boot_mean_ci(e[out]))})
    if rows:
        add_table("ci_extrapolation", "Table 11. Extrapolation: MAPE inside and outside the training range, "
                  "with 95% bootstrap intervals", pd.DataFrame(rows),
                  f"Percentile bootstrap over the test points of each group, {BOOT_RESAMPLES} resamples.")

# %% ========================================================================
# ALL TABLES AS MARKDOWN
# ===========================================================================
with open(OUT / "tables.md", "w", encoding="utf-8") as f:
    for title, df, note in tables:
        f.write(f"### {title}\n\n")
        cols = list(df.columns)
        f.write("| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n")
        for _, r in df.iterrows():
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
        f.write(f"\n{note}\n\n" if note else "\n")
print(f"\nDone: {len(tables)} tables in {OUT / 'tables.md'}; figures in {OUT}")
