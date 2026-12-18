#!/usr/bin/env python3
"""
Automated SPICE dataset generation for NN-based delay / energy prediction.

Pipeline:  parameter sampling (Latin Hypercube) -> netlist generation ->
           parallel ngspice batch runs -> .measure parsing -> CSV

Each row of the output CSV is one simulated design point:
    inputs : wn, beta (=wp/wn), wp (derived), l, vdd, slew, freq, cload, temp
             (wn/wp = reference-inverter widths; series-stacked transistors
              are drawn 2x wider, as in a standard-cell library)
    outputs: tphl, tplh, tpd, t_rise_out, t_fall_out,
             energy_cycle, energy_dyn, p_leak, avg_power
    flags  : status ("ok" / "ok_partial_swing" / "fail_*"),
             full_swing (1 = output settled within 2% of both rails each cycle)

All values are SI units (m, V, s, Hz, F, J, W), temperature in deg C.

How to run
----------
  From an IDE: edit RUN_SETTINGS below and press Run.

  From a terminal (arguments override RUN_SETTINGS):
  # quick smoke test with the built-in (Level-1) test models
  python gen_dataset.py --n 50 --out data_test.csv

  # real run with a PTM 45nm BSIM4 model card, all four gates
  # (writes ptm45_inv.csv, ptm45_nand2.csv, ... one file per gate)
  python gen_dataset.py --n 5000 --circuit all \
      --model-file models/45nm_HP.pm --nmos nmos --pmos pmos \
      --workers 8 --out ptm45.csv

  # SkyWater 130nm (devices are subcircuits, sizes in um)
  python gen_dataset.py --n 5000 --circuit nand2 \
      --model-lib /path/to/sky130.lib.spice tt \
      --nmos sky130_fd_pr__nfet_01v8 --pmos sky130_fd_pr__pfet_01v8 \
      --device-prefix X --size-scale 1e6 --space sky130 --out sky130.csv

  # only write netlists (no simulation) to inspect them
  python gen_dataset.py --n 5 --dry-run --keep-netlists

The run is resumable: re-run the same command and finished sample_ids are skipped.
The sampled design points are saved to <out>_<gate>.plan.csv. The same --seed gives
the same design points for every gate, so the gates can be compared point by point.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scipy.stats import qmc

# ============================================================================
# 0. RUN SETTINGS  -- edit these, then press "Run" in your IDE.
#    (They are used whenever the script is started without command-line
#    arguments. Command-line arguments, if given, override them completely.)
# ============================================================================
RUN_SETTINGS = {
    "n": 4500,                    # number of design points to simulate
    # gates to simulate; each one gets its own CSV ("all" = every gate)
    "circuit": ["inv", "nand2", "nor2", "xor2"],
    "space": "45nm",            # parameter ranges: "45nm" or "sky130"
    "out": "ptm45v5_extra.csv",       # base name -> ptm45v5_inv.csv, ptm45v5_nand2.csv, ...
    "workers": 4,               # simulations run in parallel (~ CPU cores - 1)
    "seed": 1000,

    # Path to ngspice. On Windows use the CONSOLE version, ngspice_con.exe
    "ngspice": r"C:\Spice64\bin\ngspice_con.exe",

    # ---- transistor models
    # "auto"  = use the model file (.pm) found in the same folder as this script
    # a path  = use that file, e.g. r"C:\projects\nn_delay\45nm_HP.pm"
    #           (any slash style works; a relative path means: next to this script)
    # None    = built-in Level-1 TEST models (pipeline testing only)
    "model_file": "auto",
    # sky130 example: "model_lib": [r"C:/pdk/skywater-pdk-libs-sky130_fd_pr/models/sky130.lib.spice", "tt"]
    "model_lib": None,
    "nmos": None,               # None = read from the model file; or e.g. "sky130_fd_pr__nfet_01v8"
    "pmos": None,               # None = read from the model file; or e.g. "sky130_fd_pr__pfet_01v8"
    "device_prefix": "M",       # "M" for PTM, "X" for sky130
    "size_scale": 1.0,          # 1.0 for PTM, 1e6 for sky130 (sizes in um)

    "retry_failed": False,      # True = re-simulate rows that failed in an earlier run
    "keep_netlists": False,     # keep every .cir file in sim_work/
    "dry_run": False,           # True = only write netlists, don't simulate
    # After each gate, re-simulate this many "ok" samples with 4x smaller time
    # steps and 10x tighter tolerance, and report how much the results change
    # (= numerical accuracy of the dataset). 0 = off.
    "accuracy_check": 10,
}

# ----------------------------------------------------------------------------
# 1. PARAMETER SPACES   (name: (low, high, scale))   scale = "lin" | "log"
#    Edit these ranges to match your technology.
# ----------------------------------------------------------------------------
PARAM_SPACES = {
    # roughly 45 nm-class ranges (PTM 45nm or the built-in test models)
    "45nm": {
        "wn":    (90e-9,   2e-6,    "log"),   # NMOS width
        "beta":  (1.0,     4.0,     "lin"),   # PMOS/NMOS width ratio, wp = beta * wn
        "l":     (45e-9,   90e-9,   "lin"),   # channel length
        "vdd":   (0.6,     1.1,     "lin"),   # supply
        "slew":  (5e-12,   300e-12, "log"),   # input 10-90% transition time
        "freq":  (50e6,    2e9,     "log"),   # input toggle frequency
        "cload": (0.5e-15, 50e-15,  "log"),   # output load
        "temp":  (-40.0,   125.0,   "lin"),   # temperature (C)
    },
    # SkyWater 130nm 1.8 V devices
    "sky130": {
        "wn":    (0.42e-6, 5e-6,    "log"),
        "beta":  (1.0,     4.0,     "lin"),
        "l":     (0.15e-6, 0.5e-6,  "lin"),
        "vdd":   (1.2,     1.95,    "lin"),
        "slew":  (10e-12,  1e-9,    "log"),
        "freq":  (10e6,    500e6,   "log"),
        "cload": (1e-15,   100e-15, "log"),
        "temp":  (-40.0,   125.0,   "lin"),
    },
}

# Constraint: input edge must be short compared to the period, otherwise
# the waveform never settles. Points violating this are resampled.
MAX_SLEW_FRACTION_OF_PERIOD = 0.05

# ----------------------------------------------------------------------------
# 2. BUILT-IN TEST MODELS  (Level-1, for checking the pipeline only!)
#    Use a real model card (PTM / PDK) for the actual dataset.
# ----------------------------------------------------------------------------
BUILTIN_MODELS = """
* --- built-in Level-1 test models: NOT physically accurate, pipeline testing only ---
.model nmos_t NMOS (LEVEL=1 VTO=0.40 KP=280u GAMMA=0.4 PHI=0.8 LAMBDA=0.3
+ TOX=1.2n CGSO=0.3n CGDO=0.3n CJ=1m CJSW=0.1n)
.model pmos_t PMOS (LEVEL=1 VTO=-0.40 KP=120u GAMMA=0.4 PHI=0.8 LAMBDA=0.3
+ TOX=1.2n CGSO=0.3n CGDO=0.3n CJ=1m CJSW=0.1n)
"""

# ----------------------------------------------------------------------------
# 3. CIRCUIT TEMPLATES
#    Node names: in (switching input), out, vdd, 0.
#    Side inputs of multi-input gates are tied to a fixed value so that
#    the switching input controls the output.
#    {P}=device prefix, {nmos}/{pmos}=model names, sizes already scaled.
#    Sizing follows standard-cell practice ("matched drive"): wn and wp are the
#    widths of a reference inverter, and every transistor in a series stack of
#    k devices is k times wider ({wn2}/{wp2} = 2x), so each gate's worst-case
#    pull-up and pull-down are as strong as that inverter's. The sampled
#    wn / beta / wp therefore describe the drive strength of every gate.
#
#    Each entry is (netlist, inverting). inverting=True means a rising input
#    gives a falling output; this decides how delays are measured.
# ----------------------------------------------------------------------------
CIRCUITS = {
    "inv": ("""
{P}P out in vdd vdd {pmos} W={wp} L={l}
{P}N out in 0   0   {nmos} W={wn} L={l}
""", True),
    # NAND2: input A switches (top NMOS, next to output), B tied to VDD.
    # Series NMOS are 2x wide so the pull-down matches the reference inverter.
    "nand2": ("""
{P}PA out in  vdd vdd {pmos} W={wp} L={l}
{P}PB out vdd vdd vdd {pmos} W={wp} L={l}
{P}NA out in  n1  0   {nmos} W={wn2} L={l}
{P}NB n1  vdd 0   0   {nmos} W={wn2} L={l}
""", True),
    # NOR2: input A switches (bottom PMOS, next to output), B tied to GND.
    # Series PMOS are 2x wide so the pull-up matches the reference inverter.
    "nor2": ("""
{P}PB n1  0   vdd vdd {pmos} W={wp2} L={l}
{P}PA out in  n1  vdd {pmos} W={wp2} L={l}
{P}NA out in  0   0   {nmos} W={wn} L={l}
{P}NB out 0   0   0   {nmos} W={wn} L={l}
""", True),
    # XOR2: static CMOS XOR (12T style) with an inverter generating A'.
    #   Y = A.B' + A'.B
    #   pull-up  : (A || B) in series with (A' || B')
    #   pull-down: (A series B) || (A' series B')
    # B is tied to GND (B' = VDD), so Y = A: the gate acts as a
    # NON-inverting buffer and the input inverter's delay is included.
    # Every conducting path in the core has 2 transistors in series, so all
    # core devices are 2x wide; the internal A' inverter is 1x (wn, wp).
    "xor2": ("""
* input inverter: inb = A'
{P}PI inb in  vdd vdd {pmos} W={wp} L={l}
{P}NI inb in  0   0   {nmos} W={wn} L={l}
* pull-up network
{P}P1 n1  in  vdd vdd {pmos} W={wp2} L={l}
{P}P2 n1  0   vdd vdd {pmos} W={wp2} L={l}
{P}P3 out inb n1  vdd {pmos} W={wp2} L={l}
{P}P4 out vdd n1  vdd {pmos} W={wp2} L={l}
* pull-down network
{P}N1 out in  n2  0   {nmos} W={wn2} L={l}
{P}N2 n2  0   0   0   {nmos} W={wn2} L={l}
{P}N3 out inb n3  0   {nmos} W={wn2} L={l}
{P}N4 n3  vdd 0   0   {nmos} W={wn2} L={l}
""", False),
}

INPUT_COLS = ["wn", "beta", "wp", "l", "vdd", "slew", "freq", "cload", "temp"]
OUTPUT_COLS = ["tphl", "tplh", "tpd", "t_rise_out", "t_fall_out",
               "energy_cycle", "energy_dyn", "p_leak", "avg_power"]
CSV_COLS = ["sample_id", "circuit"] + INPUT_COLS + OUTPUT_COLS + ["full_swing", "status", "sim_attempt"]


# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------
def sample_parameters(space: dict, n: int, seed: int) -> list[dict]:
    """Latin Hypercube sampling with log/lin scaling and constraint rejection."""
    names = list(space)
    samples: list[dict] = []
    batch_seed = seed
    while len(samples) < n:
        sampler = qmc.LatinHypercube(d=len(names), seed=batch_seed)
        u = sampler.random(n=max(n - len(samples), 16) * 2)
        batch_seed += 1
        for row in u:
            p = {}
            for x, name in zip(row, names):
                lo, hi, scale = space[name]
                if scale == "log":
                    p[name] = float(math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))))
                else:
                    p[name] = float(lo + x * (hi - lo))
            if p["slew"] <= MAX_SLEW_FRACTION_OF_PERIOD / p["freq"]:
                p["wp"] = p["beta"] * p["wn"]          # derived PMOS width
                samples.append({k: p[k] for k in INPUT_COLS})
            if len(samples) == n:
                break
    return samples


# ----------------------------------------------------------------------------
# Solver settings. A simulation that aborts (e.g. "Timestep too small") is
# retried with the next, more forgiving setting before it is marked failed.
#   rshunt=1e12 puts a 1 TOhm resistor from every node to ground, so no node
#   can float (e.g. the inner node of the XOR's permanently-off branch).
#   It adds ~1 pA per node, far below real leakage currents.
# ----------------------------------------------------------------------------
# Largest internal time step ngspice may take. Fast 45 nm edges last only a few
# ps, so a 1 ps cap keeps every transition well resolved (delays and energy).
TMAX_CAP = 1e-12

# Supply-charge meter capacitance: v(qm) = delivered charge / QMETER_C.
# 1 fF turns femtocoulombs into volts, so ngspice's accuracy control works on it.
QMETER_C = 1e-15

# Accuracy self-check ("fine" runs): time steps this many times smaller and
# reltol 10x tighter than a normal run.
FINE_FACTOR = 4

SOLVER_ATTEMPTS = [
    ".options reltol=1e-4 abstol=1e-12 vntol=1e-6 rshunt=1e12",
    ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 rshunt=1e12 method=gear",
    ".options reltol=1e-3 abstol=1e-11 vntol=1e-5 rshunt=1e10 method=gear gmin=1e-10 itl4=100",
]

# ----------------------------------------------------------------------------
# Netlist generation
# ----------------------------------------------------------------------------
def timing(p: dict) -> dict:
    """Stimulus timing shared by the netlist writer and the result parser."""
    per = 1.0 / p["freq"]
    tr = p["slew"] / 0.8                 # PULSE edge is 0-100%; slew is 10-90%
    td = per / 4                         # initial delay before first rising edge
    t0 = td + per                        # 2nd input rising edge starts here (measured period)
    return dict(per=per, tr=tr, pw=per / 2 - tr, td=td, t0=t0,
                t_in_rise=t0,            # input rising edge of the measured period
                t_in_fall=t0 + per / 2,  # input falling edge of the measured period
                tstop=t0 + per + per / 4)


# Output-edge measurements. For each output transition we ask ngspice for the
# times the output crosses its start level, 50% and end level, measured
# RELATIVE to the input edge that causes it (TRIG AT=edge, TD=edge). Relative
# times keep full precision: absolute times (tens of ns) would be printed with
# only ~0.01 ps resolution. Two candidates are requested for the
# start and 50% levels, because an input edge can couple a small bump onto the
# output before the real transition (seen in the XOR). Python then keeps the
# last crossing before the transition completes, i.e. the real one.
EDGE_LEVELS = {"r": ("RISE", 0.1, 0.9), "f": ("FALL", 0.9, 0.1)}

# A row is "ok" only if the output settles within this fraction of VDD of each
# rail before the next input edge; otherwise it is "ok_partial_swing".
SETTLE_TOL = 0.02


def edge_meas_lines(vdd: float, t_edge: float, edge: str) -> list[str]:
    direction, start, end = EDGE_LEVELS[edge]
    lines = []
    for tag, level, counts in (("s", start, (1, 2)), ("m", 0.5, (1, 2)), ("e", end, (1,))):
        for k in counts:
            lines.append(f"meas tran o{edge}_{tag}{k} trig at={t_edge:.12g} "
                         f"targ v(out) val={level * vdd:.12g} td={t_edge:.12g} {direction.lower()}={k}")
    return lines


def edge_result(meas: dict, edge: str, window: float, tr: float):
    """Return (delay, transition_time) for one output edge; None where not measurable.

    All crossing times are relative to the start of the input edge that causes
    this output edge. window = time until the following input edge; crossings
    after it belong to the next cycle and are ignored (gate did not finish).
    """
    def get(name):
        v = meas.get(name)
        return v if v is not None and 0 <= v < window else None

    t_end = get(f"o{edge}_e1")
    mids = [t for t in (get(f"o{edge}_m1"), get(f"o{edge}_m2")) if t is not None]
    if t_end is not None:
        mids = [t for t in mids if t <= t_end]
    if not mids:
        return None, None
    t_mid = max(mids) if t_end is not None else min(mids)
    delay = t_mid - tr / 2                        # input crosses 50% half-way up its ramp

    trans = None
    if t_end is not None:
        starts = [t for t in (get(f"o{edge}_s1"), get(f"o{edge}_s2")) if t is not None and t <= t_mid]
        if starts:
            trans = t_end - max(starts)
    return delay, trans


def build_netlist(sample_id: int, p: dict, cfg, attempt: int = 0) -> str:
    vdd = p["vdd"]
    T = timing(p)
    per, tr, t0 = T["per"], T["tr"], T["t0"]
    fine = getattr(cfg, "fine", False)
    tmax = min(per / 400, tr / 10, TMAX_CAP) / (FINE_FACTOR if fine else 1)
    tstep = tmax
    options = SOLVER_ATTEMPTS[attempt]
    if fine:
        options = re.sub(r"reltol=([0-9.e+-]+)", lambda m: f"reltol={float(m.group(1)) / 10:g}", options)
    t_qon = t0 - per / 8          # charge meter switches on just before the measured period

    s = cfg.size_scale
    template, inverting = CIRCUITS[cfg.circuit]
    devices = template.format(
        P=cfg.device_prefix, nmos=cfg.nmos, pmos=cfg.pmos,
        wn=f"{p['wn']*s:.12g}", wp=f"{p['wp']*s:.12g}", l=f"{p['l']*s:.12g}",
        wn2=f"{2*p['wn']*s:.12g}", wp2=f"{2*p['wp']*s:.12g}",
    )

    if cfg.model_lib:
        models = f'.lib "{cfg.model_lib[0]}" {cfg.model_lib[1]}'
    elif cfg.model_file:
        models = f'.include "{cfg.model_file}"'
    else:
        models = BUILTIN_MODELS

    # which input edge causes the rising / falling output edge
    t_out_rise = T["t_in_fall"] if inverting else T["t_in_rise"]
    t_out_fall = T["t_in_rise"] if inverting else T["t_in_fall"]
    edge_meas = "\n".join(edge_meas_lines(vdd, t_out_rise, "r") +
                          edge_meas_lines(vdd, t_out_fall, "f"))

    return f"""* sample {sample_id}  circuit={cfg.circuit}  solver attempt {attempt + 1}
{models}
.temp {p['temp']:.4g}
{options}

VDD vdd 0 DC {vdd:.12g}
VIN in  0 DC 0 PULSE(0 {vdd:.12g} {T['td']:.12g} {tr:.12g} {tr:.12g} {T['pw']:.12g} {per:.12g})
{devices}
CL out 0 {p['cload']:.12g}

* --- supply charge meter (not part of the circuit) ---
* Bq copies the current delivered by VDD into Cq from t_qon on, so
* v(qm) = delivered charge / Cq, integrated under ngspice's own accuracy control.
Bq 0 qm I = -i(VDD) * u(time - {t_qon:.12g})
Cq qm 0 {QMETER_C:g}

* The analyses run as an explicit script so that each one keeps its own data:
* first a DC analysis for static leakage, then the transient for delay/energy.
.control
* --- static leakage: input held at 0 V and at VDD ---
dc VIN 0 {vdd:.12g} {vdd:.12g}
let i_leak_lo = vdd#branch[0]
let i_leak_hi = vdd#branch[1]
print i_leak_lo
print i_leak_hi
* --- transient ---
tran {tstep:.6g} {T['tstop']:.12g} 0 {tmax:.6g}
* output edge crossings (delays and 10-90% transition times are computed
* from these in Python, each relative to its own input edge)
{edge_meas}
* supply charge over exactly one period, read from the charge meter
* (energy = VDD * Cq * (q_end - q_start)); q_cycle is kept only as a
* "transient completed" indicator
meas tran q_start find v(qm) at={t0:.12g}
meas tran q_end find v(qm) at={t0+per:.12g}
meas tran q_cycle integ i(vdd) from={t0:.12g} to={t0+per:.12g}
* settling check: output level just before the next input edge
meas tran v_end_hi find v(out) at={t_out_rise + per / 2:.12g}
meas tran v_end_lo find v(out) at={t_out_fall + per / 2:.12g}
.endc
.end
"""


# ----------------------------------------------------------------------------
# Simulation + parsing
# ----------------------------------------------------------------------------
MEAS_RE = re.compile(r"^\s*([a-z_][a-z0-9_]*)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)", re.I)


def parse_measures(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = MEAS_RE.match(line)
        if m:
            out[m.group(1).lower()] = float(m.group(2))
    return out


def run_one(sample_id: int, p: dict, cfg, workdir: Path) -> dict:
    row = {"sample_id": sample_id, "circuit": cfg.circuit, **p}
    for c in OUTPUT_COLS:
        row[c] = ""
    row["full_swing"] = ""
    row["sim_attempt"] = ""

    cir = workdir / f"s{sample_id:06d}.cir"
    log = workdir / f"s{sample_id:06d}.log"

    if cfg.dry_run:
        cir.write_text(build_netlist(sample_id, p, cfg))
        row["status"] = "dry_run"
        return row

    # Run; if the analysis aborts, retry with a more robust solver.
    # (A slow gate that simply never switches is NOT retried: the simulation
    # completed fine, only the delay crossings are missing.)
    for attempt in range(len(SOLVER_ATTEMPTS)):
        cir.write_text(build_netlist(sample_id, p, cfg, attempt))
        try:
            res = subprocess.run([cfg.ngspice, "-b", str(cir)], capture_output=True,
                                 text=True, timeout=cfg.timeout)
            text = res.stdout + "\n" + res.stderr
        except subprocess.TimeoutExpired:
            text = "fail_timeout"
            continue
        except FileNotFoundError:
            raise SystemExit(f"ngspice executable not found: {cfg.ngspice}")
        got = parse_measures(text)
        aborted = (any(k not in got for k in ("q_cycle", "i_leak_lo", "i_leak_hi"))
                   or "timestep too small" in text.lower()
                   or "simulation(s) aborted" in text.lower())
        if not aborted:
            break
    row["sim_attempt"] = attempt + 1

    if text == "fail_timeout":
        row["status"] = "fail_timeout"
        return row

    meas = parse_measures(text)
    if "q_cycle" not in meas:          # transient never completed, even after retries
        row["status"] = "fail_sim_aborted"
        log.write_text(text)
        return row
    missing = [k for k in ("i_leak_hi", "i_leak_lo", "v_end_hi", "v_end_lo", "q_start", "q_end")
               if k not in meas]
    if missing:
        row["status"] = "fail_meas:" + "|".join(missing)
        log.write_text(text)
        return row

    # --- delays and transition times, each relative to its own input edge ---
    T = timing(p)
    tplh, t_rise = edge_result(meas, "r", T["per"] / 2, T["tr"])
    tphl, t_fall = edge_result(meas, "f", T["per"] / 2, T["tr"])

    vdd, per = p["vdd"], T["per"]
    e_cycle = vdd * QMETER_C * (meas["q_end"] - meas["q_start"])
    p_leak = -vdd * 0.5 * (meas["i_leak_hi"] + meas["i_leak_lo"])   # 50% duty cycle
    row.update(
        t_rise_out="" if t_rise is None else t_rise,
        t_fall_out="" if t_fall is None else t_fall,
        energy_cycle=e_cycle, energy_dyn=e_cycle - p_leak * per,
        p_leak=p_leak, avg_power=e_cycle / per,
    )
    # settled: the output got within SETTLE_TOL of each rail before the input
    # switched again (otherwise the next transition starts from a wrong level)
    swing_ok = (meas["v_end_hi"] >= (1 - SETTLE_TOL) * vdd and
                meas["v_end_lo"] <= SETTLE_TOL * vdd)
    row["full_swing"] = int(swing_ok)

    missing = [n for n, v in (("tphl", tphl), ("tplh", tplh)) if v is None]
    if missing:
        row["status"] = "fail_meas:" + "|".join(missing)
        log.write_text(text)
        return row
    row.update(tphl=tphl, tplh=tplh, tpd=0.5 * (tphl + tplh))
    if tphl <= 0 or tplh <= 0 or e_cycle <= 0 or p_leak < 0:
        row["status"] = "fail_nonphysical"
        log.write_text(text)
    else:
        row["status"] = "ok" if swing_ok else "ok_partial_swing"

    if not cfg.keep_netlists:
        cir.unlink(missing_ok=True)
    return row


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
MODEL_EXTS = {".pm", ".mod", ".model", ".sp", ".spi", ".spice", ".inc", ".lib", ".txt"}
MODEL_LINE_RE = re.compile(r"^\s*\.model\s+(\S+)\s+(nmos|pmos)\b(.*)$", re.I | re.M)
LEVEL_RE = re.compile(r"\blevel\s*=\s*(\d+)", re.I)


def read_model_names(path: Path) -> dict:
    """Return {"nmos": [(name, level), ...], "pmos": [...]} from a SPICE model file."""
    text = path.read_text(errors="ignore")
    found = {"nmos": [], "pmos": []}
    for m in MODEL_LINE_RE.finditer(text):
        name, kind, rest = m.group(1), m.group(2).lower(), m.group(3)
        # the level is usually on the same line or the next continuation line
        tail = text[m.end(): m.end() + 200]
        lv = LEVEL_RE.search(rest) or LEVEL_RE.search(tail)
        found[kind].append((name, lv.group(1) if lv else "?"))
    return found


def find_model_file(folder: Path) -> Path:
    """Pick the model file in `folder` that defines both an NMOS and a PMOS model."""
    candidates = []
    for f in sorted(folder.iterdir()):
        # also accept files Windows saved as e.g. 45nm_HP.pm.txt
        exts = {e.lower() for e in f.suffixes}
        if f.is_file() and exts & MODEL_EXTS and f.stat().st_size < 20_000_000:
            names = read_model_names(f)
            if names["nmos"] and names["pmos"]:
                candidates.append(f)
    pm = [f for f in candidates if ".pm" in (e.lower() for e in f.suffixes)]
    if len(pm) == 1:
        return pm[0]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        sys.exit(f"No transistor model file found in {folder}\n"
                 f"Put your PTM .pm file in that folder, or set \"model_file\" in "
                 f"RUN_SETTINGS to its full path.")
    listing = "\n".join(f"  {c.name}" for c in candidates)
    sys.exit(f"Several model files found in {folder}:\n{listing}\n"
             f"Set \"model_file\" in RUN_SETTINGS to the one you want.")


def pick_name(choices: list, kind: str) -> str:
    """Prefer a model literally called nmos/pmos, otherwise the first one."""
    for name, _ in choices:
        if name.lower() == kind:
            return name
    return choices[0][0]


def resolve_models(cfg):
    """Fill cfg.model_file (absolute, forward slashes) and cfg.nmos / cfg.pmos."""
    if cfg.model_lib:                                   # PDK library (e.g. sky130)
        cfg.model_lib[0] = Path(cfg.model_lib[0].strip().strip('"')).expanduser().resolve().as_posix()
        cfg.nmos, cfg.pmos = cfg.nmos or "nmos", cfg.pmos or "pmos"
        return False

    mf = (cfg.model_file or "").strip().strip('"').strip("'")
    if mf.lower() in ("", "none", "builtin"):
        cfg.model_file = None
        cfg.nmos, cfg.pmos = cfg.nmos or "nmos_t", cfg.pmos or "pmos_t"
        return True

    if mf.lower() == "auto":
        path = find_model_file(Path.cwd())
    else:
        path = Path(mf.replace("\\", "/")).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists() and path.with_name(path.name + ".txt").exists():
            path = path.with_name(path.name + ".txt")       # Windows added .txt
        if not path.is_file():
            sys.exit(f"Model file not found: {path}\nCheck the \"model_file\" path in RUN_SETTINGS.")
    path = path.resolve()

    names = read_model_names(path)
    for kind in ("nmos", "pmos"):
        if not names[kind]:
            sys.exit(f"No '.model <name> {kind}' line found in {path}. Is this a SPICE model file?")
    if cfg.nmos is None:
        cfg.nmos = pick_name(names["nmos"], "nmos")
    if cfg.pmos is None:
        cfg.pmos = pick_name(names["pmos"], "pmos")
    for kind, chosen in (("nmos", cfg.nmos), ("pmos", cfg.pmos)):
        if chosen.lower() not in (n.lower() for n, _ in names[kind]):
            sys.exit(f"{kind.upper()} model '{chosen}' is not in {path.name}. "
                     f"Models in the file: {', '.join(n for n, _ in names[kind])}")

    level = {n.lower(): lv for n, lv in names["nmos"] + names["pmos"]}
    cfg.model_file = path.as_posix()                    # forward slashes for ngspice
    print(f"Model file : {path}")
    print(f"NMOS model : {cfg.nmos} (level {level[cfg.nmos.lower()]})")
    print(f"PMOS model : {cfg.pmos} (level {level[cfg.pmos.lower()]})")
    if len(names["nmos"]) > 1 or len(names["pmos"]) > 1:
        print("  (file defines several models; set \"nmos\"/\"pmos\" in RUN_SETTINGS to choose others)")
    return False


def settings_to_argv(settings: dict) -> list[str]:
    """Turn RUN_SETTINGS into the equivalent command-line argument list."""
    argv = []
    for key, val in settings.items():
        flag = "--" + key.replace("_", "-")
        if val is None or val is False:
            continue
        if val is True:
            argv.append(flag)
        elif isinstance(val, (list, tuple)):
            argv += [flag, *map(str, val)]
        else:
            argv += [flag, str(val)]
    return argv


SPICEINIT_SKY130 = "* created by gen_dataset.py: ngspice compatibility mode for sky130\nset ngbehavior=hsa\nset ng_nomodcheck\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000, help="number of samples")
    ap.add_argument("--circuit", nargs="+", choices=list(CIRCUITS) + ["all"], default=["inv"],
                    help="one or more gates (or 'all'); each gets its own CSV")
    ap.add_argument("--space", choices=list(PARAM_SPACES), default="45nm", help="parameter ranges")
    ap.add_argument("--out", default="dataset.csv",
                    help="base output name; the gate is appended: dataset_inv.csv, ...")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--ngspice", default="ngspice", help="path to ngspice executable")
    ap.add_argument("--timeout", type=float, default=120, help="seconds per simulation")
    ap.add_argument("--model-file", help="model card to .include (e.g. PTM .pm file), "
                    "or 'auto' to use the .pm file next to this script")
    ap.add_argument("--model-lib", nargs=2, metavar=("LIBFILE", "CORNER"), help=".lib file and corner")
    ap.add_argument("--nmos", default=None, help="NMOS model/subckt name")
    ap.add_argument("--pmos", default=None, help="PMOS model/subckt name")
    ap.add_argument("--device-prefix", default="M", choices=["M", "X"],
                    help="M for .model devices, X for PDK subcircuits (e.g. sky130)")
    ap.add_argument("--size-scale", type=float, default=1.0,
                    help="multiply W/L by this when writing netlist (1e6 for um-based PDKs)")
    ap.add_argument("--workdir", default="sim_work", help="folder for netlists / failure logs")
    ap.add_argument("--keep-netlists", action="store_true")
    ap.add_argument("--retry-failed", action="store_true",
                    help="re-simulate samples whose status starts with 'fail' in an existing CSV")
    ap.add_argument("--dry-run", action="store_true", help="write netlists only, no simulation")
    ap.add_argument("--accuracy-check", type=int, default=0,
                    help="re-simulate N ok samples per gate with finer steps and report the differences")
    if len(sys.argv) == 1:
        # Started from an IDE "Run" button: use RUN_SETTINGS and work in the
        # script's own folder so outputs and .spiceinit land next to it.
        os.chdir(Path(__file__).resolve().parent)
        print(f"Using RUN_SETTINGS (working folder: {os.getcwd()})")
        cfg = ap.parse_args(settings_to_argv(RUN_SETTINGS))
    else:
        cfg = ap.parse_args()

    # sky130 needs ngspice's HSPICE-compatibility mode, set via .spiceinit
    if cfg.device_prefix == "X" and not Path(".spiceinit").exists():
        Path(".spiceinit").write_text(SPICEINIT_SKY130)
        print("Created .spiceinit (ngspice compatibility settings for sky130)")

    using_builtin = resolve_models(cfg)
    if using_builtin:
        print("WARNING: using built-in Level-1 TEST models. Pass --model-file/--model-lib for real data.")
    if cfg.dry_run:
        cfg.keep_netlists = True
    elif shutil.which(cfg.ngspice) is None:
        fallbacks = ["ngspice", "ngspice_con", r"C:\Spice64\bin\ngspice_con.exe"]
        found = next((x for x in fallbacks if shutil.which(x)), None)
        if found is None:
            sys.exit(f"ngspice not found ('{cfg.ngspice}'). Install ngspice and set the "
                     f'"ngspice" path in RUN_SETTINGS (or pass --ngspice).')
        print(f"ngspice not found at '{cfg.ngspice}', using '{found}' instead")
        cfg.ngspice = found

    circuits = list(CIRCUITS) if "all" in cfg.circuit else list(dict.fromkeys(cfg.circuit))
    base = Path(cfg.out)
    written = []
    for circuit in circuits:
        cfg.circuit = circuit
        out = base.with_name(f"{base.stem}_{circuit}{base.suffix or '.csv'}")
        print(f"\n=== {circuit}: {cfg.n} samples -> {out} ===")
        run_circuit(cfg, out, Path(cfg.workdir) / circuit)
        written.append(out)
        if cfg.accuracy_check > 0 and not cfg.dry_run:
            written.append(accuracy_check(cfg, out, Path(cfg.workdir) / circuit / "accuracy"))
    print("\nAll done. Files written:")
    for o in written:
        print(f"  {o}")


ACC_METRICS = ["tphl", "tplh", "t_rise_out", "t_fall_out", "energy_cycle", "p_leak"]


def accuracy_check(cfg, out: Path, workdir: Path) -> Path:
    """Re-simulate a spread of ok samples at normal and fine settings; report differences."""
    import copy
    workdir.mkdir(parents=True, exist_ok=True)
    with out.open(newline="") as f:
        ok_rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    if not ok_rows:
        print("Accuracy check skipped: no ok rows.")
        return out
    # spread the picks over the whole delay range
    ok_rows.sort(key=lambda r: float(r["tpd"]))
    k = min(cfg.accuracy_check, len(ok_rows))
    picks = [ok_rows[round(i * (len(ok_rows) - 1) / max(k - 1, 1))] for i in range(k)]
    picks = list({r["sample_id"]: r for r in picks}.values())

    fine_cfg = copy.copy(cfg)
    fine_cfg.fine = True
    (workdir / "fine").mkdir(exist_ok=True)
    print(f"Accuracy check: {len(picks)} samples, normal vs {FINE_FACTOR}x finer time steps ...")
    jobs = []
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        for r in picks:
            p = {c: float(r[c]) for c in INPUT_COLS}
            sid = int(r["sample_id"])
            jobs.append((sid, ex.submit(run_one, sid, p, cfg, workdir),
                         ex.submit(run_one, sid, p, fine_cfg, workdir / "fine")))
        results = [(sid, a.result(), b.result()) for sid, a, b in jobs]

    report = out.with_name(out.stem + "_accuracy.csv")
    diffs = {m: [] for m in ACC_METRICS}
    with report.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id"] + [f"{m}_reldiff" for m in ACC_METRICS] + ["status_normal", "status_fine"])
        for sid, a, b in results:
            line = [sid]
            for m in ACC_METRICS:
                try:
                    d = float(a[m]) / float(b[m]) - 1
                    diffs[m].append(abs(d))
                    line.append(f"{d:.3e}")
                except (ValueError, ZeroDivisionError):
                    line.append("")
            w.writerow(line + [a["status"], b["status"]])
    print(f"  {'quantity':14} {'median':>9} {'max':>9}   (|normal/fine - 1|)")
    for m in ACC_METRICS:
        v = sorted(diffs[m])
        if v:
            print(f"  {m:14} {v[len(v) // 2]:9.3%} {v[-1]:9.3%}")
    print(f"  per-sample details: {report}")
    return report


def run_circuit(cfg, out: Path, workdir: Path):
    """Simulate all samples for cfg.circuit and write them to `out`."""
    workdir.mkdir(parents=True, exist_ok=True)

    # The sample plan is saved next to the output so a resumed run uses the
    # exact same design points, even if sampling code or ranges change.
    plan = out.with_suffix(".plan.csv")
    if plan.exists() and not cfg.dry_run:
        with plan.open() as pf:
            reader = csv.DictReader(pf)
            if reader.fieldnames != INPUT_COLS:
                sys.exit(f"{plan} was made by an older version of this script (columns "
                         f"{reader.fieldnames}). Use a new output name, or delete {plan} "
                         f"and {out} to start over.")
            samples = [{k: float(v) for k, v in r.items()} for r in reader]
        if len(samples) != cfg.n:
            sys.exit(f"{plan} holds {len(samples)} samples but --n={cfg.n}. To add more data, "
                     f"run again with a new --seed and a new --out, then concatenate the CSVs.")
    else:
        samples = sample_parameters(PARAM_SPACES[cfg.space], cfg.n, cfg.seed)
        if not cfg.dry_run:
            with plan.open("w", newline="") as pf:
                w = csv.DictWriter(pf, fieldnames=INPUT_COLS)
                w.writeheader()
                w.writerows(samples)

    # resume support
    done = set()
    if out.exists() and not cfg.dry_run:
        with out.open(newline="") as f:
            reader = csv.DictReader(f)
            header, rows = reader.fieldnames, list(reader)
        keep = [r for r in rows
                if not (cfg.retry_failed and r.get("status", "").startswith("fail"))]
        if header != CSV_COLS or len(keep) != len(rows):
            # rewrite: drop rows to retry and/or upgrade an older column layout
            with out.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
                w.writeheader()
                w.writerows({c: r.get(c, "") for c in CSV_COLS} for r in keep)
        done = {int(r["sample_id"]) for r in keep}
        retry_msg = f", retrying {len(rows) - len(keep)} failed" if cfg.retry_failed else ""
        print(f"Resuming: {len(done)} samples already in {out}{retry_msg}")
    todo = [(i, p) for i, p in enumerate(samples) if i not in done]

    write_header = not out.exists() or cfg.dry_run
    f = out.open("w" if cfg.dry_run else "a", newline="")
    writer = csv.DictWriter(f, fieldnames=CSV_COLS)
    if write_header:
        writer.writeheader()

    if not todo:
        print("Nothing to do: all samples already simulated.")
        f.close()
        return

    t_start = time.time()
    n_ok = n_fail = 0
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futs = {ex.submit(run_one, i, p, cfg, workdir): i for i, p in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            writer.writerow(row)
            if row["status"].startswith("ok") or row["status"] == "dry_run":
                n_ok += 1
            else:
                n_fail += 1
            if k % 50 == 0 or k == len(todo):
                f.flush()
                el = time.time() - t_start
                eta = el / k * (len(todo) - k)
                print(f"[{k}/{len(todo)}] ok={n_ok} fail={n_fail}  "
                      f"elapsed={el:.0f}s eta={eta:.0f}s", flush=True)
    f.close()
    print(f"Done. Wrote {out}  (ok={n_ok}, fail={n_fail}). Failure logs in {workdir}/")


if __name__ == "__main__":
    main()
