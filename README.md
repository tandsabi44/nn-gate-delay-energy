# Propagation Delay and Energy Consumption Simulation of Digital Circuits Using Neural Networks

Small neural networks trained on ngspice simulations predict the propagation delay and switching energy of four
static CMOS gates (INV, NAND2, NOR2, XOR2) in the PTM 45 nm high-performance technology. The final model (an
ensemble of three 8-64-64-3 SiLU networks per gate, trained with Adam and then refined with L-BFGS) reaches
0.10 - 0.17% delay MAPE and 0.09 - 0.14% energy MAPE on an independent test set.

Author: Sabin Tandukar, Idaho State University

## What is in this repository

| Item | Contents |
|---|---|
| `gen_dataset.py` | Samples the eight inputs (Latin hypercube), simulates each sample in ngspice and writes one CSV per gate |
| `train_nn.py` | Trains the neural networks, reports test accuracy and saves the models |
| `baselines.py` | Fits the Gaussian process baseline on the same data and splits |
| `extrapolation_report.py` | Splits each extrapolation run's test predictions into inside / outside the training range and writes `extrapolation_summary.csv` (Section 4.5) |
| `paper_figures.py` | Rebuilds the paper's figures and tables, including the 95% confidence intervals, from the saved results (no training) |
| `speedup.py` | Times the trained network against SPICE (prediction-speed results, Section 4.1) |
| `requirements.txt` | Python library versions used for the paper |
| `ptm45v5_<gate>.csv` | Training + validation data (seed 0, 5,000 samples per gate) |
| `ptm45v5_test_<gate>.csv` | Test data (seed 1, 1,000 samples per gate) |
| `ptm45v5_extra_<gate>.csv` | Extra training data for the scaling study (seed 1000, 4,500 samples per gate) |
| `nn_results_*/`, `baselines_results/` | Trained models (`models/<gate>.pt`), test predictions, training logs and `run_settings.json` for every run in the paper (table below) |

`<gate>` is `inv`, `nand2`, `nor2` or `xor2`. The `*.plan.csv` files hold the sampled design points of each
dataset and the `*_accuracy.csv` files the label-accuracy check.

Because the datasets and trained models are included, you can check every result without ngspice and without
retraining: each results folder holds the test predictions and the exact settings that produced them.

| Results folder | Run in the paper |
|---|---|
| `nn_results_ladder/B_10000ep_constLR` | Final model; configuration B (Sections 4.1, 4.2) |
| `nn_results_ladder/A_3000ep_constLR` | Configuration A, 3,000 epochs (4.2) |
| `nn_results_ensemble` | Configuration C, learning-rate schedule + early stopping (4.2) |
| `nn_results_size_final/n<rows>` | Training-set size study (4.3) |
| `nn_results_bigdata/h64_8k`, `h128_4k`, `h128_8k` | Network width × training data study (4.3) |
| `nn_results_extrapolation/extrap_*` | Extrapolation tests (4.5) |
| `baselines_results` | Gaussian process baseline (4.1) |

## Quick start: recreate the paper's tables and figures

No simulation or training is needed, because all results are saved in this repository:

1. Install Python and the libraries (Setup, steps 2 - 3 below; ngspice is not needed).
2. Run `extrapolation_report.py`, then `paper_figures.py`. `paper_figures.py` writes every figure (`.pdf` and `.png`) and every table (`tables.md` and
   `table_*.csv`) to `paper_figures/`.
3. Optional: run `speedup.py` (about 1 - 2 minutes) to time the network on your computer.

To rebuild everything from scratch instead, follow "Reproducing the paper" below.

## Setup

1. Install ngspice 47. On Windows use the console version, `ngspice_con.exe`.
2. Install Python 3.14.6.
3. Install the libraries: `pip install -r requirements.txt`.
4. Download the PTM 45 nm model card (next section) and put it in the same folder as the scripts.

Keep all files in one folder. Run each script from Spyder (F5) or with `python <script>.py`. The settings are at
the top of each script.

## Getting the PTM 45 nm model card

The model card is not included in this repository; download it from the Predictive Technology Model (PTM)
project, now hosted at **https://mec.umn.edu/ptm** (formerly http://ptm.asu.edu). Use the **45 nm PTM HP model
(V2.1)** from the high-performance bulk CMOS models (PTM HP), and save it next to the scripts as `45nm_HP.pm`.

`gen_dataset.py` finds the `.pm` file in its folder by itself (`"model_file": "auto"`). If Windows saves it as
`45nm_HP.pm.txt`, that also works.

PTM asks every user to acknowledge its URL and the related publication in any work that uses the files:
W. Zhao and Y. Cao, "New generation of predictive technology model for sub-45 nm early design exploration,"
IEEE Trans. Electron Devices, vol. 53, no. 11, pp. 2816-2823, 2006.

## Reproducing the paper

### 1. Data: `gen_dataset.py`

Edit `RUN_SETTINGS` at the top of the script. First set `"ngspice"` to your ngspice path, e.g.
`r"C:\Spice64\bin\ngspice_con.exe"`, and `"workers"` to about the number of CPU cores minus one. Then run the
script once per dataset:

| Dataset | `"seed"` | `"n"` | `"out"` | Files written |
|---|---|---|---|---|
| Training + validation | `0` | `5000` | `"ptm45v5.csv"` | `ptm45v5_<gate>.csv` |
| Test | `1` | `1000` | `"ptm45v5_test.csv"` | `ptm45v5_test_<gate>.csv` |
| Extra training data | `1000` | `4500` | `"ptm45v5_extra.csv"` | `ptm45v5_extra_<gate>.csv` |

Keep `"circuit": ["inv", "nand2", "nor2", "xor2"]` and `"space": "45nm"`. Each sample takes about
1.0 - 1.5 s on one CPU core. An interrupted run can be resumed: run it again with the same settings and finished
samples are skipped.

Other things you can change:
- **Input ranges and scales** (Table 2 of the paper): `PARAM_SPACES["45nm"]`. Use a new `"out"` name after
  changing them.
- **Slew limit**: `MAX_SLEW_FRACTION_OF_PERIOD` (0.05 = input slew at most 5% of the clock period).
- **Quality filter**: `SETTLE_TOL` (0.02 = output must settle within 2% of each rail).
- **Label-accuracy check**: `"accuracy_check"` (10 = re-simulate 10 samples per gate with `FINE_FACTOR` = 4
  times smaller time steps and a 10 times tighter relative tolerance).
- **Another technology**: `"model_file"` for another model card, or `"model_lib"`, `"nmos"`, `"pmos"`,
  `"device_prefix"`, `"size_scale"` and `"space": "sky130"` for the SkyWater 130 nm PDK (see the examples in
  the script).

### 2. Neural networks: `train_nn.py`

The settings at the top of the file are those of the final model:

| Setting | Final model | What it controls |
|---|---|---|
| `HIDDEN` | `[64, 64]` | Hidden layer sizes |
| `ACTIVATION` | `"silu"` | Activation of the hidden layers |
| `LEARNING_RATE` | `1e-3` | Adam learning rate |
| `BATCH_SIZE` | `128` | Mini-batch size |
| `MAX_EPOCHS` | `10000` | Adam epochs |
| `PATIENCE` | `None` | Early stopping (None = off) |
| `USE_LR_SCHEDULER` | `False` | Learning-rate schedule (halve the rate after `LR_PATIENCE` epochs without improvement) |
| `SEEDS` | `[0, 1, 2]` | One network per seed |
| `ENSEMBLE` | `True` | Report the average of all seeds (False = the seed with the best validation loss) |
| `LBFGS_ITERS` | `2000` | L-BFGS iterations after Adam (0 = off) |
| `SPLIT_SEED` | `42` | Fixed training/validation split |
| `EDGE_START_TARGET` | `False` | Leave off (an alternative delay target not used in the paper) |
| `EXTRA_TRAIN_FILE` | `None` | Extra training rows |
| `EXTRAP` | `None` | Input range held out from training |
| `TRAIN_SIZES` | `None` | Training-set size study |
| `EXPERIMENTS` | see below | Several runs in one go |

Results go to `OUT_DIR`. Give every run its own folder so earlier results are not overwritten.

**Important:** the file as supplied runs the three extrapolation tests (`EXPERIMENTS` holds them and
`OUT_DIR` is `nn_results_extrapolation`). For any other run, set `EXPERIMENTS = None` (or replace its entries)
and change `OUT_DIR`.

To get each experiment, start from the final settings and change only what is listed:

| Experiment (paper section) | Change |
|---|---|
| Final model / configuration B (4.1, 4.2) | `EXPERIMENTS = None` |
| Configuration A, 3,000 epochs (4.2) | `MAX_EPOCHS = 3000` |
| Configuration C, schedule + early stopping (4.2) | `USE_LR_SCHEDULER = True` and `PATIENCE` set; the exact values are in `nn_results_ensemble/run_settings.json` |
| Single network (4.1) | no retraining needed: `test_results.csv` gives each seed's mean and std (`NN_MAPE_%_seed_mean`, `NN_MAPE_%_seed_std`), and `variants.csv` the best single seed |
| Training-set size (4.3) | `TRAIN_SIZES = [...]`, e.g. `[250, 500, 1000, 2000, "all"]` (the sizes used are the folder names in `nn_results_size_final`) |
| Wider network (4.3) | `HIDDEN = [128, 128]` |
| Twice the data (4.3) | `EXTRA_TRAIN_FILE = "ptm45v5_extra_{gate}.csv"` |
| Network width × data, all at once (4.3) | `EXPERIMENTS = {"h64_8k": {"EXTRA_TRAIN_FILE": "ptm45v5_extra_{gate}.csv"}, "h128_4k": {"HIDDEN": [128, 128]}, "h128_8k": {"HIDDEN": [128, 128], "EXTRA_TRAIN_FILE": "ptm45v5_extra_{gate}.csv"}}` |
| Extrapolation (4.5) | the `EXPERIMENTS` entries supplied: `EXTRAP = ("vdd", "<=", 0.70)`, `("temp", ">=", 92.0)` or `("cload", ">=", 20e-15)`; then run `extrapolation_report.py` (step 4) |

`EXPERIMENTS` and `TRAIN_SIZES` cannot be used together. Validation and test sets are the same in every run, so
results are directly comparable. Each run writes `test_results.csv`, `variants.csv` (best seed or ensemble, each
with and without L-BFGS), `training_log.csv`, `run_settings.json`, the models and the test predictions,
including the seed spread used as the error flag (`*_seed_spread_%` columns).

The last section of the script loads a saved model and predicts one NAND2 design point, as an example of using
the network in place of SPICE.

### 3. Gaussian process baseline: `baselines.py`

Uses the data loading, split and scaling of `train_nn.py` (sections 0 - 3 only), so keep both files in the same
folder and leave `EXTRA_TRAIN_FILE` and `EXTRAP` at `None` in `train_nn.py`. It fits one Gaussian process per
output with a constant × Matérn 5/2 kernel (one length scale per input) plus white noise. The kernel is fitted on
`GP_HYPER_ROWS` = 1,500 random training rows (seed `GP_SEED` = 0) to limit cost, then conditioned on all training
rows. `NN_RUN` names the final network's folder for the comparison. It takes about 30 minutes for all four gates
and writes to `baselines_results/`.

### 4. Extrapolation report: `extrapolation_report.py`

Reads every run in `nn_results_extrapolation/` whose `run_settings.json` has `EXTRAP` set, and splits its test
predictions into points inside the training range and points in the held-out range. For delay and energy it
reports MAPE, 95th-percentile and maximum error inside and outside, the ratio outside / inside, the outside MAPE
by distance from the threshold, and how many outside points the seed-spread flag catches (threshold = 95th
percentile of the inside spread, so 5% of inside points are flagged). It writes
`nn_results_extrapolation/extrapolation_summary.csv` and one plot per run, and needs no PyTorch. Run it after
the extrapolation training runs and before `paper_figures.py`.

### 5. Tables and figures: `paper_figures.py`

Reads the results folders listed in `PATHS` at the top of the script and writes everything to `paper_figures/`.
A figure or table whose results folder is missing is skipped with a message. Its file names follow the order in
which the analysis was done, not the paper's numbering:

| Paper | Output of `paper_figures.py` |
|---|---|
| Fig. 1 (pipeline) | `fig1_pipeline` |
| Fig. 2 (gate schematics) | not generated; drawn by hand |
| Fig. 3 (predicted vs. SPICE) | `fig2_parity` |
| Fig. 4 (comparison with the Gaussian process) | `fig8_baseline_comparison` |
| Fig. 5 (training curves) | not generated by this script; the loss curves of every network are saved in `nn_results_ladder/B_10000ep_constLR/histories/<gate>_seed<n>.csv` (columns `train`, `val`, `lr`) |
| Fig. 6 (training-set size) | `fig4_training_size` |
| Fig. 7 (network size × data) | `fig5_scaling_2x2` |
| Fig. 8 (ensemble spread as error flag) | `fig6_uncertainty_flag` |
| Fig. 9 (extrapolation) | `fig7_extrapolation` |
| Fig. 10 (error vs. delay/slew) | `fig3_error_vs_delay_slew` |
| Tables 3 - 8 and all 95% intervals | `tables.md` (also as `table_*.csv`); its table numbers also differ from the paper's |

The extrapolation figure and table read `nn_results_extrapolation/extrapolation_summary.csv`, made by
`extrapolation_report.py` (step 4).

### 6. Prediction speed: `speedup.py`

Loads the final model, times predictions one at a time and in batches of 10,000 (on 1 thread and on all
threads), and writes `speedup_results.csv`. The SPICE time per simulation is not re-measured: it is set in
`SPICE_S_PER_SIM` from the generation log of the 4,500-sample extra dataset (elapsed time / 4,500 samples ×
4 workers). Replace these values with your own if you regenerate the data.

## Hardware and software used

- Windows PC, CPU only (no GPU), 8 CPU threads; Spyder as the development environment.
- ngspice 47 (`ngspice_con.exe`), run with 4 parallel workers.
- Python 3.14.6 with the library versions in `requirements.txt`.
- Approximate run times on this machine: about 1.0 - 1.5 s per SPICE simulation per core; about 30 minutes for
  the Gaussian process baseline (all four gates); 1 - 2 minutes for `speedup.py`.

## What cannot be reproduced exactly, and the closest alternative

- **Timings** (SPICE time per simulation, prediction speed, speed-up factors) depend on the computer. Running
  `speedup.py` gives the same comparison on your machine; the speed-up factors should be similar in size, not
  identical.
- **Network weights** are reproduced exactly only with the same software versions on a similar machine
  (training is deterministic there). With other versions or hardware, the small differences in floating-point
  arithmetic give slightly different networks; accuracy should agree to within the 95% intervals reported in the
  paper. The saved models and predictions in this repository are the ones used in the paper.
- **The PTM model card** is not redistributed here and must be downloaded (see above). The saved datasets let
  every training and evaluation step run without it.
- **SPICE results** depend on the ngspice version and solver settings. With ngspice 47 and the settings in
  `gen_dataset.py`, regenerating the inverter dataset reproduced the saved values exactly.

## Notes

- Training is deterministic on a fixed machine and software version. Rerunning a configuration reproduces every
  per-seed result exactly.
- AI use: Claude (Anthropic) assisted with writing and debugging code, analyzing results, suggesting
  simulations, and drafting the paper and presentation. All outputs were checked by the author.
