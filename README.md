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

## Setup

1. Install ngspice 47. On Windows use the console version, `ngspice_con.exe`.
2. Install Python 3.14.6, then the libraries: `pip install -r requirements.txt`.
3. Download the PTM 45 nm model card (next section) and put it in the same folder as the scripts.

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
| Extrapolation (4.5) | the `EXPERIMENTS` entries supplied: `EXTRAP = ("vdd", "<=", 0.70)`, `("temp", ">=", 92.0)` or `("cload", ">=", 20e-15)` |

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

## Notes

- Training is deterministic on a fixed machine and software version. Rerunning a configuration reproduces every
  per-seed result exactly.
- AI use: Claude (Anthropic) assisted with writing and debugging code, analyzing results, suggesting
  simulations, and drafting the paper and presentation. All outputs were checked by the author.
