# FedCareNS — Learned Reliability-Aware Fusion and Federated Aggregation

## 1. Project overview

FedCareNS is an experimental implementation for evaluating learned neural–symbolic fusion and resource-aware federated aggregation on MedMNIST datasets. The experiments are designed to **test** the proposed methods; improved performance is not guaranteed. Metrics in result files must be produced by executing the code, not manually entered.

This version does **not** reproduce the results or figures of an earlier manuscript.

## 2. Required files and folder structure

Create the following folder structure:

```text
FedCareNS/
├── fedcarens_v3.py
├── requirements.txt
├── README.md
└── data/
    ├── bloodmnist.npz
    ├── octmnist.npz
    ├── pathmnist.npz
    ├── tissuemnist.npz
    └── organamnist.npz
```

**Required datasets (five):**

| Dataset | File to place in `data/` |
|---|---|
| BloodMNIST | `bloodmnist.npz` |
| OCTMNIST | `octmnist.npz` |
| PathMNIST | `pathmnist.npz` |
| TissueMNIST | `tissuemnist.npz` |
| OrganAMNIST | `organamnist.npz` |

Get the official datasets from the [MedMNIST project](https://medmnist.com/) or its [official GitHub repository](https://github.com/MedMNIST/MedMNIST). Download the matching `.npz` files and place them in `data/`. Do not rename the array keys inside the files.

Each `.npz` file must contain these six arrays:

```text
train_images
train_labels
val_images
val_labels
test_images
test_labels
```

**Important:** The complete five-dataset experiments require all five files. A one-dataset pilot requires only that dataset's file. Keep the official train/validation/test splits unchanged.

## 3. Open the project in Terminal

Open VS Code, select **File → Open Folder**, and choose `FedCareNS`.

Open **Terminal → New Terminal**. Check that you are in the project folder:

```bash
pwd
ls
```

You should see `fedcarens.py`, `requirements.txt`, and `data/`.

If you are one directory above the project, enter it:

```bash
cd FedCareNS
```

## 4. Create the Python environment (macOS / Linux)

Run the following commands **one at a time**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To confirm the environment is active:

```bash
python --version
python -m pip --version
```

In VS Code, select **Cmd+Shift+P → Python: Select Interpreter → `.venv/bin/python`** on macOS. On Linux, use the Command Palette or the interpreter selector. If you reopen Terminal later, activate the environment again:

```bash
source .venv/bin/activate
```

### Windows (PowerShell), if needed

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks script activation, use Command Prompt with `.venv\Scripts\activate.bat` or follow your organization's execution policy; do not change system-wide security settings unnecessarily.

## 5. Verify the dataset files

macOS / Linux:

```bash
ls -lh data/*.npz
```

Check that the necessary arrays are present:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np

names = ['bloodmnist', 'octmnist', 'pathmnist', 'tissuemnist', 'organamnist']
required = {'train_images', 'train_labels', 'val_images', 'val_labels', 'test_images', 'test_labels'}
for name in names:
    path = Path('data') / f'{name}.npz'
    if not path.exists():
        print(f'MISSING: {path}')
        continue
    with np.load(path) as data:
        missing = required - set(data.files)
        if missing:
            print(f'INVALID: {path} — missing keys: {sorted(missing)}')
        else:
            print(f'OK: {path}')
PY
```

On Windows, you can run the same Python code from a `.py` file if the shell does not support the `<<'PY'` syntax.

## 6. Run experiments in order

All commands below assume that your Terminal is inside `FedCareNS` and the environment is activated. **Run one command at a time.** Use separate output folders to keep experiments from overwriting one another.

### Step A — Quick pilot: 2 rounds, BloodMNIST only

```bash
python fedcarens.py \
  --mode pilot \
  --datasets bloodmnist \
  --data-dir data \
  --out-dir pilot
```

Required dataset: **`data/bloodmnist.npz`**.

> The pilot is a software smoke test. Never present pilot metrics as manuscript results.

### Step B — Intermediate check: 5 rounds, two datasets, one seed

```bash
python fedcarens.py \
  --mode main \
  --rounds 5 \
  --datasets bloodmnist octmnist \
  --seeds 11 \
  --data-dir data \
  --out-dir check_5rounds
```

Required datasets: **`data/bloodmnist.npz`** and **`data/octmnist.npz`**.

### Step C — Main study: 20 rounds, all five datasets

```bash
python fedcarens.py \
  --mode main \
  --rounds 20 \
  --data-dir data \
  --out-dir main_20
```

Required: **all five MedMNIST files**. This uses the script's default seeds and `main` conditions.

### Step D — Full study: 30 rounds, all five datasets

```bash
python fedcarens.py \
  --mode full \
  --rounds 30 \
  --data-dir data \
  --out-dir full_30
```

Required: **all five MedMNIST files**. This runs the `full` conditions with the script's default seeds.

### Step E — Extended full study: 50 rounds, all five datasets

```bash
python fedcarens.py \
  --mode full \
  --rounds 50 \
  --data-dir data \
  --out-dir full_50
```

Required: **all five MedMNIST files**. Use this only after the shorter runs have completed successfully. This extends the experiment; it is not automatically a better or more publishable result.

## 7. Quick command summary

| Run | Mode | Rounds | Datasets | Seed setting | Output directory |
|---|---|---:|---|---|---|
| Pilot | `pilot` | 2 | BloodMNIST | Pilot configuration | `pilot/` |
| Initial check | `main` | 5 | BloodMNIST, OCTMNIST | `11` | `check_5rounds/` |
| Main | `main` | 20 | All five | Script defaults | `main_20/` |
| Full | `full` | 30 | All five | Script defaults | `full_30/` |
| Extended full | `full` | 50 | All five | Script defaults | `full_50/` |

According to the provided specification, `main` includes four experimental conditions, `full` includes ten, and the default full experiment uses five independent seeds. For exact option values, consult the argument parser in `fedcarens.py`:

```bash
python fedcarens.py --help
```

## 8. Where to find results

Each run writes results to the directory named by `--out-dir`. For example:

```text
full_30/
├── all_results.csv
├── full_summary.csv
├── paired_comparisons.csv
├── ablation_summary.csv
├── roundwise_validation.csv
├── CLAIMS_CHECK.md
└── figures/
    ├── ... .png
    └── ... .pdf
```

These are the expected outputs from the supplied implementation specification; available files may differ if execution is interrupted or a given mode skips some analyses.

| Output | What to use it for |
|---|---|
| `all_results.csv` | Per-method test results for datasets, conditions, and seeds |
| `full_summary.csv` | Mean, standard deviation, and number of runs |
| `paired_comparisons.csv` | Paired differences, confidence intervals, Wilcoxon tests |
| `ablation_summary.csv` | Component and ablation comparisons |
| `roundwise_validation.csv` | Validation metrics across communication rounds |
| `CLAIMS_CHECK.md` | Data-derived descriptive claim checks |
| `figures/` | Generated PNG and PDF figures |

Open the output folder on macOS:

```bash
open full_30
```

Open figures on macOS:

```bash
open full_30/figures
```

List generated files using Terminal:

```bash
ls -lh full_30
ls -lh full_30/figures
```

On Linux, use `ls` or your file manager. On Windows, use `explorer full_30`.

## 9. Running a smaller experiment

To select one dataset explicitly:

```bash
python fedcarens.py \
  --mode main \
  --rounds 5 \
  --datasets pathmnist \
  --seeds 11 \
  --data-dir data \
  --out-dir check_pathmnist_5rounds
```

To run a different pair of datasets, change the names after `--datasets`, for example `tissuemnist organamnist`. Make sure the corresponding `.npz` files are in `data/`.

To run multiple specified seeds (assuming the script accepts space-separated values):

```bash
python fedcarens.py \
  --mode main \
  --rounds 20 \
  --datasets bloodmnist \
  --seeds 11 22 33 44 55 \
  --data-dir data \
  --out-dir bloodmnist_20rounds_5seeds
```

## 10. Troubleshooting

**`No such file or directory: data/bloodmnist.npz`**  
Check your current folder with `pwd`. Confirm that `bloodmnist.npz` is inside `FedCareNS/data/` and that the filename matches exactly.

**`ModuleNotFoundError`**  
Activate `.venv` and reinstall dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**`fedcarens.py: error: unrecognized arguments`**  
Check `python fedcarens_v3.py --help`. The exact code version controls which command-line options exist.

**No plots or incomplete result files**  
Check whether the run finished without an error. The specified outputs are not guaranteed until the corresponding calculations complete.

**Long experiment or insufficient memory**  
Test one dataset, one seed, and five rounds first. Run only one heavy study at a time.

**Want to stop a run**  
Press **Ctrl+C** in Terminal. Restarting or reusing checkpoints depends on the particular configuration and script implementation; do not assume partially written results are complete.

## 11. Important research and reporting notes

- **Do not fabricate metrics.** Report only results produced by completed executions.
- Keep unfavorable or non-significant results alongside favorable results.
- Use paired comparisons to support any claims about performance improvement.
- Keep the official MedMNIST train, validation, and test split roles intact; never use test labels to train the models, calibration predictor, or gate.
- The learned symbolic predictor uses validation labels; it is **not** externally verified medical knowledge.
- The gate and symbolic reliability predictor use pooled validation-level features/probabilities in this version, so **do not claim fully private decentralized calibration**.
- `CorrectedErrors` and `IntroducedErrors` refer to the full method's neural backbone, not a baseline model's neural predictions.
- Treat checkpoint reuse as safe only for matching configurations.

## 12. Recommended order for a new user

1. Place `fedcarens.py` and `requirements.txt` in the project directory.
2. Download the required official MedMNIST `.npz` files into `data/`.
3. Create and activate `.venv`.
4. Install `requirements.txt`.
5. Run **Step A** (pilot) and check for errors.
6. Run **Step B** (5 rounds) and check the output files.
7. Run **Step C** (20 rounds).
8. Run **Step D** (30 rounds) for the complete study.
9. Optionally run **Step E** (50 rounds) for an extended study.
10. Review CSV results, statistical comparisons, ablation outputs, and generated figures before preparing the manuscript.

---

**Minimum requirement to begin:** `fedcarens.py`, `requirements.txt`, and `data/bloodmnist.npz`.  
**Requirement for the default five-dataset full experiment:** all five `.npz` files listed in Section 2.
## Author Credit and Support

**Project:** FedCareNS - Learned Reliability-Aware
Fusion and Federated Aggregation

**Researcher:** Dr. Debashis Das

**Affiliation:** Department of Engineering and
Computer Science, Benedict College, USA

**Contact:** debashis.das@ieee.org

For questions, technical support, research collaboration,
or assistance with implementation, please contact
Dr. Debashis Das at debashis.das@ieee.org.

If you use or extend this implementation in academic
research, please acknowledge the FedCareNS project
and its research contributors.
