# FedCareNS v3 — Learned reliability-aware fusion and federated aggregation

This is a revised research implementation intended to **test**, not guarantee, performance improvements. It does **not** reproduce the previous manuscript or figure results. All held-out test metrics come from execution, never hardcoded. You need your existing MedMNIST `.npz` data files.

## 1. Folder layout

```
FedCareNS_v3/
  fedcarens_v3.py
  requirements.txt
  data/
    pathmnist.npz
    octmnist.npz
    tissuemnist.npz
    bloodmnist.npz
    organamnist.npz
```

Expected arrays: `train_images`, `train_labels`, `val_images`, `val_labels`, `test_images`, `test_labels`. Uses official dataset splits, partitioned into five simulated clients with the *same class-based proportions* across train, validation and test; does not exchange raw data to the federated server. Gate training is a simulation of calibration, not a claim that raw data were pooled at the server.

## 2. Create environment (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

VS Code: `Cmd+Shift+P` > `Python: Select Interpreter` > `.venv/bin/python`.

## 3. Fast smoke test

```bash
python fedcarens_v3.py --mode pilot --datasets bloodmnist --data-dir data --out-dir pilot_v3
```

Pilot uses two rounds and tiny samples; **do not report pilot metrics as paper results**.

## 4. Intermediate check: 5 communication rounds

```bash
python fedcarens_v3.py --mode main --rounds 5 --datasets bloodmnist octmnist --seeds 11 --data-dir data --out-dir check_v3_5rounds
```

## 5. Proper 20-round and 30-round studies

```bash
python fedcarens_v3.py --mode main --rounds 20 --data-dir data --out-dir main_v3_20
python fedcarens_v3.py --mode full --rounds 30 --data-dir data --out-dir full_v3_30
```

`--mode main` uses four conditions; `--mode full` uses ten. Default is five datasets and five independent seeds. Computational work is substantial: nine neural training configurations per condition, across clients. Use independent output folders for different configurations. Checkpoint reuse is supported for matching configurations.

## 6. Method changes

1. **Sample-specific symbolic reliability:** pooled logistic correctness predictor trained on **only `val_agg`**, using symbolic confidence, entropy, margin, image quality, client fraction and scarcity. All targets are observed validation labels; it is not clinician-authored knowledge.
2. **Neural temperature calibration:** temperature chosen by NLL on `val_agg` independently for each trained global neural model.
3. **Neural reliability:** smoothed client-level validation accuracy on `val_agg`.
4. **Learned reliability gate:** small 2-layer MLP trained on `val_fuse` with a disjoint early-stopping holdout; combines neural confidence, symbolic confidence, entropy, margins, learned symbolic reliability, client neural reliability, *measured* image quality, scarcity and disagreement. The gate does not use the experimental corruption parameter as a predictor. It minimizes validation cross-entropy; no test labels are used.
5. **Reliability-weighted local symbolic teaching:** KL divergence from each client decision-tree symbolic distribution is weighted by its estimated correctness probability; an ordinary unweighted teacher is also trained as a control.
6. **Resource-aware aggregation:** data availability, local neural validation accuracy, validation symbolic reliability, and measured image quality. A validation-only aggregation baseline isolates weighting effects.

**Privacy caveat:** the gate and symbolic reliability predictor are currently fitted on *pooled validation-level probabilities/features* as a centralized simulation. That means it is NOT a fully privacy-preserving decentralized calibration protocol. To claim a fully privacy-preserving deployment, implement locally fitted gates plus federated parameter aggregation or secure aggregation, and evaluate leakage. Do not claim all client data stay private throughout the gate-training stage.

## 7. Comparisons and ablation outputs

Baselines: FedProx-NS, FedAdam-NS, FedVSA-NS (study-specific value-sensitive implementation), tuned fixed fusion, entropy fusion, validation-only aggregation. Controls: neural only, symbolic only, fixed-NS, adaptive-fusion-only, resource-aggregation-only, KD-only, and all pairwise combinations. The `No-Reliability-KD` condition trains an unweighted teacher with the same proposed gate and resource-weighted aggregation.

Results:

- `all_results.csv`: test performance for all methods, conditions, seeds
- `full_summary.csv`: mean, SD, count
- `paired_comparisons.csv`: paired differences + confidence intervals and Wilcoxon tests
- `ablation_summary.csv`: component comparisons
- `roundwise_validation.csv`: validation metrics per round
- `CLAIMS_CHECK.md`: data-derived descriptive checks
- `figures/`: 300 DPI PNG and vector PDF, 17–20 pt font, top legend, independent figures and 4-panel compositions

**Reporting:** Retain unfavorable results. Do not claim superiority unless the paired test comparisons support it. Knowledge consistency is only agreement with a learned tree, not external clinical correctness. `CorrectedErrors` and `IntroducedErrors` refer to the full-method neural backbone, not the baseline model's neural prediction.

