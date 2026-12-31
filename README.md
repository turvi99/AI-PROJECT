# De Novo Chemical Molecule Generation with LSTM & Reinforcement Learning (MORLD)

A reproducible two-stage deep learning pipeline for *de novo* small-molecule generation as SMILES strings:

1. **Stage 1 — Base Generator (`run_train.py`):** A 2-layer LSTM trained for next-token prediction on canonicalized ZINC SMILES.
2. **Stage 2 — RL Fine-Tuning (`run_rl.py`):** Batched **REINFORCE** policy-gradient fine-tuning with an exponential moving-average baseline, gradient clipping, and a KL penalty to the frozen base model to optimize chemical validity, novelty, QED (drug-likeness), and fragment presence (`CN`).
3. **Stage 3 — Reproducible Evaluation (`evaluate_models.py`):** Identical 1,000-molecule batched nucleus (`top_p=0.9`, `temperature=1.0`, `seed=42`) comparison of Base LSTM vs. RL Fine-Tuned LSTM, with canonical RDKit validation, training-set novelty checking, internal Morgan/Tanimoto diversity, QED, and molecular weight.
4. **Interactive Web Dashboard (`app.py`):** Flask UI for streaming live molecule generation and inspecting 2D depictions, QED, validity, and novelty.

> **Important Note on Integrity & Reproducibility:** Every number in this README is directly computed from the scripts and artifacts saved in `run_results/`. Earlier versions of this repository contained inflated/unverified metrics and three serious bugs (detailed in [Audit of Original Repository vs. Fixed Pipeline](#audit-of-original-repository-vs-fixed-pipeline) below). Those bugs have been fixed and the entire pipeline has been re-run end-to-end.

---

## Verified Benchmark Results (Fixed Pipeline, Re-Run End-to-End)

### Dataset (`processed_data/CCAB.smi` → `processed_data/CCAB.pkl`)

Built reproducibly by `prepare_data.py` from the ZINC subset `processed_data/CCAB.smi`:

| Property | Value |
|---|---|
| Raw SMILES lines in `CCAB.smi` | 68,802 |
| Invalid SMILES removed | 0 |
| Duplicate canonical SMILES removed | 14 |
| Unique canonical SMILES | **68,788** |
| Tokenization | Lossless SMILES regex, **0 round-trip mismatches** |
| Vocabulary size | **56 tokens** (54 real tokens + `<PAD>`, `<UNK>`) |
| Token length (min / mean / max) | 14 / 32.47 / 48 |
| Train / test split (`seed=42`, 70/30) | **48,151 train / 20,637 test** (0 overlap) |

*(The full 242-file `dataset/` raw ZINC dump — 10,880,504 SMILES, ~629 MB — is excluded from git via `.gitignore`; download from https://zinc.docking.org/ if scaling beyond `CCAB.smi`.)*

### Stage 1: Base LSTM Training (`run_train.py`)

- **Architecture:** `Embedding(56, 128) → LSTM(256, return_sequences=True) → LSTM(256, return_sequences=True) → Dense(56, softmax)` (**941,112 trainable parameters**)
- **Training:** 6 epochs, batch size 256, Adam (`lr=2e-3`), `seed=42`, CPU training time **975.9s**
- **Held-out test set evaluation** (20,637 molecules, 969,939 next-token positions, **33.02% padding**):
  - Overall next-token accuracy (incl. `<PAD>`): **83.81%** (loss `0.4600`)
  - **Non-padding next-token accuracy (masked):** **75.96%** (loss `0.6822`)

![Base LSTM Training Curves](run_results/training_curves.png)

### Stage 2: Fixed REINFORCE RL Fine-Tuning (`run_rl.py`)

- **Objective:** Batched policy-gradient REINFORCE with exponential moving-average baseline (`alpha=0.85`), gradient clipping (`clipnorm=1.0`), and KL penalty coefficient `beta=0.05` relative to the frozen base LSTM.
  - *Implementation note:* In the exact run that produced the saved metrics below, the KL term logged was the unbiased sampled-token estimate `E[log pi - log pi_ref]`, whose direct gradient has zero expectation (`E[grad log pi] = 0`). `run_rl.py` has since been updated to use the exact full-distribution KL `sum_a pi(a|s) * (log pi(a|s) - log pi_ref(a|s))` for future runs.
- **Reward function:** `R = 3.0 * valid + 1.0 * novel + 6.0 * QED + 1.0 * contains("CN")` (0 if invalid; novelty checked on canonical SMILES against all **48,151** training molecules).
- **Schedule:** 40 episodes × 32 rollouts = **1,280 rollouts**, Adam (`lr=1.5e-4`), `seed=42`, CPU runtime **789.9s**.

| Training Window | Mean Reward | Validity (%) | Mean Valid QED | `'CN'` Hit Rate (valid) |
|---|---:|---:|---:|---:|
| Episodes 1–10 | 6.383 | 70.31% | 0.7431 | 63.04% |
| Episodes 31–40 | **8.215** (+1.832) | **90.00%** (+19.69 pp) | **0.7581** (+0.0150) | 58.41% (−4.63 pp) |

![RL Training Curves](run_results/rl_training_curves.png)

### Stage 3: Base LSTM vs. RL Fine-Tuned LSTM (`n=1,000` each)

Generated with identical sampling settings: **`top_p=0.9`, `temperature=1.0`, `start='C'`, `seed=42`**. Source: `run_results/comparison_metrics.json`.

| Metric | Base LSTM (`n=1,000`) | RL Fine-Tuned LSTM (`n=1,000`) | Change |
|---|---:|---:|---:|
| Valid molecules | 801 / 1,000 | **971 / 1,000** | **+170** |
| **Validity (%)** | 80.10% | **97.10%** | **+17.00 pp** |
| **Uniqueness (% of valid)** | **100.00%** (801 / 801) | 95.57% (928 / 971) | −4.43 pp |
| **Novelty (% of valid, vs. 48,151 train)** | 98.13% (786 / 801) | **99.49%** (966 / 971) | **+1.36 pp** |
| **Novelty (% of total)** | 78.60% (786 / 1,000) | **96.60%** (966 / 1,000) | **+18.00 pp** |
| **Mean QED (valid only)** | 0.7523 ± 0.0985 | **0.7672 ± 0.0896** | **+0.0149** |
| **Median QED (valid only)** | 0.7704 | **0.7849** | **+0.0145** |
| Mean QED (invalid counted as 0) | 0.6026 | **0.7450** | +0.1424 |
| **Internal Diversity (Morgan r=2, 1024b)** | **0.8452** | 0.7750 | −0.0702 |
| Mean Molecular Weight (Da) | 280.61 | 245.00 | −35.61 |
| Aromatic ring SMARTS (`a1aaaaa1`) | 53.18% | **83.93%** | +30.75 pp |
| `'CN'` substring hit rate (valid) | 71.29% | 67.56% | −3.73 pp |
| `C-N` bond SMARTS (`[#6]-[#7]`) | 99.38% | 99.18% | −0.20 pp |

For reference, a 1,000-molecule sample from the training split has mean QED **0.7775**, median QED **0.8007**, and mean MW **277.98 Da**.

**Takeaway:** RL fine-tuning substantially improved chemical validity (**80.1% → 97.1%**), overall novel yield (**78.6% → 96.6%**), and valid-molecule QED (**0.752 → 0.767**), while trading a modest drop in uniqueness (**100.0% → 95.6%**) and internal Tanimoto diversity (**0.845 → 0.775**) — the expected exploitation-vs-diversity tradeoff of policy-gradient optimization.

![Base vs RL Comparison](run_results/base_vs_rl_comparison.png)

#### Sample Generated Molecules (RL Fine-Tuned Model)

![Generated Molecules Grid](run_results/rl_generated_molecules.png)

---

## Audit of Original Repository vs. Fixed Pipeline

Before re-running, all original claims, scripts, and archived outputs were cross-checked directly against the code and data:

| Item | Original Repo / Docs | Audit Finding | Status After Fix |
|---|---|---|---|
| Architecture | 2-layer LSTM, 256 units | Confirmed: `Embedding(128) → LSTM(256) → LSTM(256) → Dense(softmax)` | Kept & verified (941,112 params) |
| Legacy accuracy | "94% next-token accuracy" | Archived `results/LSTM_Results/classification_report.txt` had **35.67M / 49.29M (72.4%) padding** tokens; true non-padding accuracy was **~79.3%** | Re-run reports **both** overall (83.81%) and masked non-padding (75.96%) |
| Legacy `processed_data/CCAB.pkl` | Used by `run_train.py` & `app.py` | **Corrupted:** dropped all 18 structural/aromatic tokens (`(`, `)`, `=`, `#`, digits, `c`, `n`, `o`, `s`, etc.), leaving only 38 tokens and 1 empty entry | Rebuilt cleanly with `prepare_data.py` (56 tokens, 0 round-trip mismatches) |
| Legacy `codes/RLfinetune.py` | "RL improved molecules" | **Inverted REINFORCE sign bug:** `total_loss = -reward * cross_entropy` penalized high-reward sequences. Original `results/RL_Training/reward_metrics_log.csv` dropped from reward **15.17 (88% valid)** in Ep 1–25 to **13.34 (80% valid)** in Ep 76–100 | Sign bug fixed in `codes/RLfinetune.py`; proper batched REINFORCE with baseline + KL anchor implemented in `run_rl.py` |
| Legacy novelty | "100% novel" (`comparision.py`) | Hard-coded `100` in `comparision.py`; `codes/split_data_tokens.py` never saved the `"smiles"` key, so the reference set was empty | Canonical novelty now computed against the 48,151 actual training SMILES |
| Legacy README table | 97% validity (1,000 mol), 0.62 QED | Original scripts defaulted to `n=100` (`results/RL_Results/generated_smiles_CN.smi` had 94/100 valid, 94/94 unique, 0.6542 mean QED on valid, 0.6150 with invalid=0) | Replaced with reproducible `n=1,000` Base-vs-RL evaluation |
| Legacy `codes/*.py` paths | Hardcoded `/home/satya/Desktop/...` | Legacy research scripts kept for reference under `codes/` | Maintained pipeline uses portable relative paths at repo root |

---

## Repository Structure

```text
.
├── prepare_data.py          # Rebuilds lossless, leak-free processed_data/CCAB.pkl
├── run_train.py             # Stage 1: Base 2-layer LSTM training + masked test metrics
├── run_rl.py                # Stage 2: Fixed batched REINFORCE RL fine-tuning + KL anchor
├── evaluate_models.py       # Stage 3: Unified 1,000-mol Base-vs-RL benchmark & plots
├── run_test_base.py         # Wrapper: evaluate_models.py --models base
├── run_test.py              # Wrapper: evaluate_models.py --models rl
├── app.py                   # Flask interactive dashboard (http://localhost:5000)
├── templates/index.html     # Dashboard frontend
├── processed_data/
│   ├── CCAB.smi             # Source ZINC subset (68,802 SMILES)
│   └── CCAB.pkl             # Clean tokenized dataset + 70/30 split
├── saved_model/
│   ├── lstm_generator.keras      # Trained base LSTM
│   └── lstm_finetuned_rl.keras   # RL fine-tuned LSTM
├── run_results/             # Verified outputs from the fixed pipeline
│   ├── dataset_summary.json
│   ├── base_train_metrics.json
│   ├── rl_summary.json
│   ├── reward_metrics_log.csv
│   ├── comparison_metrics.json
│   ├── base_generated_1000.smi
│   ├── rl_generated_1000.smi
│   ├── training_curves.png
│   ├── rl_training_curves.png
│   ├── base_vs_rl_comparison.png
│   ├── base_generated_molecules.png
│   └── rl_generated_molecules.png
├── codes/                   # Original research scripts & notebook (legacy paths)
├── results/                 # Archived outputs from the original run (for audit)
└── Documentation.pdf        # Original project documentation
```

---

## Quick Start

### 1. Install Dependencies

Tested with **Python 3.12**, **TensorFlow 2.19.0**, and **RDKit 2024.9.6**:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install tensorflow==2.19.0 rdkit==2024.9.6 numpy pandas matplotlib scikit-learn seaborn tqdm flask
```

*(Note: `matplotlib-venn` is only referenced by the legacy `codes/testRLLSTM.py` script and is not required for the maintained pipeline.)*

### 2. Run the Full Reproducible Pipeline

```bash
# Rebuild clean tokenized dataset + 70/30 split
python prepare_data.py

# Stage 1: Train base 2-layer LSTM (default: 6 epochs, batch 256, lr 2e-3)
python run_train.py

# Stage 2: Fine-tune with fixed batched REINFORCE (default: 40 episodes x 32 rollouts)
python run_rl.py

# Stage 3: Evaluate Base vs. RL on 1,000 molecules each (identical seed & sampling)
python evaluate_models.py --models base rl --n 1000 --temperature 1.0 --top_p 0.9 --seed 42
```

### 3. Launch the Interactive Dashboard

```bash
python app.py
# Open http://localhost:5000
```

---

## Limitations & Future Work

- **Dataset scale:** The runnable benchmark trains on the 68,788-molecule `CCAB.smi` ZINC subset rather than all 10.88M SMILES in `dataset/` (1M+ training requires a GPU).
- **Property optimization scope:** Rewards currently target validity, exact-match novelty, QED, and the substring `"CN"`. Richer multi-objective rewards (SA score, Lipinski/CNS MPO, docking score, or Tanimoto-penalized diversity filters) and SMARTS-based fragment rewards would better align generated molecules with medicinal chemistry goals.
- **Diversity preservation:** Adding a diversity buffer / replay penalty (e.g., Memory-Assisted RL) or increasing the KL coefficient can reduce the 4.4 pp uniqueness drop observed during RL fine-tuning.
- **Baseline comparison:** Benchmarking against published architectures (e.g., GRU/Transformer/SELFIES generators) on the exact same split would strengthen external comparisons.

---

## References

- Olivecrona, M., Blaschke, T., Engkvist, O., & Chen, H. (2017). Molecular de-novo design through deep reinforcement learning. *Journal of Cheminformatics*, 9, 48.
- Blaschke, T., et al. (2020). Memory-assisted reinforcement learning for diverse molecular de novo design. *Journal of Cheminformatics*, 12, 68.
- ZINC Database: https://zinc.docking.org/
- RDKit Cheminformatics Toolkit: https://www.rdkit.org/

---

## Attribution & License

- **Upstream Repository:** This project builds on and audits the public MORLD codebase from [seriouslegend2/Denovo-Chemical-Molecule-Generation-with-LSTM-RL](https://github.com/seriouslegend2/Denovo-Chemical-Molecule-Generation-with-LSTM-RL). Original documentation (`Documentation.pdf`) credits **Edara Sri Sai Kaushal, Perisetty Satya Amrutha Raja, Are Ram Gopal Reddy, and Nilesh Ganja** (Indian Institute of Information Technology, Sri City).
- **Retained from upstream:** `Documentation.pdf`, `LICENSE`, `results/` (archived legacy outputs kept for audit), `codes/` (legacy research scripts, with the sign bug fixed in `codes/RLfinetune.py`), `processed_data/CCAB.smi`, `templates/index.html`, `comparision.py`, `plot.py`, `start.sh`, and `requirements.txt`.
- **Added / modified in this repository:**
  - `prepare_data.py` — lossless 56-token SMILES regex, canonicalization, deduplication, and leak-free 70/30 split (`processed_data/CCAB.pkl`).
  - `run_train.py` — updated training pipeline with epoch checkpointing and masked non-padding test accuracy/loss reporting.
  - `run_rl.py` — batched REINFORCE policy-gradient fine-tuning with moving-average baseline, gradient clipping, canonical training-set novelty check, and exact full-distribution KL update (added after the saved run, as noted above).
  - `evaluate_models.py`, `run_test.py`, `run_test_base.py` — unified, seeded `n=1,000` Base-vs-RL evaluation with BulkTanimoto diversity, SMARTS checks, and comparison plots.
  - `app.py` — canonical novelty check against `train_smiles` and faster direct model inference.
  - Re-trained `saved_model/lstm_generator.keras` & `saved_model/lstm_finetuned_rl.keras`, generated `run_results/`, updated `.gitignore`, and rewrote `README.md` with verified metrics and audit findings.
- **License:** Distributed under the original **Mozilla Public License 2.0 (MPL-2.0)** — see [LICENSE](LICENSE). All copyright and license notices from the upstream project are preserved.
