"""Unified, reproducible Base-vs-RL evaluation on 1,000 molecules.

Uses fast batched nucleus (top-p) sampling under identical hyperparameters for
both saved_model/lstm_generator.keras (Base) and saved_model/lstm_finetuned_rl.keras (RL).

Metrics computed honestly on canonicalized RDKit molecules:
  - Validity % (valid / total)
  - Uniqueness % (unique canonical valid / valid)
  - Novelty % of valid (canonical valid not in train_smiles / valid)
  - Novelty % of total (canonical valid not in train_smiles / total)
  - Internal Diversity (mean pairwise 1 - Tanimoto, Morgan r=2, 1024 bits)
  - Mean QED (valid only) + std + median (plus QED w/ invalid=0 for transparency)
  - Mean Molecular Weight (Da)
  - Fragment hit rates: 'CN', 'C(=O)O', 'CC' (both SMILES substring and RDKit SMARTS)

Saves:
  run_results/base_generated_1000.smi
  run_results/rl_generated_1000.smi
  run_results/comparison_metrics.json
  run_results/base_vs_rl_comparison.png
  run_results/base_generated_molecules.png
  run_results/rl_generated_molecules.png
"""

import argparse
import json
import os
import pickle
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Draw, QED, rdMolDescriptors
from rdkit.DataStructs import BulkTanimotoSimilarity

RDLogger.DisableLog("rdApp.*")

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "processed_data", "CCAB.pkl")
OUT_DIR = os.path.join(ROOT, "run_results")
MODELS = {
    "base": os.path.join(ROOT, "saved_model", "lstm_generator.keras"),
    "rl": os.path.join(ROOT, "saved_model", "lstm_finetuned_rl.keras"),
}

SMARTS_QUERIES = {
    "CN_bond": Chem.MolFromSmarts("[#6]-[#7]"),
    "carboxyl": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
    "ester_or_acid": Chem.MolFromSmarts("[CX3](=O)[OX2]"),
    "aromatic_ring": Chem.MolFromSmarts("a1aaaaa1"),
}


def detok(ids, i2c, pad_id=0, unk_id=1):
    chars = []
    for tok in ids:
        t = int(tok)
        if t == pad_id:
            break
        if t == unk_id:
            continue
        chars.append(i2c.get(t, ""))
    return "".join(chars)


def generate_batched(
    model,
    c2i,
    i2c,
    max_len,
    n_samples=1000,
    batch_size=250,
    start_token="C",
    temperature=1.0,
    top_p=0.9,
    seed=42,
):
    rng = np.random.default_rng(seed)
    pad_id = c2i.get("<PAD>", 0)
    unk_id = c2i.get("<UNK>", 1)
    start_id = c2i.get(start_token, 1)
    seq_len = max_len - 1

    all_smiles = []
    remaining = n_samples
    while remaining > 0:
        bs = min(batch_size, remaining)
        tokens = np.full((bs, seq_len), pad_id, dtype=np.int32)
        tokens[:, 0] = start_id
        out_tokens = np.full((bs, max_len), pad_id, dtype=np.int32)
        out_tokens[:, 0] = start_id
        active = np.ones(bs, dtype=bool)

        for step in range(seq_len):
            if not active.any():
                break
            probs = model(tokens, training=False).numpy()[:, step, :]
            # Temperature scaling
            logits = np.log(np.clip(probs, 1e-9, 1.0)) / max(temperature, 1e-3)
            logits -= np.max(logits, axis=-1, keepdims=True)
            scaled = np.exp(logits)
            scaled /= np.sum(scaled, axis=-1, keepdims=True)

            nxt = np.full(bs, pad_id, dtype=np.int32)
            for i in np.where(active)[0]:
                p = scaled[i]
                order = np.argsort(p)[::-1]
                cum = np.cumsum(p[order])
                cut = int(np.searchsorted(cum, top_p)) + 1
                sel = order[:cut]
                sp = p[sel]
                sp = sp / sp.sum()
                nxt[i] = int(rng.choice(sel, p=sp))

            out_tokens[:, step + 1] = nxt
            if step + 1 < seq_len:
                tokens[:, step + 1] = nxt
            active &= nxt != pad_id

        for row in out_tokens:
            all_smiles.append(detok(row, i2c, pad_id=pad_id, unk_id=unk_id))
        remaining -= bs

    return all_smiles


def compute_metrics(smiles_list, train_canon_set):
    valid_raw, valid_canon, mols, qeds, qeds_all, mws = [], [], [], [], [], []
    novel_valid = 0
    sub_cn = sub_coo = sub_cc = 0
    smarts_counts = {k: 0 for k in SMARTS_QUERIES}

    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            qeds_all.append(0.0)
            continue
        canon = Chem.MolToSmiles(m, canonical=True)
        valid_raw.append(s)
        valid_canon.append(canon)
        mols.append(m)
        try:
            q = float(QED.qed(m))
        except Exception:
            q = 0.0
        qeds.append(q)
        qeds_all.append(q)
        mws.append(float(Descriptors.MolWt(m)))
        if canon not in train_canon_set:
            novel_valid += 1
        if "CN" in s:
            sub_cn += 1
        if "C(=O)O" in s:
            sub_coo += 1
        if "CC" in s:
            sub_cc += 1
        for k, pat in SMARTS_QUERIES.items():
            if pat is not None and m.HasSubstructMatch(pat):
                smarts_counts[k] += 1

    # Fast exact pairwise internal diversity via BulkTanimotoSimilarity
    div = 0.0
    if len(mols) > 1:
        fps = [rdMolDescriptors.GetMorganFingerprintAsBitVect(m, 2, nBits=1024) for m in mols]
        dist_sum = 0.0
        pair_count = 0
        for i in range(len(fps) - 1):
            sims = BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
            dist_sum += len(sims) - sum(sims)
            pair_count += len(sims)
        div = dist_sum / pair_count if pair_count else 0.0

    n = len(smiles_list)
    nv = len(valid_canon)
    uniq_canon = len(set(valid_canon))
    return {
        "total": n,
        "valid": nv,
        "validity_pct": round(100.0 * nv / n, 2) if n else 0.0,
        "unique_valid": uniq_canon,
        "uniqueness_pct": round(100.0 * uniq_canon / nv, 2) if nv else 0.0,
        "novel_valid": novel_valid,
        "novelty_of_valid_pct": round(100.0 * novel_valid / nv, 2) if nv else 0.0,
        "novelty_of_total_pct": round(100.0 * novel_valid / n, 2) if n else 0.0,
        "diversity": round(float(div), 4),
        "avg_qed_valid": round(float(np.mean(qeds)), 4) if qeds else 0.0,
        "std_qed_valid": round(float(np.std(qeds)), 4) if qeds else 0.0,
        "median_qed_valid": round(float(np.median(qeds)), 4) if qeds else 0.0,
        "avg_qed_invalid_as_zero": round(float(np.mean(qeds_all)), 4) if qeds_all else 0.0,
        "mean_mw": round(float(np.mean(mws)), 2) if mws else 0.0,
        "mean_char_len": round(float(np.mean([len(s) for s in smiles_list])), 2) if n else 0.0,
        "frag_substr_CN_pct": round(100.0 * sub_cn / nv, 2) if nv else 0.0,
        "frag_substr_C(=O)O_pct": round(100.0 * sub_coo / nv, 2) if nv else 0.0,
        "frag_substr_CC_pct": round(100.0 * sub_cc / nv, 2) if nv else 0.0,
        "smarts_pct": {
            k: round(100.0 * v / nv, 2) if nv else 0.0 for k, v in smarts_counts.items()
        },
    }, valid_canon, mols, qeds


def save_outputs(tag, smiles_list, valid_canon, mols, metrics):
    smi_path = os.path.join(OUT_DIR, f"{tag}_generated_{metrics['total']}.smi")
    with open(smi_path, "w", encoding="utf-8") as f:
        for s in smiles_list:
            ok = "valid" if Chem.MolFromSmiles(s) is not None else "invalid"
            f.write(f"{s}\t{ok}\n")
    print(f"  Saved SMILES -> {smi_path}")

    # Grid of first 25 unique valid molecules
    seen = set()
    uniq_mols = []
    uniq_legends = []
    for s, m in zip(valid_canon, mols):
        if s in seen:
            continue
        seen.add(s)
        uniq_mols.append(m)
        uniq_legends.append(f"QED {QED.qed(m):.2f}")
        if len(uniq_mols) == 25:
            break
    if uniq_mols:
        img = Draw.MolsToGridImage(
            uniq_mols, molsPerRow=5, subImgSize=(240, 240), legends=uniq_legends
        )
        img_path = os.path.join(OUT_DIR, f"{tag}_generated_molecules.png")
        img.save(img_path)
        print(f"  Saved grid   -> {img_path}")


def plot_comparison(results, save_path):
    if "base" not in results or "rl" not in results:
        return
    base = results["base"]
    rl = results["rl"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    pct_keys = [
        ("validity_pct", "Validity"),
        ("uniqueness_pct", "Uniqueness\n(of valid)"),
        ("novelty_of_valid_pct", "Novelty\n(of valid)"),
        ("frag_substr_CN_pct", "'CN' Hit\n(of valid)"),
    ]
    x = np.arange(len(pct_keys))
    w = 0.36
    b_vals = [base[k] for k, _ in pct_keys]
    r_vals = [rl[k] for k, _ in pct_keys]
    bars1 = ax1.bar(x - w / 2, b_vals, w, label="Base LSTM", color="#64748b")
    bars2 = ax1.bar(x + w / 2, r_vals, w, label="RL Fine-Tuned", color="#0ea5e9")
    for bars in (bars1, bars2):
        for rect in bars:
            h = rect.get_height()
            ax1.annotate(f"{h:.1f}%", (rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in pct_keys])
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title(f"Percentage Metrics (n={base['total']})")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", ncol=2, frameon=True)

    sc_keys = [
        ("avg_qed_valid", "Mean QED\n(valid only)"),
        ("median_qed_valid", "Median QED\n(valid only)"),
        ("diversity", "Internal\nDiversity"),
    ]
    x2 = np.arange(len(sc_keys))
    b2 = [base[k] for k, _ in sc_keys]
    r2 = [rl[k] for k, _ in sc_keys]
    bars3 = ax2.bar(x2 - w / 2, b2, w, label="Base LSTM", color="#64748b")
    bars4 = ax2.bar(x2 + w / 2, r2, w, label="RL Fine-Tuned", color="#0ea5e9")
    for bars in (bars3, bars4):
        for rect in bars:
            h = rect.get_height()
            ax2.annotate(f"{h:.3f}", (rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in sc_keys])
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Score (0–1)")
    ax2.set_title(f"Property & Diversity Scores (n={base['total']})")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", ncol=2, frameon=True)

    plt.suptitle("Base LSTM vs. Fixed REINFORCE RL Fine-Tuned Model", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved comparison plot -> {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["base", "rl"], choices=["base", "rl"])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=250)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--start", type=str, default="C")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(DATA_PATH, "rb") as f:
        data = pickle.load(f)
    c2i = data["char_to_idx"]
    i2c = data["idx_to_char"]
    max_len = data["max_smiles_length"]
    train_canon_set = set(data.get("train_smiles", data.get("smiles", [])))
    print(f"Reference train set size: {len(train_canon_set):,} unique canonical SMILES")

    results = {}
    for tag in args.models:
        mp = MODELS[tag]
        print(f"\n=== Evaluating '{tag}' ({mp}) | n={args.n}, T={args.temperature}, top_p={args.top_p}, seed={args.seed} ===")
        model = tf.keras.models.load_model(mp)
        t0 = time.time()
        smis = generate_batched(
            model,
            c2i,
            i2c,
            max_len,
            n_samples=args.n,
            batch_size=args.batch_size,
            start_token=args.start,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        )
        gen_s = time.time() - t0
        metrics, valid_canon, mols, _ = compute_metrics(smis, train_canon_set)
        metrics["generation_seconds"] = round(gen_s, 2)
        metrics["temperature"] = args.temperature
        metrics["top_p"] = args.top_p
        metrics["start_token"] = args.start
        metrics["seed"] = args.seed
        results[tag] = metrics

        print(f"  Generated {args.n} molecules in {gen_s:.1f}s")
        for k in (
            "valid", "validity_pct", "uniqueness_pct",
            "novelty_of_valid_pct", "novelty_of_total_pct",
            "diversity", "avg_qed_valid", "std_qed_valid",
            "median_qed_valid", "avg_qed_invalid_as_zero",
            "mean_mw", "frag_substr_CN_pct", "frag_substr_C(=O)O_pct",
            "frag_substr_CC_pct", "smarts_pct",
        ):
            print(f"  {k}: {metrics[k]}")
        save_outputs(tag, smis, valid_canon, mols, metrics)

    # Compute dataset baseline QED/MW for context
    sample_train = list(train_canon_set)[:1000]
    t_qeds = [QED.qed(Chem.MolFromSmiles(s)) for s in sample_train if Chem.MolFromSmiles(s)]
    t_mws = [Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in sample_train if Chem.MolFromSmiles(s)]
    out_payload = {
        "eval_config": {
            "n_samples": args.n,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "start_token": args.start,
            "seed": args.seed,
            "reference_train_size": len(train_canon_set),
        },
        "train_reference_sample_1000": {
            "mean_qed": round(float(np.mean(t_qeds)), 4),
            "median_qed": round(float(np.median(t_qeds)), 4),
            "mean_mw": round(float(np.mean(t_mws)), 2),
        },
        "models": results,
    }
    json_path = os.path.join(OUT_DIR, "comparison_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved metrics JSON -> {json_path}")

    if "base" in results and "rl" in results:
        plot_comparison(results, os.path.join(OUT_DIR, "base_vs_rl_comparison.png"))


if __name__ == "__main__":
    main()
