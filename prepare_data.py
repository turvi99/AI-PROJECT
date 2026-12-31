"""Rebuild processed_data/CCAB.pkl cleanly from processed_data/CCAB.smi.

Why this exists:
The originally shipped processed_data/CCAB.pkl was corrupted — it dropped all 18
structural/aromatic tokens ('#', '(', ')', '-', '/', '1'-'7', '=', '\\', 'c',
'n', 'o', 's'), leaving only 38 tokens and turning real molecules into flat
linear heteroatom chains (and leaving 1 molecule completely empty).

This script:
1. Reads processed_data/CCAB.smi (ZINC subset, 68,802 SMILES).
2. Validates and canonicalizes every SMILES with RDKit.
3. Deduplicates canonical SMILES so there is no train -> test leakage.
4. Tokenizes with a lossless SMILES regex and asserts exact round-trip fidelity.
5. Creates a reproducible shuffled 70/30 train/test split (seed=42).
6. Saves tokenized_smiles, char_to_idx, idx_to_char, max_smiles_length,
   smiles, train_smiles, test_smiles, train_indices, test_indices to
   processed_data/CCAB.pkl (preserving full compatibility with app.py).
"""

import json
import os
import pickle
import re
import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = os.path.dirname(os.path.abspath(__file__))
IN_SMI = os.path.join(ROOT, "processed_data", "CCAB.smi")
OUT_PKL = os.path.join(ROOT, "processed_data", "CCAB.pkl")
OUT_META = os.path.join(ROOT, "run_results", "dataset_summary.json")

# Lossless SMILES regex covering bracket atoms, two-letter elements, %nn rings,
# organic/aromatic atoms, stereochemistry, bonds, branches, and ring digits.
PATTERN = r"(\[[^\]]+\]|Br|Cl|Si|Se|%\d{2}|[BCNOPSFIbcnosp]|@{1,2}|#|=|\\|\/|\+|-|\(|\)|\d|\.)"
TOKEN_RE = re.compile(PATTERN)

SPLIT_SEED = 42
TRAIN_FRACTION = 0.70


def tokenize(smiles: str):
    tokens = TOKEN_RE.findall(smiles)
    reconstructed = "".join(tokens)
    if reconstructed != smiles:
        raise ValueError(f"Lossy tokenization for {smiles!r} -> {reconstructed!r}")
    return tokens


def main():
    os.makedirs(os.path.dirname(OUT_META), exist_ok=True)
    print(f"Reading {IN_SMI} ...")

    raw_count = 0
    invalid_count = 0
    dup_count = 0
    seen = set()
    canonical_smiles = []

    with open(IN_SMI, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            if line_idx == 0 and s.lower() == "smiles":
                continue
            s = s.split()[0]
            raw_count += 1
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                invalid_count += 1
                continue
            canon = Chem.MolToSmiles(mol, canonical=True)
            if canon in seen:
                dup_count += 1
                continue
            seen.add(canon)
            canonical_smiles.append(canon)

    tokenized_smiles = [tokenize(s) for s in canonical_smiles]
    lengths = [len(t) for t in tokenized_smiles]
    unique_tokens = sorted(set(tok for seq in tokenized_smiles for tok in seq))

    # Reserve 0 for <PAD> (also serves as end-of-sequence stop token) and 1 for <UNK>
    char_to_idx = {"<PAD>": 0, "<UNK>": 1}
    for i, tok in enumerate(unique_tokens, start=2):
        char_to_idx[tok] = i
    idx_to_char = {i: tok for tok, i in char_to_idx.items()}
    max_len = max(lengths)

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(canonical_smiles))
    split_idx = int(TRAIN_FRACTION * len(canonical_smiles))
    train_indices = sorted(int(i) for i in perm[:split_idx])
    test_indices = sorted(int(i) for i in perm[split_idx:])

    train_smiles = [canonical_smiles[i] for i in train_indices]
    test_smiles = [canonical_smiles[i] for i in test_indices]

    # Verify zero overlap
    assert len(set(train_smiles) & set(test_smiles)) == 0

    payload = {
        "tokenized_smiles": tokenized_smiles,
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
        "max_smiles_length": max_len,
        "smiles": canonical_smiles,
        "train_smiles": train_smiles,
        "test_smiles": test_smiles,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "split_seed": SPLIT_SEED,
        "train_fraction": TRAIN_FRACTION,
        "regex_pattern": PATTERN,
    }

    with open(OUT_PKL, "wb") as f:
        pickle.dump(payload, f)

    summary = {
        "source_file": "processed_data/CCAB.smi",
        "raw_lines": raw_count,
        "invalid_removed": invalid_count,
        "duplicates_removed": dup_count,
        "unique_canonical_smiles": len(canonical_smiles),
        "vocab_size": len(char_to_idx),
        "real_tokens": len(unique_tokens),
        "min_token_length": int(min(lengths)),
        "mean_token_length": round(float(np.mean(lengths)), 2),
        "max_token_length": int(max_len),
        "round_trip_mismatches": 0,
        "split_seed": SPLIT_SEED,
        "train_fraction": TRAIN_FRACTION,
        "train_size": len(train_smiles),
        "test_size": len(test_smiles),
        "train_test_overlap": 0,
    }
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Dataset rebuilt successfully:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"Saved -> {OUT_PKL}")
    print(f"Saved -> {OUT_META}")


if __name__ == "__main__":
    main()
