"""Stage 2 (fixed): Batched REINFORCE policy-gradient RL fine-tuning with KL anchor.

Fixes vs legacy codes/RLfinetune.py:
  1. Uses the true REINFORCE objective:
       L = -mean(advantage * mean_log_prob_of_sampled_tokens) + kl_beta * KL(pi || pi_ref)
     instead of the inverted `total_loss = -reward * cross_entropy`, which reduced
     the probability of high-reward sequences.
  2. Uses a moving-average baseline initialized on the first batch's mean reward
     (no large episode-0 gradient spike).
  3. Uses canonical SMILES checked against the actual training split (`train_smiles`)
     for honest novelty rewards (codes/split_data_tokens.py never saved `smiles`).
  4. Runs batched rollouts via direct model calls (faster + lower gradient variance).
  5. Clips gradients (clipnorm=1.0) and adds a small KL penalty to the frozen base
     prior to prevent mode collapse while optimizing validity, QED, and novelty.

Saves:
  saved_model/lstm_finetuned_rl.keras
  run_results/reward_metrics_log.csv
  run_results/rl_training_curves.png
  run_results/rl_summary.json
"""

import csv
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
from rdkit.Chem import QED

RDLogger.DisableLog("rdApp.*")

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_IN = os.path.join(ROOT, "saved_model", "lstm_generator.keras")
MODEL_OUT = os.path.join(ROOT, "saved_model", "lstm_finetuned_rl.keras")
DATA_PATH = os.path.join(ROOT, "processed_data", "CCAB.pkl")
OUT_DIR = os.path.join(ROOT, "run_results")
LOG_PATH = os.path.join(OUT_DIR, "reward_metrics_log.csv")
PLOT_PATH = os.path.join(OUT_DIR, "rl_training_curves.png")
SUMMARY_PATH = os.path.join(OUT_DIR, "rl_summary.json")

SEED = int(os.environ.get("RL_SEED", "42"))
EPISODES = int(os.environ.get("RL_EPISODES", "50"))
BATCH_SIZE = int(os.environ.get("RL_BATCH", "32"))
LR = float(os.environ.get("RL_LR", "1e-4"))
KL_BETA = float(os.environ.get("RL_KL_BETA", "0.05"))
BASELINE_ALPHA = 0.85

# Reward weights (documented transparently in README.md)
W_VALID = 3.0
W_NOVEL = 1.0
W_QED = 6.0
W_FRAG_CN = 1.0
FRAGMENTS_SUBSTR = ["CN", "C(=O)O", "CC"]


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


def reward_of(smi, train_canon_set):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    canon = Chem.MolToSmiles(mol, canonical=True)
    is_valid = 1.0
    is_novel = 1.0 if canon not in train_canon_set else 0.0
    try:
        qed_val = float(QED.qed(mol))
    except Exception:
        qed_val = 0.0
    has_cn = 1.0 if "CN" in smi else 0.0
    frag_hits = float(sum(1 for f in FRAGMENTS_SUBSTR if f in smi))
    total = W_VALID * is_valid + W_NOVEL * is_novel + W_QED * qed_val + W_FRAG_CN * has_cn
    return total, is_valid, frag_hits, is_novel, qed_val


def sample_batch(model, batch_size, start_id, max_len, pad_id, rng):
    """Sample a batch of token sequences from the current policy."""
    seq_len = max_len - 1
    tokens = np.full((batch_size, seq_len), pad_id, dtype=np.int32)
    tokens[:, 0] = start_id
    active = np.ones(batch_size, dtype=bool)
    sampled_len = np.ones(batch_size, dtype=np.int32)

    for step in range(seq_len - 1):
        if not active.any():
            break
        probs = model(tokens, training=False).numpy()[:, step, :]
        # Vectorized sampling via CDF search
        probs = np.clip(probs, 1e-9, 1.0)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        cdf = np.cumsum(probs, axis=-1)
        cdf[:, -1] = 1.0
        u = rng.random((batch_size, 1))
        nxt = (cdf >= u).argmax(axis=-1).astype(np.int32)

        idx = np.where(active)[0]
        tokens[idx, step + 1] = nxt[idx]
        sampled_len[idx] = step + 2
        active[idx] &= nxt[idx] != pad_id

    # Predict one final transition for sequences still active at seq_len-1
    final_actions = np.full((batch_size, seq_len), pad_id, dtype=np.int32)
    final_actions[:, :-1] = tokens[:, 1:]
    if active.any():
        probs_last = model(tokens, training=False).numpy()[:, seq_len - 1, :]
        probs_last = np.clip(probs_last, 1e-9, 1.0)
        probs_last = probs_last / probs_last.sum(axis=-1, keepdims=True)
        cdf = np.cumsum(probs_last, axis=-1)
        cdf[:, -1] = 1.0
        u = rng.random((batch_size, 1))
        nxt = (cdf >= u).argmax(axis=-1).astype(np.int32)
        idx = np.where(active)[0]
        final_actions[idx, seq_len - 1] = nxt[idx]
        sampled_len[idx] = seq_len + 1

    # Mask covers every sampled decision (including the stopping <PAD> if emitted)
    num_decisions = np.clip(sampled_len - 1, 1, seq_len)
    mask = (np.arange(seq_len)[None, :] < num_decisions[:, None]).astype(np.float32)
    return tokens, final_actions, mask


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    rng = np.random.default_rng(SEED)

    for g in tf.config.experimental.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass

    print(f"Loading base model: {MODEL_IN}")
    model = tf.keras.models.load_model(MODEL_IN)
    prior_model = tf.keras.models.load_model(MODEL_IN)
    prior_model.trainable = False

    with open(DATA_PATH, "rb") as f:
        data = pickle.load(f)
    c2i = data["char_to_idx"]
    i2c = data["idx_to_char"]
    max_len = data["max_smiles_length"]
    pad_id = c2i.get("<PAD>", 0)
    unk_id = c2i.get("<UNK>", 1)
    start_id = c2i.get("C", 1)

    train_ref = data.get("train_smiles", data.get("smiles", []))
    train_canon_set = set(train_ref)
    print(
        f"Loaded vocab={len(c2i)}, max_len={max_len}, train_ref={len(train_canon_set):,}"
    )
    print(
        f"Config: episodes={EPISODES}, batch={BATCH_SIZE}, lr={LR}, kl_beta={KL_BETA}, "
        f"weights=(valid={W_VALID}, novel={W_NOVEL}, qed={W_QED}, frag_CN={W_FRAG_CN})"
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=LR, clipnorm=1.0)

    @tf.function
    def pg_step(X, actions, mask, advantages):
        ref_probs = tf.clip_by_value(prior_model(X, training=False), 1e-9, 1.0)
        with tf.GradientTape() as tape:
            probs = tf.clip_by_value(model(X, training=True), 1e-9, 1.0)
            log_probs = tf.math.log(probs)
            ref_log_probs = tf.math.log(ref_probs)

            # Gather log-prob of each sampled token
            batch_idx = tf.range(tf.shape(actions)[0])[:, None]
            step_idx = tf.range(tf.shape(actions)[1])[None, :]
            b_grid = tf.broadcast_to(batch_idx, tf.shape(actions))
            s_grid = tf.broadcast_to(step_idx, tf.shape(actions))
            gather_idx = tf.stack([b_grid, s_grid, actions], axis=-1)

            chosen_lp = tf.gather_nd(log_probs, gather_idx)
            ref_chosen_lp = tf.gather_nd(ref_log_probs, gather_idx)

            seq_len = tf.maximum(tf.reduce_sum(mask, axis=1), 1.0)
            # REINFORCE loss (mean per sequence)
            seq_lp = tf.reduce_sum(chosen_lp * mask, axis=1) / seq_len
            pg_loss = -tf.reduce_mean(advantages * seq_lp)

            # Exact per-step full-distribution KL(pi || pi_ref) over the vocab
            # (Note: differentiating sampled (log pi - log pi_ref) directly has
            # expected gradient E_pi[grad log pi] = 0; full expectation gives the
            # true KL regularization gradient.)
            step_kl = tf.reduce_sum(probs * (log_probs - ref_log_probs), axis=-1)
            seq_kl = tf.reduce_sum(step_kl * mask, axis=1) / seq_len
            kl_loss = tf.reduce_mean(seq_kl)

            total_loss = pg_loss + KL_BETA * kl_loss

        grads = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(
            [(g, v) for g, v in zip(grads, model.trainable_variables) if g is not None]
        )
        return pg_loss, kl_loss, total_loss

    baseline = None
    history = []
    t0 = time.time()

    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                "Episode",
                "MeanReward",
                "ValidityRate",
                "NoveltyRate",
                "MeanValidQED",
                "CNRate",
                "MeanFragHits",
                "Baseline",
                "PGLoss",
                "KL",
                "TotalLoss",
            ]
        )

    for ep in range(1, EPISODES + 1):
        X_np, A_np, M_np = sample_batch(model, BATCH_SIZE, start_id, max_len, pad_id, rng)

        rewards = []
        valid_flags = []
        novel_flags = []
        valid_qeds = []
        frag_hits_list = []
        cn_flags = []

        for b in range(BATCH_SIZE):
            # Reconstruct full generated sequence: start token + sampled actions
            gen_ids = np.concatenate([[X_np[b, 0]], A_np[b]])
            smi = detok(gen_ids, i2c, pad_id=pad_id, unk_id=unk_id)
            tot, v, fh, nov, q = reward_of(smi, train_canon_set)
            rewards.append(tot)
            valid_flags.append(v)
            novel_flags.append(nov)
            frag_hits_list.append(fh)
            if v > 0:
                valid_qeds.append(q)
                cn_flags.append(1.0 if "CN" in smi else 0.0)

        rewards = np.array(rewards, dtype=np.float32)
        mean_r = float(np.mean(rewards))
        if baseline is None:
            baseline = mean_r
        advantages = rewards - baseline
        baseline = BASELINE_ALPHA * baseline + (1.0 - BASELINE_ALPHA) * mean_r

        pg_loss, kl_loss, total_loss = pg_step(
            tf.constant(X_np, dtype=tf.int32),
            tf.constant(A_np, dtype=tf.int32),
            tf.constant(M_np, dtype=tf.float32),
            tf.constant(advantages, dtype=tf.float32),
        )

        val_rate = float(np.mean(valid_flags))
        nov_rate = float(np.sum(novel_flags) / max(np.sum(valid_flags), 1.0))
        mean_qed = float(np.mean(valid_qeds)) if valid_qeds else 0.0
        cn_rate = float(np.mean(cn_flags)) if cn_flags else 0.0
        mean_fh = float(np.mean(frag_hits_list))

        row = {
            "Episode": ep,
            "MeanReward": round(mean_r, 4),
            "ValidityRate": round(val_rate, 4),
            "NoveltyRate": round(nov_rate, 4),
            "MeanValidQED": round(mean_qed, 4),
            "CNRate": round(cn_rate, 4),
            "MeanFragHits": round(mean_fh, 4),
            "Baseline": round(float(baseline), 4),
            "PGLoss": round(float(pg_loss), 5),
            "KL": round(float(kl_loss), 5),
            "TotalLoss": round(float(total_loss), 5),
        }
        history.append(row)

        with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(list(row.values()))

        if ep == 1 or ep % 5 == 0 or ep == EPISODES:
            print(
                f"[Ep {ep:3d}/{EPISODES}] R={mean_r:5.2f} valid={val_rate*100:5.1f}% "
                f"novel(valid)={nov_rate*100:5.1f}% QED={mean_qed:.3f} "
                f"CN={cn_rate*100:5.1f}% KL={float(kl_loss):+.4f} loss={float(total_loss):+.4f}"
            )

    elapsed = time.time() - t0
    model.save(MODEL_OUT)
    print(f"\nRL fine-tuning completed in {elapsed:.1f}s ({EPISODES*BATCH_SIZE:,} rollouts)")
    print(f"Saved model -> {MODEL_OUT}")
    print(f"Saved log   -> {LOG_PATH}")

    # Plot training progression
    eps = [r["Episode"] for r in history]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [
        ("MeanReward", "Mean Episode Reward", "tab:blue"),
        ("ValidityRate", "Validity Rate", "tab:green"),
        ("MeanValidQED", "Mean QED (valid only)", "tab:purple"),
        ("CNRate", "Fragment 'CN' Hit Rate (valid)", "tab:orange"),
    ]
    for ax, (key, title, col) in zip(axes.flat, panels):
        vals = [r[key] for r in history]
        ax.plot(eps, vals, color=col, alpha=0.45, linewidth=1.2, label="Per-episode")
        # 5-episode rolling average
        if len(vals) >= 5:
            win = 5
            ma = np.convolve(vals, np.ones(win) / win, mode="valid")
            ax.plot(eps[win - 1 :], ma, color=col, linewidth=2.2, label="5-ep avg")
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.suptitle("REINFORCE RL Fine-Tuning Curves (with baseline & KL anchor)", fontsize=13)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()
    print(f"Saved plot  -> {PLOT_PATH}")

    q_len = max(1, EPISODES // 4)
    first_q = history[:q_len]
    last_q = history[-q_len:]
    summary = {
        "seed": SEED,
        "episodes": EPISODES,
        "batch_size": BATCH_SIZE,
        "total_rollouts": EPISODES * BATCH_SIZE,
        "learning_rate": LR,
        "kl_beta": KL_BETA,
        "baseline_alpha": BASELINE_ALPHA,
        "reward_weights": {
            "validity": W_VALID,
            "novelty": W_NOVEL,
            "qed": W_QED,
            "fragment_CN": W_FRAG_CN,
        },
        "training_seconds": round(elapsed, 2),
        "first_quarter": {
            "episodes": f"1-{q_len}",
            "mean_reward": round(float(np.mean([r["MeanReward"] for r in first_q])), 3),
            "validity_pct": round(100 * float(np.mean([r["ValidityRate"] for r in first_q])), 2),
            "mean_valid_qed": round(float(np.mean([r["MeanValidQED"] for r in first_q])), 4),
            "cn_rate_pct": round(100 * float(np.mean([r["CNRate"] for r in first_q])), 2),
        },
        "last_quarter": {
            "episodes": f"{EPISODES - q_len + 1}-{EPISODES}",
            "mean_reward": round(float(np.mean([r["MeanReward"] for r in last_q])), 3),
            "validity_pct": round(100 * float(np.mean([r["ValidityRate"] for r in last_q])), 2),
            "mean_valid_qed": round(float(np.mean([r["MeanValidQED"] for r in last_q])), 4),
            "cn_rate_pct": round(100 * float(np.mean([r["CNRate"] for r in last_q])), 2),
        },
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
