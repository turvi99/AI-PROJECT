"""Stage 1: Train base 2-layer LSTM SMILES language model on processed_data/CCAB.pkl.

Architecture (matches Documentation.pdf & codes/train_model.py):
  Embedding(vocab_size, 128) -> LSTM(256, return_sequences=True)
  -> LSTM(256, return_sequences=True) -> Dense(vocab_size, activation='softmax')

Logs both:
  - overall next-token accuracy (including <PAD> tokens, for legacy comparison)
  - masked next-token accuracy & loss (excluding <PAD> tokens — the honest metric)

Saves:
  saved_model/lstm_generator.keras
  run_results/base_train_metrics.json
  run_results/training_curves.png
"""

import json
import os
import pickle
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Embedding, Input, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "processed_data", "CCAB.pkl")
MODEL_DIR = os.path.join(ROOT, "saved_model")
OUT_DIR = os.path.join(ROOT, "run_results")
MODEL_PATH = os.path.join(MODEL_DIR, "lstm_generator.keras")
METRICS_PATH = os.path.join(OUT_DIR, "base_train_metrics.json")
PLOT_PATH = os.path.join(OUT_DIR, "training_curves.png")

SEED = 42
EPOCHS = int(os.environ.get("TRAIN_EPOCHS", "6"))
BATCH_SIZE = int(os.environ.get("TRAIN_BATCH", "256"))
LEARNING_RATE = float(os.environ.get("TRAIN_LR", "2e-3"))


def set_seeds(seed: int):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def compute_masked_metrics(model, X, Y, pad_id=0, batch_size=512):
    """Evaluate both overall (incl. padding) and non-padding accuracy/loss."""
    total_tokens = 0
    total_correct = 0
    nonpad_tokens = 0
    nonpad_correct = 0
    nonpad_loss_sum = 0.0
    total_loss_sum = 0.0

    for start in range(0, len(X), batch_size):
        xb = X[start : start + batch_size]
        yb = Y[start : start + batch_size]
        probs = model(xb, training=False).numpy()
        preds = np.argmax(probs, axis=-1)

        # Clip probs for numerical stability
        p_true = np.take_along_axis(
            np.clip(probs, 1e-9, 1.0), yb[..., None], axis=-1
        )[..., 0]
        ce = -np.log(p_true)

        mask = yb != pad_id
        total_tokens += yb.size
        total_correct += int(np.sum(preds == yb))
        total_loss_sum += float(np.sum(ce))

        nonpad_tokens += int(np.sum(mask))
        nonpad_correct += int(np.sum((preds == yb) & mask))
        nonpad_loss_sum += float(np.sum(ce[mask]))

    pad_fraction = (total_tokens - nonpad_tokens) / total_tokens if total_tokens else 0.0
    return {
        "total_tokens": int(total_tokens),
        "pad_tokens": int(total_tokens - nonpad_tokens),
        "nonpad_tokens": int(nonpad_tokens),
        "pad_fraction": round(pad_fraction, 4),
        "overall_loss_incl_pad": round(total_loss_sum / total_tokens, 5),
        "overall_accuracy_incl_pad": round(total_correct / total_tokens, 5),
        "nonpad_loss": round(nonpad_loss_sum / nonpad_tokens, 5),
        "nonpad_accuracy": round(nonpad_correct / nonpad_tokens, 5),
    }


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seeds(SEED)

    for g in tf.config.experimental.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass

    print(f"Loading {DATA_PATH} ...")
    with open(DATA_PATH, "rb") as f:
        data = pickle.load(f)

    tok = data["tokenized_smiles"]
    c2i = data["char_to_idx"]
    max_len = data["max_smiles_length"]
    vocab = len(c2i)
    pad_id = c2i.get("<PAD>", 0)
    unk_id = c2i.get("<UNK>", 1)

    seq_ids = pad_sequences(
        [[c2i.get(t, unk_id) for t in s] for s in tok],
        maxlen=max_len,
        padding="post",
        value=pad_id,
    ).astype(np.int32)

    X_all = seq_ids[:, :-1]
    Y_all = seq_ids[:, 1:]

    if "train_indices" in data and "test_indices" in data:
        tr_idx = np.array(data["train_indices"], dtype=np.int32)
        te_idx = np.array(data["test_indices"], dtype=np.int32)
    else:
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(X_all))
        split = int(0.7 * len(X_all))
        tr_idx, te_idx = perm[:split], perm[split:]

    Xtr, Ytr = X_all[tr_idx], Y_all[tr_idx]
    Xte, Yte = X_all[te_idx], Y_all[te_idx]
    print(f"  Samples: {len(tok):,} | Vocab: {vocab} | MaxLen: {max_len}")
    print(f"  Train: {Xtr.shape} | Test: {Xte.shape} | Epochs: {EPOCHS} | Batch: {BATCH_SIZE}")

    model = Sequential(
        [
            Input(shape=(max_len - 1,)),
            Embedding(input_dim=vocab, output_dim=128),
            LSTM(256, return_sequences=True),
            LSTM(256, return_sequences=True),
            Dense(vocab, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    t0 = time.time()

    class EpochLogger(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.ep_t0 = time.time()
            print(f"[Epoch {epoch + 1}/{EPOCHS}] started ...", flush=True)

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            dt = time.time() - self.ep_t0
            print(
                f"[Epoch {epoch + 1}/{EPOCHS}] {dt:.1f}s | "
                f"loss={logs.get('loss', 0):.4f} acc={logs.get('accuracy', 0):.4f} | "
                f"val_loss={logs.get('val_loss', 0):.4f} val_acc={logs.get('val_accuracy', 0):.4f}",
                flush=True,
            )

    callbacks = [
        EpochLogger(),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=0
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=1, min_lr=1e-4, verbose=1
        ),
    ]

    history = model.fit(
        Xtr,
        Ytr,
        validation_data=(Xte, Yte),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=0,
    )
    elapsed = time.time() - t0
    print(f"\nTraining completed in {elapsed:.1f}s")

    print("Computing honest masked (non-padding) metrics on held-out test set ...")
    test_metrics = compute_masked_metrics(model, Xte, Yte, pad_id=pad_id)
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")

    model.save(MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")

    # Plot training curves
    ep_range = range(1, len(history.history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(ep_range, history.history["loss"], marker="o", label="Train Loss")
    ax1.plot(ep_range, history.history["val_loss"], marker="s", label="Val Loss")
    ax1.set_title("Cross-Entropy Loss (incl. padding)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(ep_range, history.history["accuracy"], marker="o", label="Train Acc (incl. PAD)")
    ax2.plot(ep_range, history.history["val_accuracy"], marker="s", label="Val Acc (incl. PAD)")
    ax2.axhline(
        test_metrics["nonpad_accuracy"],
        color="green",
        linestyle="--",
        label=f"Final Test Non-PAD Acc ({test_metrics['nonpad_accuracy']*100:.1f}%)",
    )
    ax2.set_title("Next-Token Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()
    print(f"Saved plot -> {PLOT_PATH}")

    payload = {
        "architecture": f"Embedding({vocab}, 128) -> LSTM(256) -> LSTM(256) -> Dense({vocab}, softmax)",
        "param_count": int(model.count_params()),
        "vocab_size": int(vocab),
        "max_smiles_length": int(max_len),
        "train_samples": int(len(Xtr)),
        "test_samples": int(len(Xte)),
        "epochs_configured": EPOCHS,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "training_seconds": round(elapsed, 2),
        "history": {k: [round(float(x), 5) for x in v] for k, v in history.history.items()},
        "test_metrics": test_metrics,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
