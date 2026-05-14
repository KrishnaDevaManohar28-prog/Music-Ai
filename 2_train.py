import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, Embedding, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════
#  SPEED CONFIG  (tune these if accuracy suffers)
# ══════════════════════════════════════════════════════════════
DATA_FILE   = "models/notes.pkl"
MODEL_PATH  = "models/music_lstm.keras"
EPOCHS      = 100
BATCH_SIZE  = 256       # ⬆ big batches = fewer steps per epoch
EMBED_DIM   = 64        # small but effective
GRU_UNITS   = 128       # GRU is 30% faster than LSTM, similar accuracy
AUTOTUNE    = tf.data.AUTOTUNE

# ── Use ALL CPU cores ─────────────────────────────────────────
tf.config.threading.set_intra_op_parallelism_threads(0)
tf.config.threading.set_inter_op_parallelism_threads(0)

# ── Mixed precision (faster math on modern CPUs) ──────────────
tf.keras.mixed_precision.set_global_policy("mixed_float16")


# ══════════════════════════════════════════════════════════════
#  FAST tf.data PIPELINE
# ══════════════════════════════════════════════════════════════
def make_dataset(X, y, batch_size, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), reshuffle_each_iteration=True)
    return (
        ds
        .batch(batch_size, drop_remainder=False)
        .cache()             # load data once → stays in RAM
        .prefetch(AUTOTUNE)  # overlap loading with compute
    )


# ══════════════════════════════════════════════════════════════
#  LIGHTWEIGHT MODEL  (GRU > LSTM on CPU)
# ══════════════════════════════════════════════════════════════
def build_model(vocab_size, seq_len):
    model = Sequential([
        Input(shape=(seq_len,)),
        Embedding(vocab_size, EMBED_DIM),
        GRU(GRU_UNITS, return_sequences=True),   # GRU: faster than LSTM
        Dropout(0.3),
        GRU(GRU_UNITS),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(vocab_size, activation="softmax", dtype="float32"),  # float32 output required
    ])
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        metrics=["accuracy"],
        jit_compile=True,   # XLA: moved to compile() in Keras 3
    )
    return model


# ══════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════
def plot_history(history, save_path="models/training_history.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(history.history[metric], label=f"Train {metric.title()}")
        val_key = f"val_{metric}"
        if val_key in history.history:
            ax.plot(history.history[val_key], label=f"Val {metric.title()}")
        ax.set_title(metric.title())
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved training curves → '{save_path}'")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
def train():
    if not os.path.exists(DATA_FILE):
        print(f"[Error] '{DATA_FILE}' not found. Run 1_preprocess.py first.")
        return

    with open(DATA_FILE, "rb") as f:
        data = pickle.load(f)

    inputs          = np.array(data["inputs"])
    outputs         = np.array(data["outputs"])
    vocab_size      = data["vocab_size"]
    sequence_length = data["sequence_length"]

    print(f"Vocab size       : {vocab_size}")
    print(f"Sequence length  : {sequence_length}")
    print(f"Training samples : {len(inputs)}")

    # Split ONCE (not every epoch like validation_split does)
    split    = int(len(inputs) * 0.9)
    train_ds = make_dataset(inputs[:split], outputs[:split], BATCH_SIZE)
    val_ds   = make_dataset(inputs[split:], outputs[split:], BATCH_SIZE, shuffle=False)

    model = build_model(vocab_size, sequence_length)
    model.summary()

    callbacks = [
        ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1),
    ]

    print("\n🚀 Starting fast training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    plot_history(history)
    print(f"\n✅ Done! Model saved → '{MODEL_PATH}'")
    print("Next: python 3_generate.py")


if __name__ == "__main__":
    train()
