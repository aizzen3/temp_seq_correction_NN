"""Train SATIS temperature estimators on complete simulated traces.

The shared trainer lives at the repository root. The default experiment maps each
200-point sensor trace to 200 temperature estimates. To train a centered-window
model that predicts one point at a time, change OUTPUT_MODE to "point" and set
POINT_WINDOW to the desired input length (50 or 200, for example).

All model seeds see the SAME training/validation traces. Only initialization
and training order vary. The held-out test split is saved but never evaluated
here. Validation plots are diagnostic, not final test results.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers as L

from sensor_simulator import generate_ml_dataset


# ------------------------------- Configuration -------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
OUT = PROJECT_ROOT / "synthetic" / "artifacts"
INPUT_COLUMNS = ("signal2_noisy", "signal3_noisy", "signal4_noisy")
N_DATASETS = 1000
N_POINTS = 200
DATA_SEED = 42
SPLIT_SEED = 42
MODEL_SEEDS = (101, 202, 303, 404)

OUTPUT_MODE = "sequence"  # "sequence": 200 -> 200; "point": window -> 1
POINT_WINDOW = 50        # Used only in point mode; set to 200 for 200 -> 1
SPIKE_THRESHOLD = 5.0    # Same MAD-based filter as in the original script

MAX_EPOCHS = 200
SEQUENCE_BATCH_SIZE = 32
POINT_BATCH_SIZE = 128
LEARNING_RATE = 1e-3
LR_PATIENCE = 12
STOP_PATIENCE = 35
PATIENCE_MIN_DELTA = 1e-4  # Both callbacks monitor normalized validation MAE

MODEL_CONFIG = dict(filters=256, kernel=3, dilation=4, lstm=128, dropout=0.1)
HUBER_DELTA = 1.0         # Target is standardized using TRAINING statistics
CHANGE_LOSS_WEIGHT = 0.0  # First run: Huber only. Later try e.g. 0.1 in sequence mode.

# Feature order: 3 globally scaled readings, 3 changes from each sensor's first
# valid reading, 3 observation masks, 3 one-step derivatives, 3 sensor anchors,
# 3 anchor positions, and 1 absolute time coordinate.
FEATURE_COUNT = 19


# -------------------------------- Preprocessing ------------------------------
def spikes_to_nan(trace: np.ndarray, threshold: float = SPIKE_THRESHOLD) -> np.ndarray:
    """Keep the previous experiment's detector for an architecture comparison."""
    d = np.diff(trace, axis=0, prepend=trace[:1])
    med = np.nanmedian(d, axis=0)
    mad = np.nanmedian(np.abs(d - med), axis=0)
    mad = np.where(np.isfinite(mad) & (mad >= 1e-8), mad, 1e-8)
    out = trace.copy()
    out[np.abs((d - med) / mad) > threshold] = np.nan
    return out


def trace_features(trace: np.ndarray, sensor_mean: np.ndarray,
                   sensor_std: np.ndarray) -> np.ndarray:
    """Retain raw level AND position relative to an early observed reading.

    Missing values are forward-filled for numerical input; masks tell the model
    which readings were actually observed. No per-window centering is applied.
    """
    n_points = len(trace)
    mask = np.isfinite(trace).astype(np.float32)
    filled = pd.DataFrame(trace).ffill().fillna(pd.Series(sensor_mean)).to_numpy(np.float32)

    first_idx = np.argmax(mask.astype(bool), axis=0)
    has_observation = mask.any(axis=0).astype(bool)
    anchors = filled[first_idx, np.arange(3)]
    anchors = np.where(has_observation, anchors, sensor_mean)

    global_values = (filled - sensor_mean) / sensor_std
    from_anchor = (filled - anchors) / sensor_std
    derivatives = np.diff(filled, axis=0, prepend=filled[:1]) / sensor_std
    anchor_values = np.broadcast_to((anchors - sensor_mean) / sensor_std, (n_points, 3))
    anchor_positions = np.broadcast_to(first_idx / max(n_points - 1, 1), (n_points, 3))
    absolute_time = np.linspace(0.0, 1.0, n_points, dtype=np.float32)[:, None]

    return np.concatenate((global_values, from_anchor, mask, derivatives,
                           anchor_values, anchor_positions, absolute_time),
                          axis=1).astype(np.float32)


def prepare_data():
    # generate_ml_dataset also creates an imputed X that is intentionally unused;
    # all features below are derived from the noisy columns of its DataFrame.
    _, _, _, df = generate_ml_dataset(n_datasets=N_DATASETS, seed=DATA_SEED,
                                      n_points=N_POINTS)
    df = df.sort_values(["dataset_id", "time"])
    ids = np.sort(df["dataset_id"].unique())
    counts = df.groupby("dataset_id").size().to_numpy()
    if len(ids) != N_DATASETS or not np.all(counts == N_POINTS):
        raise ValueError("Expected N_DATASETS complete traces of N_POINTS each.")

    x_raw = df[list(INPUT_COLUMNS)].to_numpy(np.float32).reshape(len(ids), N_POINTS, 3)
    y_raw = df[["global_temperature"]].to_numpy(np.float32).reshape(len(ids), N_POINTS, 1)
    times = df["time"].to_numpy(np.float32).reshape(len(ids), N_POINTS)
    if not np.allclose(times, times[0]):
        raise ValueError("The traces do not share a common time grid.")

    x_clean = np.stack([spikes_to_nan(trace) for trace in x_raw])
    order = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    x_clean, y_raw, ids = x_clean[order], y_raw[order], ids[order]
    n_train = int(0.70 * len(ids))
    n_val = int(0.15 * len(ids))
    slices = dict(train=slice(0, n_train),
                  validation=slice(n_train, n_train + n_val),
                  test=slice(n_train + n_val, None))

    # Every fitted statistic comes from the TRAINING traces only.
    sensor_mean = np.nanmean(x_clean[slices["train"]], axis=(0, 1)).astype(np.float32)
    sensor_std = np.nanstd(x_clean[slices["train"]], axis=(0, 1)).astype(np.float32)
    if not np.all(np.isfinite(sensor_mean)) or np.any(sensor_std < 1e-8):
        raise ValueError("A training sensor has no usable variation.")
    sensor_std += 1e-8
    y_mean = np.float32(y_raw[slices["train"]].mean())
    y_std = np.float32(y_raw[slices["train"]].std() + 1e-8)

    parts = {}
    for name, sl in slices.items():
        x = np.stack([trace_features(t, sensor_mean, sensor_std)
                      for t in x_clean[sl]])
        y_original = y_raw[sl]
        parts[name] = dict(x=x, y=(y_original - y_mean) / y_std,
                           y_raw=y_original, ids=ids[sl])
        print(f"{name:>10}: X{x.shape}, Y{y_original.shape}")

    stats = dict(sensor_mean=sensor_mean, sensor_std=sensor_std,
                 y_mean=y_mean, y_std=y_std, time_grid=times[0],
                 train_temperature_mean_by_time=y_raw[slices["train"]].mean(axis=0))
    return parts, stats


# --------------------------- TensorFlow input pipelines ----------------------
def make_dataset(part, mode: str, *, batch_size: int, training: bool = False,
                 model_seed: int = 0):
    x = part["x"]
    y = part["y"]

    if mode == "sequence":
        ds = tf.data.Dataset.from_tensor_slices((x, y))
        if training:
            ds = ds.shuffle(len(x), seed=model_seed, reshuffle_each_iteration=True)
    else:
        # Construct only the requested window for each sample. Materializing
        # 200 copies of a 200-point trace would use several GB of RAM.
        trace_ids = np.repeat(np.arange(len(x), dtype=np.int32), N_POINTS)
        targets = np.tile(np.arange(N_POINTS, dtype=np.int32), len(x))
        if training:
            order = np.random.default_rng(model_seed).permutation(len(targets))
            trace_ids, targets = trace_ids[order], targets[order]

        x_const = tf.convert_to_tensor(x)
        y_const = tf.convert_to_tensor(y)
        ds = tf.data.Dataset.from_tensor_slices((trace_ids, targets))
        if training:
            ds = ds.shuffle(min(len(targets), 10000), seed=model_seed,
                            reshuffle_each_iteration=True)

        def extract(trace_id, target):
            start = tf.clip_by_value(target - POINT_WINDOW // 2, 0,
                                     N_POINTS - POINT_WINDOW)
            indices = tf.range(start, start + POINT_WINDOW)
            window = tf.gather(tf.gather(x_const, trace_id), indices)
            relative_target_time = (tf.cast(indices - target, tf.float32)
                                    / tf.cast(POINT_WINDOW, tf.float32))[:, None]
            window = tf.concat((window, relative_target_time), axis=-1)
            label = tf.gather(tf.gather(y_const, trace_id), target)
            return tf.ensure_shape(window, (POINT_WINDOW, FEATURE_COUNT + 1)), \
                tf.ensure_shape(label, (1,))

        ds = ds.map(extract, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# ---------------------------------- Model ------------------------------------
@tf.keras.utils.register_keras_serializable(package="SATIS")
class LevelAndChangeLoss(tf.keras.losses.Loss):
    """Huber level error, with an OPTIONAL sequence-difference error."""

    def __init__(self, delta=1.0, change_weight=0.0, **kwargs):
        super().__init__(**kwargs)
        self.delta = float(delta)
        self.change_weight = float(change_weight)

    def call(self, y_true, y_pred):
        error = tf.abs(y_true - y_pred)
        huber = tf.where(error <= self.delta, 0.5 * tf.square(error),
                         self.delta * (error - 0.5 * self.delta))
        per_trace = tf.reduce_mean(huber, axis=tuple(range(1, len(y_pred.shape))))
        if self.change_weight:
            true_change = y_true[:, 1:, :] - y_true[:, :-1, :]
            pred_change = y_pred[:, 1:, :] - y_pred[:, :-1, :]
            change_error = tf.reduce_mean(tf.abs(true_change - pred_change),
                                          axis=(1, 2))
            per_trace = per_trace + self.change_weight * change_error
        return per_trace

    def get_config(self):
        return {**super().get_config(), "delta": self.delta,
                "change_weight": self.change_weight}


def build_model(mode: str):
    length = N_POINTS if mode == "sequence" else POINT_WINDOW
    input_channels = FEATURE_COUNT + int(mode == "point")
    inp = L.Input((length, input_channels), name="sensor_features")
    values = inp[:, :, 0:3]
    from_anchor = inp[:, :, 3:6]
    mask = inp[:, :, 6:9]
    derivatives = inp[:, :, 9:12]

    # The attention scores are independently learned by each model. A masked
    # sensor receives almost no weight; its numeric features are gated as well.
    penalty = L.Rescaling(scale=1e4, offset=-1e4)(mask)
    logits = L.Add()([L.Dense(3, name="sensor_logits")(inp), penalty])
    weights = L.Softmax(axis=-1, name="sensor_attention")(logits)
    weighted_values = L.Multiply()([values, weights, mask])
    weighted_anchor_diff = L.Multiply()([from_anchor, weights, mask])
    weighted_derivatives = L.Multiply()([derivatives, weights, mask])
    x = L.Concatenate()([weighted_values, weighted_anchor_diff,
                         weighted_derivatives, mask, inp[:, :, 12:]])

    x = L.Conv1D(MODEL_CONFIG["filters"], MODEL_CONFIG["kernel"],
                 dilation_rate=MODEL_CONFIG["dilation"], padding="same",
                 activation="relu", name="conv1d")(x)
    x = L.LayerNormalization(name="conv_norm")(x)
    x = L.Bidirectional(L.LSTM(MODEL_CONFIG["lstm"],
                              return_sequences=(mode == "sequence")),
                        name="bidirectional_lstm")(x)
    x = L.Dropout(MODEL_CONFIG["dropout"])(x)
    x = L.Dense(64, activation="relu", name="dense_features")(x)
    out = L.Dense(1, name="normalized_temperature")(x)
    model = tf.keras.Model(inp, out, name=f"satis_{mode}")
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                  loss=LevelAndChangeLoss(delta=HUBER_DELTA,
                                          change_weight=CHANGE_LOSS_WEIGHT),
                  metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")])
    return model


class LearningRateRecorder(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.rates = []

    def on_epoch_end(self, epoch, logs=None):
        self.rates.append(float(tf.keras.backend.get_value(
            self.model.optimizer.learning_rate)))


# --------------------------- Compare on validation ---------------------------
def predict_traces(model, validation_ds, n_traces: int, y_mean: float,
                   y_std: float) -> np.ndarray:
    normalized = model.predict(validation_ds, verbose=0)
    if OUTPUT_MODE == "point":
        normalized = normalized.reshape(n_traces, N_POINTS, 1)
    return (normalized[:, :, 0] * y_std + y_mean).astype(np.float32)


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def save_validation_plots(y_true, predictions, baseline, selected, time_grid):
    plots = OUT / "validation_plots"
    plots.mkdir(exist_ok=True)
    residuals = predictions[selected] - y_true

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time_grid, np.abs(y_true - baseline).mean(axis=0), label="Train-mean baseline")
    for name, pred in predictions.items():
        ax.plot(time_grid, np.abs(y_true - pred).mean(axis=0),
                label=name, alpha=0.85, lw=1.6)
    ax.set(xlabel="Simulator time", ylabel="Validation MAE",
           title="Pointwise error on held-out validation traces")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(plots / "pointwise_validation_mae.png", dpi=200)
    plt.close(fig)

    mean = residuals.mean(axis=0)
    std = residuals.std(axis=0, ddof=1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(time_grid, mean - std, mean + std, alpha=0.18,
                    label="±1 std across traces")
    ax.plot(time_grid, mean, label="Mean predicted − true")
    ax.axhline(0, color="black", ls="--", lw=1)
    ax.set(xlabel="Simulator time", ylabel="Temperature residual",
           title=f"Validation residuals: {selected}")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots / "selected_mean_residual.png", dpi=200)
    plt.close(fig)

    rows = np.random.default_rng(2026).choice(len(y_true),
                                              size=min(4, len(y_true)),
                                              replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, row in zip(axes.flat, rows):
        ax.plot(time_grid, y_true[row], color="black", label="True")
        ax.plot(time_grid, predictions[selected][row], color="tab:red",
                label="Predicted")
        ax.set(title=f"Validation trace {row}", xlabel="Simulator time",
               ylabel="Temperature")
        ax.grid(alpha=0.2)
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(plots / "selected_example_traces.png", dpi=200)
    plt.close(fig)


def main():
    if OUTPUT_MODE not in ("sequence", "point"):
        raise ValueError("OUTPUT_MODE must be 'sequence' or 'point'.")
    if not 1 <= POINT_WINDOW <= N_POINTS:
        raise ValueError("POINT_WINDOW must be between 1 and N_POINTS.")
    if CHANGE_LOSS_WEIGHT < 0 or (OUTPUT_MODE == "point" and CHANGE_LOSS_WEIGHT):
        raise ValueError("Change loss is nonnegative and only works in sequence mode.")
    if not MODEL_SEEDS or len(set(MODEL_SEEDS)) != len(MODEL_SEEDS):
        raise ValueError("Specify at least one distinct model seed.")
    OUT.mkdir(parents=True, exist_ok=True)
    parts, stats = prepare_data()
    np.savez_compressed(OUT / "preprocessing_parameters.npz", **stats)
    np.savez_compressed(OUT / "heldout_test_data.npz", **parts["test"])

    y_val = parts["validation"]["y_raw"][:, :, 0]
    baseline = np.broadcast_to(stats["train_temperature_mean_by_time"][:, 0],
                               y_val.shape)
    predictions = {}
    individual_scores = {}
    batch_size = (SEQUENCE_BATCH_SIZE if OUTPUT_MODE == "sequence"
                  else POINT_BATCH_SIZE)
    val_ds = make_dataset(parts["validation"], OUTPUT_MODE,
                          batch_size=batch_size)

    for seed in MODEL_SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        train_ds = make_dataset(parts["train"], OUTPUT_MODE,
                                batch_size=batch_size, training=True,
                                model_seed=seed)
        model = build_model(OUTPUT_MODE)
        recorder = LearningRateRecorder()
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=MAX_EPOCHS, verbose=2,
            callbacks=[
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_mae", mode="min", factor=0.5,
                    patience=LR_PATIENCE, min_delta=PATIENCE_MIN_DELTA,
                    min_lr=1e-6, verbose=1),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_mae", mode="min", patience=STOP_PATIENCE,
                    min_delta=PATIENCE_MIN_DELTA, restore_best_weights=True,
                    verbose=1),
                recorder,
            ],
        )
        model.save(OUT / f"model_seed_{seed}.keras")
        log = pd.DataFrame(history.history)
        log["learning_rate_recorded"] = recorder.rates
        log.to_csv(OUT / f"history_seed_{seed}.csv", index_label="epoch")

        pred = predict_traces(model, val_ds, len(y_val),
                              float(stats["y_mean"]), float(stats["y_std"]))
        predictions[f"seed_{seed}"] = pred
        individual_scores[f"seed_{seed}"] = mae(y_val, pred)
        print(f"Seed {seed}: validation MAE = {individual_scores[f'seed_{seed}']:.6f}")
        del model, train_ds

    ensemble = np.mean(np.stack(list(predictions.values()), axis=0),
                       axis=0).astype(np.float32)
    predictions["ensemble"] = ensemble
    ensemble_score = mae(y_val, ensemble)
    best_single = min(individual_scores, key=individual_scores.get)
    selected = ("ensemble" if ensemble_score <= individual_scores[best_single]
                else best_single)
    scores = {"train_mean_baseline": mae(y_val, baseline),
              **individual_scores, "ensemble": ensemble_score}

    np.savez_compressed(OUT / "validation_predictions.npz",
                        y_true=y_val, baseline=baseline,
                        ids=parts["validation"]["ids"], time=stats["time_grid"],
                        **predictions)
    save_validation_plots(y_val, predictions, baseline, selected,
                          stats["time_grid"])
    config = dict(n_datasets=N_DATASETS, n_points=N_POINTS, data_seed=DATA_SEED,
                  split_seed=SPLIT_SEED, model_seeds=list(MODEL_SEEDS),
                  output_mode=OUTPUT_MODE, point_window=POINT_WINDOW,
                  spike_threshold=SPIKE_THRESHOLD, max_epochs=MAX_EPOCHS,
                  batch_size=batch_size, lr_patience=LR_PATIENCE,
                  stop_patience=STOP_PATIENCE, patience_min_delta=PATIENCE_MIN_DELTA,
                  learning_rate=LEARNING_RATE, huber_delta=HUBER_DELTA,
                  change_loss_weight=CHANGE_LOSS_WEIGHT, model=MODEL_CONFIG,
                  feature_count=FEATURE_COUNT,
                  feature_order=["scaled_values_3", "from_first_valid_3",
                                 "observed_masks_3", "derivatives_3",
                                 "first_valid_values_3", "first_valid_positions_3",
                                 "absolute_time_1", "point_relative_target_1_if_point"],
                  validation_mae=scores, selected_on_validation=selected,
                  test_predictions_made=False)
    with (OUT / "run_summary.json").open("w") as f:
        json.dump(config, f, indent=2)
    print("Validation MAE:", scores)
    print("Selected on validation:", selected)
    print("Test predictions were not made. Saved artifacts to:", OUT)


if __name__ == "__main__":
    main()
