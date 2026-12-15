"""Experimental, offline temperature reconstruction for three calibrated channels.

From the project root (uv sync --locked first):
    uv run python experimental_train.py
    uv run python experimental_evaluate.py --synthetic
    uv run python experimental_calibrate.py --calibration-raw calibration.npy --calibration-reference thermometer.npy
    uv run python experimental_evaluate.py --input real/predictions/experimental/calibrated.npy

Training writes only to synthetic/artifacts/experimental by default. Choose a
different --artifacts directory to preserve an earlier experimental model.

Use the same --sample-rate-hz for training and calibration. The simulated time
constants and noise levels below are hypotheses until measured on real sensors.
Each channel must already measure the same physical quantity in the same units.
The model learns a correction to the instantaneous median. It never sees the
absolute level, a window index, or the value of the first observation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "synthetic/artifacts/experimental"
DILATIONS = (1, 2, 4, 8, 16, 32)
MAX_GAP = 16  # interpolate only short, bounded gaps shared by all three sensors
WINDOW = 384
LENGTH = 1024
SEEDS = {"train": 1403, "validation": 2307, "test": 6911}


def simulate(rng, hz, n=LENGTH):
    """One continuous recording. All times are in seconds, amplitudes in arbitrary units."""
    t = np.arange(n) / hz
    # Mix smooth excursions, random walks, steps and quiet intervals.
    level = rng.uniform(-12, 12)
    speed = rng.uniform(0.04, 0.65)
    y = level + np.cumsum(rng.normal(0, speed / np.sqrt(hz), n))
    y += rng.uniform(0.1, 2) * np.sin(2 * np.pi * rng.uniform(0.03, 0.7) * t + rng.uniform(0, 6))
    for _ in range(rng.integers(1, 6)):
        start = rng.uniform(0, t[-1])
        y += rng.uniform(-2, 2) * np.clip((t - start) / rng.uniform(0.01, 1.5), 0, 1)
    if rng.random() < 0.1:
        y[:] = level

    x = np.empty((n, 3))
    for col in x.T:
        # Thermal response, small residual calibration errors, drift and colored noise.
        tau = rng.uniform(0.002, 0.10)
        decay = np.exp(-1 / (hz * tau))
        col[:] = y[0] + lfilter([1 - decay], [1, -decay], y - y[0])
        col += rng.normal(0, 0.04) + rng.normal(0, 0.05) * t / t[-1]
        rho = rng.uniform(0, 0.85)
        noise = rng.normal(0, rng.uniform(0.04, 0.24), n)
        col += lfilter([np.sqrt(1 - rho * rho)], [1, -rho], noise)
        if rng.random() < 0.45:
            col[rng.integers(n) :] += rng.uniform(-1, 1)
        if rng.random() < 0.4:
            step = rng.choice([0.02, 0.1, 0.25])
            col[:] = np.round(col / step) * step
        for _ in range(rng.integers(0, 7)):
            start = rng.integers(n)
            col[start : start + rng.integers(1, 6)] += rng.uniform(-3, 3)
        for _ in range(rng.integers(0, 5)):
            start = rng.integers(n)
            col[start : start + rng.integers(5, 65)] = np.nan
    return x, y


def simulate_fast(rng, n=LENGTH):
    """Sample-domain stress case like sensor_simulator, with known gains removed.

    No thermal lag. Corruptions recur on the original 200-sample timescale.
    """
    y = rng.uniform(-12, 12) + np.cumsum(rng.normal(0, 0.18, n))
    for _ in range(6 * (n // 200)):
        start = rng.integers(n - 45)
        width = rng.integers(15, 45)
        y[start : start + width] += np.linspace(0, rng.uniform(-2, 2), width)
    x = np.empty((n, 3))
    for col, sigma in zip(x.T, (0.15, 0.20, 0.25)):
        # Independent additive faults before the affine conversion back to common units.
        gain = rng.uniform(0.5, 1.8)
        error = rng.normal(0, sigma, n)
        for start in range(0, n - 199, 200):
            for _ in range(2):
                jump = start + rng.integers(10, 190)
                error[jump : start + 200] += rng.uniform(-1, 1)
                gap = start + rng.integers(0, 175)
                error[gap : gap + rng.integers(8, 25)] = np.nan
            for _ in range(3):
                spike = start + rng.integers(0, 186)
                width = rng.integers(4, 15)
                error[spike : spike + width] += rng.uniform(-2, 2) * np.hanning(width)
        col[:] = y + error / gain
    return x, y


def recording_scale(x):
    """One common change scale for the entire recording, never a new zero per window."""
    # Read pairs of consecutive samples at equally spaced positions, even for large files.
    i = np.linspace(0, len(x) - 2, min(len(x) - 1, 100000), dtype=int)
    a, b = np.asarray(x[i], float), np.asarray(x[i + 1], float)
    diff = np.abs(b - a)
    finite = diff[np.isfinite(diff)]
    if not finite.size:
        raise ValueError("No consecutive valid readings to estimate a change scale.")
    step = np.median(finite)
    if step == 0:  # mostly constant or quantized sensors
        positive = finite[finite > 0]
        # Sparse steps do not give a meaningful noise scale. Fall back to the
        # median instead of letting learned biases distort a flat recording.
        if len(positive) < 0.05 * len(finite):
            return 0.0
        step = np.median(positive)
    return float(step)


def prepare(x, scale):
    """Make local, level-independent features. Return NaN where we abstain."""
    x = np.asarray(x, dtype=np.float64)
    observed = np.isfinite(x)
    present = observed.any(axis=1)
    base = np.full(len(x), np.nan)
    base[present] = np.nanmedian(np.where(observed, x, np.nan)[present], axis=1)
    pos = np.arange(len(x))
    left = np.maximum.accumulate(np.where(present, pos, -len(x)))
    right = np.minimum.accumulate(np.where(present, pos, 2 * len(x))[::-1])[::-1]
    fill = (~present) & (left >= 0) & (right < len(x)) & (right - left <= MAX_GAP + 1)
    if fill.any():
        i, j = left[fill], right[fill]
        base[fill] = base[i] + (base[j] - base[i]) * (pos[fill] - i) / (j - i)
    if scale == 0:
        return None, base
    residual = np.where(observed, (x - base[:, None]) / scale, 0)
    change = np.diff(base, prepend=base[0]) / scale
    change[~np.isfinite(change)] = 0
    # Neighbor differences say which particular channel jumped or stopped changing.
    increments = np.diff(x, axis=0, prepend=x[:1]) / scale
    increments[~np.isfinite(increments)] = 0
    features = np.column_stack(
        (residual.clip(-20, 20), observed, change.clip(-20, 20), increments.clip(-10, 10))
    )
    return features.astype(np.float32), base


def build_model():
    """Finite, symmetric context lets inference stitch nonoverlapping output blocks."""
    inputs = tf.keras.Input(shape=(None, 10))
    x = tf.keras.layers.Conv1D(32, 1)(inputs)
    for dilation in DILATIONS:
        update = tf.keras.layers.Conv1D(
            32, 5, padding="same", dilation_rate=dilation, activation="relu"
        )(x)
        x = tf.keras.layers.Add()([x, tf.keras.layers.Conv1D(32, 1)(update)])
    correction = tf.keras.layers.Conv1D(1, 1, kernel_initializer="zeros")(x)
    model = tf.keras.Model(inputs, correction)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001, clipnorm=1.0), loss=tf.keras.losses.Huber()
    )
    return model


def examples(split, count, hz):
    """Generate independent recordings BEFORE taking random, overlapping crops."""
    rng = np.random.default_rng(SEEDS[split])
    records = []
    for i in range(count + count // 2):
        x, y = simulate(rng, hz) if i < count else simulate_fast(rng)
        scale = recording_scale(x)
        features, base = prepare(x, scale)
        if features is None:
            raise ValueError("Degenerate simulated recording. Check the sampling rate.")
        records.append((features, base, scale, y))
    return records


def fit_arrays(records):
    rng = np.random.default_rng(42)
    inputs, targets, weights = [], [], []
    for features, base, scale, y in records:
        for start in rng.integers(0, len(y) - WINDOW + 1, 3):
            sl = slice(start, start + WINDOW)
            inputs.append(features[sl])
            targets.append(np.nan_to_num((y[sl] - base[sl]) / scale))
            # Targets are in units of local change. Restore the relative weight
            # of high-variation records in the linear part of the Huber loss.
            weights.append(np.isfinite(base[sl]) * (scale / 0.12))
    return (
        np.stack(inputs),
        np.asarray(targets, np.float32)[..., None],
        np.asarray(weights, np.float32),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sample-rate-hz", type=float, default=100)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument(
        "--records",
        type=int,
        default=384,
        help="Thermal recordings. An additional half as many fast recordings are generated.",
    )
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    hz = args.sample_rate_hz
    if not np.isfinite(hz) or hz <= 0 or args.epochs < 1 or args.records < 1:
        parser.error("Use a positive finite sampling rate, epoch count and recording count.")
    tf.keras.utils.set_random_seed(101)
    training = examples("train", args.records, hz)
    train_x, train_y, weights = fit_arrays(training)
    validation = examples("validation", 64, hz)
    val_x, base, scales, reference = (np.stack(col) for col in zip(*validation))

    class ValidationMAE(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            residual = self.model(val_x, training=False).numpy()[..., 0]
            error = base + residual * scales[:, None] - reference
            if not np.isfinite(error[np.isfinite(base)]).all():
                raise ValueError("Nonfinite validation prediction.")
            logs["slow"] = np.nanmean(abs(error[:64]))
            logs["fast"] = np.nanmean(abs(error[64:]))
            logs["record_mae"] = float(np.nanmean(np.abs(error)))

    model = build_model()
    print("Validation median MAE", np.nanmean(np.abs(base - reference)), flush=True)
    monitor = {"monitor": "record_mae", "mode": "min"}
    history = model.fit(
        train_x,
        train_y,
        sample_weight=weights,
        batch_size=32,
        epochs=args.epochs,
        verbose=2,
        callbacks=[
            ValidationMAE(),
            tf.keras.callbacks.ReduceLROnPlateau(**monitor, patience=3),
            tf.keras.callbacks.EarlyStopping(**monitor, patience=6, restore_best_weights=True),
        ],
    )
    scores = history.history["record_mae"]
    config = {
        "sample_rate_hz": hz,
        "train_records": len(training),
        "thermal_train_records": args.records,
        "validation_records": len(validation),
        "best_epoch": int(np.argmin(scores)) + 1,
        "validation_mae": min(scores),
        "dilations": DILATIONS,
        "max_gap": MAX_GAP,
        "feature_version": 1,
        "seeds": SEEDS,
    }
    args.artifacts.mkdir(exist_ok=True, parents=True)
    model.save(args.artifacts / "residual.keras", include_optimizer=False)
    (args.artifacts / "experiment.json").write_text(json.dumps(config, indent=2))
    print(config, args.artifacts)


if __name__ == "__main__":
    main()
