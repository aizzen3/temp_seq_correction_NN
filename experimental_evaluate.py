"""Test the experimental model or reconstruct a calibrated recording offline.

    python experimental_evaluate.py --synthetic
    python experimental_evaluate.py --input real/predictions/experimental/calibrated.npy
    python experimental_evaluate.py --input calibrated.npy --reference independent.npy

--input requires the .json sidecar from experimental_calibrate.py.
--reference must be an independent, time-aligned temperature at every sample,
in the calibrated units. No reference means no accuracy claim. The output
arrays predictions.npy and smoothed_median.npy are aligned with the input.
The latter averages nine consecutive medians as a comparison for slow signals.
For very sparse changes (<5% of sampled increments nonzero), predictions.npy
uses the unsmoothed sensor median. Check the method in metrics.json.
Gaps shared by all sensors are left NaN at
record boundaries and when longer than MAX_GAP. No resampling is performed.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from experimental_calibrate import load_array, load_channels
from experimental_train import (
    ARTIFACTS,
    DILATIONS,
    MAX_GAP,
    ROOT,
    SEEDS,
    prepare,
    recording_scale,
    simulate,
    simulate_fast,
)


def predict_blocks(model, x, scale, size=32768):
    """Keep only central predictions with full context, even across I/O blocks."""
    # Radius of kernel-5 convolutions, plus interpolation and first difference.
    context = 2 * sum(DILATIONS) + MAX_GAP + 1
    for start in range(0, len(x), size):
        end = min(start + size, len(x))
        left = max(0, start - context)
        right = min(len(x), end + context)
        keep = slice(start - left, end - left)
        features, base = prepare(x[left:right], scale)
        if features is None:
            delta = np.zeros(len(base))
        else:
            delta = model(features[None], training=False).numpy()[0, :, 0]
        if not np.all(np.isfinite(delta)):
            raise ValueError("Nonfinite model output. Check calibration and input range.")
        # Centered 9-sample moving average of the median, ignoring missing values.
        valid = np.isfinite(base)

        def rolling_sum(values):
            return np.convolve(np.pad(values, 4), np.ones(9), mode="valid")

        smooth = rolling_sum(np.where(valid, base, 0)) / np.maximum(rolling_sum(valid), 1)
        smooth[~valid] = np.nan
        yield slice(start, end), base[keep], smooth[keep], base[keep] + scale * delta[keep]


class Scores:
    """Compare methods on exactly the same samples without collecting a full file."""

    def __init__(self):
        self.total = self.covered = self.scored = 0
        self.sums = np.zeros((3, 3))

    def add(self, median, smooth, prediction, reference):
        self.total += len(prediction)
        valid = np.isfinite(prediction)
        self.covered += int(valid.sum())
        if reference is None:
            return
        valid &= np.isfinite(reference)
        self.scored += int(valid.sum())
        for row, values in zip(self.sums, (median, smooth, prediction)):
            error = values[valid] - reference[valid]
            row += (np.abs(error).sum(), np.square(error).sum(), error.sum())

    def report(self, has_reference):
        if not self.covered:
            raise ValueError("No samples could be reconstructed.")
        result = {"samples": self.total, "predicted": self.covered, "scored": self.scored}
        if has_reference:
            if not self.scored:
                raise ValueError("No finite reference values at predicted samples.")
            result["metrics"] = {
                name: {"mae": mae, "rmse": np.sqrt(mse), "bias": bias}
                for name, (mae, mse, bias) in zip(
                    ("median", "smoothed_median_9", "model"), self.sums / self.scored
                )
            }
        return result


def plot(path, x, estimate, baseline, reference, hz, label):
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), constrained_layout=True)
    for ax, length in zip(axes, (len(x), min(len(x), max(1, round(5 * hz))))):
        idx = np.linspace(0, length - 1, min(length, 20000), dtype=int)
        for i in range(3):
            ax.plot(idx / hz, x[idx, i], lw=0.8, alpha=0.5, label=f"Channel {i + 1}")
        ax.plot(idx / hz, baseline[idx], color="teal", lw=1.1, label="Smoothed median")
        if reference is not None:
            ax.plot(idx / hz, reference[idx], color="black", lw=1.6, label="Reference")
        ax.plot(idx / hz, estimate[idx], color="crimson", lw=1.2, label="Prediction")
        ax.set(xlabel="Elapsed seconds", ylabel=label)
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=6)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def synthetic(model, hz, out):
    rng = np.random.default_rng(SEEDS["test"])
    thermal, fast = Scores(), Scores()
    for i in range(192):
        if i < 128:
            scores = thermal
            x, y = simulate(rng, hz)
        else:
            scores = fast
            x, y = simulate_fast(rng)
        scale = recording_scale(x)
        _, base, smooth, pred = next(predict_blocks(model, x, scale, len(x)))
        scores.add(base, smooth, pred, y)
        if i == 0:
            # A change in the starting level should translate the entire prediction.
            # Changing block boundaries must also preserve the predictions.
            shifted = x + 2
            blocks = predict_blocks(model, shifted, recording_scale(shifted), size=200)
            shifted_pred = np.concatenate([block[-1] for block in blocks])
            np.testing.assert_allclose(shifted_pred, pred + 2, atol=1e-5, rtol=1e-5)
        if i in (0, 128):
            name = "thermal.png" if i == 0 else "fast.png"
            plot(out / name, x, pred, smooth, y, hz, "Simulated temperature")
    plateau = np.full((400, 3), 25.0)
    plateau[200:] += 10
    plateau[75:105] = np.nan
    pred = np.concatenate(
        [block[-1] for block in predict_blocks(model, plateau, recording_scale(plateau), size=80)]
    )
    np.testing.assert_array_equal(pred, plateau[:, 0])
    return {
        "mode": "synthetic",
        "test_seed": SEEDS["test"],
        "recordings": 192,
        "shift_block_and_plateau_checks": "passed",
        "thermal": thermal.report(True),
        "fast": fast.report(True),
    }


def recording(model, hz, out, path, reference_path):
    metadata = json.loads(path.with_suffix(".json").read_text())
    mode = metadata["mode"]
    if mode not in ("manual", "identity", "fitted", "relative"):
        raise ValueError("Expected a calibrated file from experimental_calibrate.py.")
    if not np.isclose(hz, metadata["sample_rate_hz"], rtol=1e-6, atol=0):
        raise ValueError("Sample rates differ. Retrain with the recording's --sample-rate-hz.")
    x = load_channels(path)
    if len(x) != metadata["samples"] or len(x) < 2:
        raise ValueError("Check calibration metadata and recording length.")
    ref = None
    if reference_path:
        if mode == "relative":
            raise ValueError(
                "Relative deviations are unitless. Use physical calibration before scoring."
            )
        if "calibration_reference" in metadata:
            fit_path = Path(metadata["calibration_reference"])
            if reference_path.resolve() == fit_path or (
                fit_path.exists() and reference_path.samefile(fit_path)
            ):
                raise ValueError(
                    "Use a different reference recording for evaluation and calibration."
                )
        ref = load_array(reference_path)
        if ref.shape not in ((len(x),), (len(x), 1)):
            raise ValueError("Expected one time-aligned reference value per input sample.")
        ref = ref.reshape(-1)
    scale = recording_scale(x)
    if scale == 0:
        print("Too few changes to estimate a noise scale. Using only the sensor median.")
    scores = Scores()
    pred = np.lib.format.open_memmap(
        out / "predictions.npy", mode="w+", dtype="float64", shape=(len(x),)
    )
    baseline = np.lib.format.open_memmap(
        out / "smoothed_median.npy", mode="w+", dtype="float64", shape=(len(x),)
    )
    for sl, base, smooth, estimate in predict_blocks(model, x, scale):
        baseline[sl] = smooth
        pred[sl] = estimate
        scores.add(base, smooth, estimate, None if ref is None else ref[sl])
    pred.flush()
    baseline.flush()
    metrics = scores.report(ref is not None)
    if not scale and ref is not None:
        metrics["metrics"].pop("model")
    label = "Unitless deviations" if mode == "relative" else "Calibrated units"
    if ref is None:
        print("No reference supplied. Accuracy is unknown.")
    plot(out / "prediction.png", x, pred, baseline, ref, hz, label)
    return dict(
        mode=mode,
        units=label,
        input=str(path),
        change_scale=scale,
        method="model" if scale else "median",
        reference=str(reference_path) if reference_path else None,
        **metrics,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--input", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--output-dir", type=Path, help="Fresh result directory")
    args = parser.parse_args()
    if args.synthetic and args.reference:
        parser.error("--reference requires --input")
    if not all((args.artifacts / file).is_file() for file in ("residual.keras", "experiment.json")):
        parser.error("Missing model. Run experimental_train.py first or check --artifacts.")
    if args.input and not (args.input.is_file() and args.input.with_suffix(".json").is_file()):
        parser.error(
            "Provide the .npy file and .json sidecar created by experimental_calibrate.py."
        )
    config = json.loads((args.artifacts / "experiment.json").read_text())
    if (
        config["feature_version"] != 1
        or tuple(config["dilations"]) != DILATIONS
        or config["max_gap"] != MAX_GAP
    ):
        parser.error("Preprocessing changed. Retrain the experimental model.")
    model = tf.keras.models.load_model(args.artifacts / "residual.keras", compile=False)
    hz = config["sample_rate_hz"]
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    directory = "synthetic/evaluation" if args.synthetic else "real/predictions"
    out = args.output_dir or ROOT / directory / "experimental" / stamp
    out.mkdir(parents=True, exist_ok=False)
    if args.synthetic:
        result = synthetic(model, hz, out)
    else:
        result = recording(model, hz, out, args.input, args.reference)
    result["training"] = config
    summary = json.dumps(result, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(summary)
    print(summary)
    print("Saved to", out)


if __name__ == "__main__":
    main()
