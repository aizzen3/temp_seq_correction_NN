"""Evaluate the saved SATIS v3 ensemble on fresh synthetic traces.

Run from the repository root with, for example:

    python synthetic/test_synthetic.py --n-traces 1000 --seed 100000

The test data is generated independently from the training split. Results are
written to synthetic/evaluation/latest_synthetic_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sensor_simulator import generate_ml_dataset
from training_model import N_POINTS, INPUT_COLUMNS, spikes_to_nan, trace_features


ARTIFACTS = PROJECT_ROOT / "synthetic" / "artifacts"
OUTPUT = PROJECT_ROOT / "synthetic" / "evaluation" / "latest_synthetic_metrics.json"


def build_test_arrays(n_traces: int, seed: int):
    _, _, _, frame = generate_ml_dataset(
        n_datasets=n_traces, seed=seed, n_points=N_POINTS
    )
    frame = frame.sort_values(["dataset_id", "time"])
    ids = np.sort(frame["dataset_id"].unique())
    x_raw = frame[list(INPUT_COLUMNS)].to_numpy(np.float32).reshape(
        len(ids), N_POINTS, 3
    )
    y_true = frame[["global_temperature"]].to_numpy(np.float32).reshape(
        len(ids), N_POINTS
    )
    return x_raw, y_true, ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-traces", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=100000)
    args = parser.parse_args()
    if args.n_traces < 1:
        raise ValueError("--n-traces must be positive")

    summary = json.loads((ARTIFACTS / "run_summary.json").read_text())
    if summary["output_mode"] != "sequence" or summary["feature_count"] != 19:
        raise ValueError("This evaluator expects the saved 19-feature sequence model")

    with np.load(ARTIFACTS / "preprocessing_parameters.npz") as saved:
        sensor_mean = np.asarray(saved["sensor_mean"]).reshape(3)
        sensor_std = np.asarray(saved["sensor_std"]).reshape(3)
        y_mean = float(saved["y_mean"])
        y_std = float(saved["y_std"])

    x_raw, y_true, ids = build_test_arrays(args.n_traces, args.seed)
    x = np.stack([
        trace_features(spikes_to_nan(trace), sensor_mean, sensor_std)
        for trace in x_raw
    ])

    seeds = summary["model_seeds"]
    predictions = []
    for seed in seeds:
        model_path = ARTIFACTS / f"model_seed_{seed}.keras"
        model = tf.keras.models.load_model(model_path, compile=False)
        prediction = model.predict(x, batch_size=64, verbose=0)[..., 0]
        predictions.append(prediction * y_std + y_mean)
        del model

    y_pred = np.mean(np.stack(predictions), axis=0)
    residual = y_pred - y_true
    metrics = {
        "evaluation_type": "fresh_synthetic_traces",
        "n_traces": args.n_traces,
        "n_points": N_POINTS,
        "seed": args.seed,
        "model_seeds": seeds,
        "residual_definition": "predicted - true",
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "bias": float(np.mean(residual)),
        "dataset_ids": [int(value) for value in ids],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({key: value for key, value in metrics.items()
                      if key != "dataset_ids"}, indent=2))
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
