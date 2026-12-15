"""Convert three sensor channels into common units before experimental prediction.

Run from the checkout root. The input defaults to real/input/temp_channels.npy.
Choose one command and use a fresh --output path for subsequent runs.

    python experimental_calibrate.py --calibration-raw calibration.npy --calibration-reference thermometer.npy
    python experimental_calibrate.py --gain G1 G2 G3 --offset B1 B2 B3
    python experimental_calibrate.py --identity
    python experimental_calibrate.py --relative

Fitting needs an independent recording with synchronized, preferably equilibrated
reference temperatures spanning the operating range. The conversion is affine
and cannot remove sensor lag or nonlinear response. Reported fit errors use only
retained calibration pairs. They do not measure prediction accuracy. As a
heuristic, temperature R² below 0.9 warns and below 0.1 rejects the fit.
Relative mode assumes all channels increase with temperature. It discards
absolute level and scale. The result is unsuitable for temperature metrics.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np


def load_array(path):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(a, np.ndarray) or not a.size or a.dtype.kind not in "iuf":
        raise ValueError(f"{path} must be a nonempty numeric .npy array")
    return a


def load_channels(path):
    a = load_array(path)
    if a.ndim != 2 or 3 not in a.shape:
        raise ValueError(f"{path} must have shape (N, 3) or (3, N)")
    return a if a.shape[1] == 3 else a.T


def sample_rows(n):
    """Bound the statistics pass while covering the whole recording."""
    return np.linspace(0, n - 1, num=min(n, 200_000), dtype=int)


def fit_channel(readings, reference):
    """Fit noisy readings against known temperatures, then invert the line."""
    valid = np.isfinite(readings) & np.isfinite(reference)
    temp, raw = reference[valid], readings[valid]
    if len(temp) < 2 or np.ptp(temp) == 0 or np.ptp(raw) == 0:
        raise ValueError("Calibration needs distinct finite temperatures and sensor readings")

    # Initialize with median slopes of separated pairs to resist sensor spikes.
    order = np.argsort(temp)
    half = len(order) // 2
    low, high = order[:half], order[-half:]
    dt = temp[high] - temp[low]
    slope = np.median((raw[high] - raw[low])[dt > 0] / dt[dt > 0])
    residual = raw - slope * temp
    deviation = np.abs(residual - np.median(residual))
    tolerance = max(6 * np.median(deviation), 1e-12 * np.max(np.abs(raw)))
    keep = deviation <= tolerance
    x, y = temp[keep], raw[keep]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("Insufficient calibration range after outlier removal")
    centered = x - x.mean()
    slope = np.dot(centered, y - y.mean()) / np.dot(centered, centered)
    if slope == 0 or not np.isfinite(slope):
        raise ValueError("No usable linear response to reference temperature")
    gain = 1 / slope
    offset = x.mean() - gain * y.mean()
    mse = np.mean((gain * y + offset - x) ** 2)
    return (
        gain,
        offset,
        len(x),
        {
            "reference_range": [x.min(), x.max()],
            "temperature_rmse": np.sqrt(mse),
            "temperature_r2": 1 - mse / np.var(x),
            "extrapolated_samples": 0,
        },
    )


def coefficients(args, data):
    if args.gain is not None:
        return np.array(args.gain), np.array(args.offset), {"mode": "manual"}
    if args.identity:
        return np.ones(3), np.zeros(3), {"mode": "identity"}
    if args.relative:
        sample = np.array(data[sample_rows(len(data))], dtype=float)
        sample[~np.isfinite(sample)] = np.nan
        low, center, high = np.nanpercentile(sample, [25, 50, 75], axis=0)
        if not np.all(high > low):
            raise ValueError("Relative mode needs nonzero interquartile range on each channel")
        gain = 1.349 / (high - low)
        print("Relative mode uses unitless deviations. Temperature error metrics do not apply.")
        return gain, -center * gain, {"mode": "relative"}

    for path in (args.calibration_raw, args.calibration_reference):
        if args.input.samefile(path):
            raise ValueError("Use an independent calibration recording, separate from evaluation")
    raw = load_channels(args.calibration_raw)
    ref = load_array(args.calibration_reference)
    if ref.shape not in ((len(raw),), (len(raw), 1)):
        raise ValueError("Provide one synchronized reference temperature per calibration sample")
    rows = sample_rows(len(raw))
    readings = np.asarray(raw[rows], dtype=float)
    target = np.asarray(ref.reshape(-1)[rows], dtype=float)
    fits = []
    for j, channel in enumerate(readings.T, 1):
        fit = fit_channel(channel, target)
        r2 = fit[-1]["temperature_r2"]
        if not np.isfinite(r2) or r2 < 0.1:
            raise ValueError(
                f"Channel {j} calibration rejected (temperature R² {r2:.4g}). "
                "Check sensor response and reference synchronization."
            )
        fits.append(fit)
    gain, offset, counts, diagnostics = zip(*fits)
    return (
        np.array(gain),
        np.array(offset),
        {
            "mode": "fitted",
            "calibration_raw": str(args.calibration_raw.resolve()),
            "calibration_reference": str(args.calibration_reference.resolve()),
            "calibration_rows_sampled": len(rows),
            "calibration_pairs_used": counts,
            "calibration_diagnostics": diagnostics,
        },
    )


def calibrate(args):
    data = load_channels(args.input)
    gain, offset, metadata = coefficients(args, data)
    if not np.isfinite([gain, offset]).all() or np.any(gain == 0):
        raise ValueError("Gains must be finite and nonzero. Offsets must be finite.")
    out = args.output
    sidecar = out.with_suffix(".json")
    if out.suffix != ".npy":
        raise ValueError("Output must be a .npy path")
    if out.exists() or sidecar.exists():
        raise FileExistsError(f"Choose a fresh --output path. {out} or {sidecar} already exists.")
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata.update(
        input=str(args.input.resolve()),
        sample_rate_hz=args.sample_rate_hz,
        gain=gain.tolist(),
        offset=offset.tolist(),
        samples=len(data),
    )
    diagnostics = metadata.get("calibration_diagnostics", ())
    # Write a standard .npy array in chunks without overwriting existing files.
    with out.open("xb") as f:
        np.lib.format.write_array_header_2_0(
            f, {"descr": "<f8", "fortran_order": False, "shape": data.shape}
        )
        for i in range(0, len(data), 100_000):
            chunk = np.asarray(data[i : i + 100_000], dtype=float) * gain + offset
            chunk[~np.isfinite(chunk)] = np.nan
            for j, fit in enumerate(diagnostics):
                low, high = fit["reference_range"]
                tol = 1e-12 * max(abs(low), abs(high))
                outside = (chunk[:, j] < low - tol) | (chunk[:, j] > high + tol)
                fit["extrapolated_samples"] += int(outside.sum())
            chunk.astype("<f8", copy=False).tofile(f)
    with sidecar.open("x", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, allow_nan=False)
    for channel, fit in enumerate(diagnostics, 1):
        low, high = fit["reference_range"]
        print(
            f"Channel {channel} retained calibration range [{low:g}, {high:g}], "
            f"temperature RMSE {fit['temperature_rmse']:.4g}, R² {fit['temperature_r2']:.4g}"
        )
        if fit["temperature_r2"] < 0.9:
            warnings.warn(
                f"Channel {channel} has a weak linear fit (R² < 0.9). "
                "Check synchronization and sensor response."
            )
        if fit["extrapolated_samples"]:
            warnings.warn(
                f"Channel {channel} extrapolates beyond the calibration range "
                f"for {fit['extrapolated_samples']:,} samples."
            )
    print(f"Saved {len(data):,} samples to {out} and {sidecar}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, default=Path("real/input/temp_channels.npy"))
    parser.add_argument(
        "--output", type=Path, default=Path("real/predictions/experimental/calibrated.npy")
    )
    parser.add_argument(
        "--sample-rate-hz",
        type=float,
        default=100.0,
        help="Actual acquisition rate. No resampling is performed.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--identity", action="store_true", help="Already calibrated sensors")
    mode.add_argument(
        "--relative", action="store_true", help="Unitless exploration using median and IQR"
    )
    mode.add_argument(
        "--gain", nargs=3, type=float, help="For each channel, output = gain * raw + offset"
    )
    mode.add_argument("--calibration-raw", type=Path, help="Independent raw calibration channels")
    parser.add_argument("--offset", nargs=3, type=float)
    parser.add_argument(
        "--calibration-reference", type=Path, help="Synchronized calibration reference .npy"
    )
    args = parser.parse_args()
    if (args.gain is None) != (args.offset is None):
        parser.error("--gain and --offset must be supplied together")
    if (args.calibration_raw is None) != (args.calibration_reference is None):
        parser.error("--calibration-raw and --calibration-reference must be supplied together")
    if not np.isfinite(args.sample_rate_hz) or args.sample_rate_hz <= 0:
        parser.error("--sample-rate-hz must be positive and finite")
    try:
        calibrate(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
