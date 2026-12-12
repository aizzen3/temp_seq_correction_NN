"""Run the trained synthetic-data model on a real three-channel recording.

Run from the repository root with: python real/test_real.py
No training, downsampling, or reference-temperature error calculation is done.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parent
sys.path.insert(0, str(PROJECT_ROOT))
# Importing the guarded training script registers its custom loss but does not train.
from training_model import spikes_to_nan, trace_features

DATA_FILE = BASE / 'input' / 'temp_channels.npy'
ARTIFACTS = PROJECT_ROOT / 'synthetic' / 'artifacts'
SAMPLE_RATE_HZ = 100.0
# Columns in real data, in the order corresponding to the three training sensors.
CHANNEL_ORDER = (0, 1, 2)
WINDOW_STRIDE = 100  # Must be <= the saved n_points; overlapping predictions averaged.
WINDOW_BATCH_SIZE = 16
PREDICTION_BATCH_SIZE = 64
PLOT_MAX_POINTS = 20000  # Display thinning only; prediction uses every input sample.


def load_channels(path):
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if data.ndim != 2 or data.dtype.kind not in 'fiu':
        raise ValueError('Expected a numeric 2D .npy array: (samples,3) or (3,samples).')
    if data.shape[1] == 3:
        return data
    if data.shape[0] == 3:
        return data.T
    raise ValueError(f'Expected exactly three sensor channels; received {data.shape}.')


def window_starts(length, width, stride):
    if length < width:
        raise ValueError(f'Need at least {width} samples, received {length}.')
    if not 1 <= stride <= width:
        raise ValueError('WINDOW_STRIDE must be between 1 and the saved n_points.')
    starts = list(range(0, length - width + 1, stride))
    if starts[-1] != length - width:
        starts.append(length - width)
    return starts


def predict_windows(model, x, cfg):
    if cfg['output_mode'] == 'sequence':
        result = model.predict(x, batch_size=PREDICTION_BATCH_SIZE, verbose=0)
    else:
        # Match the training point-target extraction, including relative position.
        n, width = x.shape[1], int(cfg['point_window'])
        features = tf.convert_to_tensor(x, dtype=tf.float32)
        def extract(index):
            trace_id, target = index // n, index % n
            start = tf.clip_by_value(target - width // 2, 0, n - width)
            indices = tf.range(start, start + width)
            selected = tf.gather(features[trace_id], indices)
            relative = tf.cast(indices - target, tf.float32)[:, None] / float(width)
            return tf.concat([selected, relative], axis=-1)
        ds = tf.data.Dataset.range(len(x) * n, output_type=tf.int32)
        ds = ds.map(extract).batch(PREDICTION_BATCH_SIZE).prefetch(1)
        result = model.predict(ds, verbose=0)
    result = np.asarray(result).reshape(len(x), x.shape[1])
    if not np.isfinite(result).all():
        raise ValueError('Model returned nonfinite predictions. Check input units and preprocessing.')
    return result


def save_plot(raw, predictions, out, start, end, name):
    step = max(1, int(np.ceil((end - start) / PLOT_MAX_POINTS)))
    indices = np.arange(start, end, step)
    if indices[-1] != end - 1:
        indices = np.append(indices, end - 1)
    fig, ax = plt.subplots(figsize=(14, 5))
    for j, col in enumerate(CHANNEL_ORDER):
        ax.plot(indices / SAMPLE_RATE_HZ, raw[indices, col], alpha=.5,
                linewidth=.7, label=f'Raw channel {col} (input {j + 1})')
    ax.plot(indices / SAMPLE_RATE_HZ, predictions[indices], color='black',
            linewidth=1.1, label='Model temperature estimate')
    ax.set(xlabel='Elapsed time (seconds)', ylabel='Temperature (input/target units)',
           title='Real-data inference — no reference temperature supplied')
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / name, dpi=180)
    plt.close(fig)


def main():
    if SAMPLE_RATE_HZ <= 0 or sorted(CHANNEL_ORDER) != [0, 1, 2]:
        raise ValueError('Set a positive sampling rate and a permutation of channels 0,1,2.')
    if min(WINDOW_BATCH_SIZE, PREDICTION_BATCH_SIZE, PLOT_MAX_POINTS) < 1:
        raise ValueError('Batch and plotting sizes must be positive.')
    cfg = json.loads((ARTIFACTS / 'run_summary.json').read_text())
    with np.load(ARTIFACTS / 'preprocessing_parameters.npz', allow_pickle=False) as z:
        prep = {key: z[key] for key in z.files}
    mode, n = cfg['output_mode'], int(cfg['n_points'])
    if mode not in ('sequence', 'point') or int(cfg['feature_count']) != 19:
        raise ValueError('This script requires the supplied 19-feature SATIS v3 artifacts.')
    if mode == 'point' and not 1 <= int(cfg['point_window']) <= n:
        raise ValueError('Invalid saved point_window.')
    mean = np.asarray(prep['sensor_mean']).reshape(3)
    std = np.asarray(prep['sensor_std']).reshape(3)
    y_mean, y_std = float(prep['y_mean']), float(prep['y_std'])
    if (not np.isfinite(np.r_[mean, std, y_mean, y_std]).all()
            or (std <= 0).any() or y_std <= 0):
        raise ValueError('Invalid saved normalization parameters.')
    selected = cfg['selected_on_validation']
    seeds = cfg['model_seeds']
    if selected == 'ensemble':
        chosen = seeds
    elif selected in [f'seed_{seed}' for seed in seeds]:
        chosen = [seed for seed in seeds if selected == f'seed_{seed}']
    else:
        raise ValueError(f'Unknown validation selection: {selected}')
    if not chosen:
        raise ValueError('No saved model seeds selected.')
    models = []
    for seed in chosen:
        path = ARTIFACTS / f'model_seed_{seed}.keras'
        model = tf.keras.models.load_model(path, compile=False)
        expected = (n, 19) if mode == 'sequence' else (int(cfg['point_window']), 20)
        expected_output = (n, 1) if mode == 'sequence' else (1,)
        if tuple(model.input_shape[1:]) != expected or tuple(model.output_shape[1:]) != expected_output:
            raise ValueError(f'Model shape does not match saved configuration: {path}')
        models.append(model)

    raw = load_channels(DATA_FILE)
    total = len(raw)
    starts = window_starts(total, n, WINDOW_STRIDE)
    out = BASE / 'predictions' / ('real_temperature_predictions_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    # Disk-backed accumulation keeps memory bounded for multi-hour recordings.
    prediction_path = out / 'predicted_temperature.npy'
    estimate = np.lib.format.open_memmap(prediction_path, mode='w+', dtype='float64', shape=(total,))
    counts = np.lib.format.open_memmap(out / 'overlap_counts.npy', mode='w+', dtype='uint32', shape=(total,))
    estimate[:] = 0
    counts[:] = 0
    invalid_counts = np.zeros(3, dtype=np.int64)
    for start in range(0, total, 100000):
        block = np.asarray(raw[start:start + 100000])[:, CHANNEL_ORDER]
        invalid_counts += (~np.isfinite(block)).sum(axis=0)
    print(f'Loaded {total:,} samples at {SAMPLE_RATE_HZ:g} Hz; no downsampling.', flush=True)
    print(f'{len(starts):,} overlapping windows of {n} samples; selection: {selected}', flush=True)
    for batch_start in range(0, len(starts), WINDOW_BATCH_SIZE):
        batch_starts = starts[batch_start:batch_start + WINDOW_BATCH_SIZE]
        features = []
        for start in batch_starts:
            trace = np.asarray(raw[start:start + n], dtype=np.float32)[:, CHANNEL_ORDER].copy()
            trace[~np.isfinite(trace)] = np.nan
            cleaned = spikes_to_nan(trace, threshold=float(cfg['spike_threshold']))
            features.append(trace_features(cleaned, mean, std))
        x = np.asarray(features, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite model features; verify saved preprocessing and raw units.')
        combined = np.zeros((len(x), n), dtype=np.float64)
        for model in models:
            combined += predict_windows(model, x, cfg) / len(models)
        combined = combined * y_std + y_mean
        for start, prediction in zip(batch_starts, combined):
            estimate[start:start + n] += prediction
            counts[start:start + n] += 1
        if batch_start % (WINDOW_BATCH_SIZE * 25) == 0:
            print(f'Processed {min(batch_start + len(x), len(starts)):,}/{len(starts):,} windows', flush=True)

    csv_path = out / 'predictions.csv'
    for start in range(0, total, 100000):
        end = min(start + 100000, total)
        if np.any(counts[start:end] == 0):
            raise RuntimeError('Internal error: uncovered samples.')
        estimate[start:end] /= counts[start:end]
        frame = pd.DataFrame({
            'sample_index': np.arange(start, end),
            'elapsed_seconds': np.arange(start, end) / SAMPLE_RATE_HZ,
            'predicted_temperature': estimate[start:end],
            'overlap_count': counts[start:end],
        })
        frame.to_csv(csv_path, mode='w' if start == 0 else 'a', header=start == 0, index=False)
    estimate.flush()
    counts.flush()
    save_plot(raw, estimate, out, 0, total, 'overview.png')
    zoom_length = min(total, max(n, int(10 * SAMPLE_RATE_HZ)))
    for label, start in [('start', 0), ('middle', (total - zoom_length) // 2),
                         ('end', total - zoom_length)]:
        save_plot(raw, estimate, out, start, start + zoom_length, f'zoom_{label}.png')
    summary = {
        'input_file': str(DATA_FILE), 'artifacts': str(ARTIFACTS),
        'samples': total, 'sample_rate_hz': SAMPLE_RATE_HZ,
        'elapsed_duration_seconds': (total - 1) / SAMPLE_RATE_HZ,
        'channel_order': CHANNEL_ORDER, 'nonfinite_samples_by_input': invalid_counts.tolist(),
        'selected_on_validation': selected, 'model_seeds_used': chosen,
        'output_mode': mode, 'window_samples': n, 'stride_samples': WINDOW_STRIDE,
        'window_count': len(starts), 'downsampling': False,
        'overlap_combination': 'arithmetic mean',
        'normalization': 'unchanged saved training parameters',
        'window_preprocessing': 'training features; anchors and normalized time reset per window',
        'reference_temperature_available': False,
        'note': 'Inference on real data is not a validation of accuracy. Sampling rate, units, '
                'calibration and sensor dynamics can differ from the synthetic training distribution.'
    }
    (out / 'inference_summary.json').write_text(json.dumps(summary, indent=2))
    print(f'Finished. Every sample has a prediction. Results: {out}', flush=True)
    print('No MAE/RMSE calculated: no independent true-temperature reference was supplied.')


if __name__ == '__main__':
    main()
