# Temperature sequence reconstruction

This project uses a neural network to estimate a hidden temperature signal from
three sensor channels.

The model is trained on simulated sensor data and then applied to real sensor
recordings. The model uses sensor attention, Conv1D layers, and a bidirectional
LSTM.

## Current status

This project is still in development.

The model works on the current synthetic data. It has also been run on real
data, but the real sensors use a different numeric scale from the synthetic
training data. Real-data calibration is therefore still needed.

Future work may involve either:

- calibrating and converting the real sensor values before inference; or
- modifying the training data/model so it works reliably across different
  sensor ranges, units, and calibrations.

Real-data accuracy cannot be confirmed until an independent true-temperature
reference is available.

## Repository layout

```text
training_model.py       Shared model-training script
sensor_simulator.py     Generates synthetic temperature and sensor data

synthetic/
  test_synthetic.py     Tests the saved model on new synthetic data
  artifacts/             Trained models and preprocessing parameters
  evaluation/            Synthetic test results and plots

real/
  test_real.py          Applies the trained model to real sensor data
  input/                 Real .npy sensor recordings
  predictions/           Real-data prediction outputs and plots
  qc_*.log              Cluster execution logs
```

The same trained models in `synthetic/artifacts/` are used for real-data
inference. The real workflow does not retrain the model.

## 1. Install dependencies

This project uses Python 3.13 and the dependencies in `pyproject.toml`.

With `uv`:

```bash
uv sync
```

## 2. Train the model

The existing trained model is already stored in:

```text
synthetic/artifacts/
```

Only retrain if you intentionally change the simulator, preprocessing, model,
or training settings.

To train again:

```bash
python training_model.py
```

Training creates four models with different random seeds. Their ensemble is
used for prediction.

## 3. Test on synthetic data

The synthetic test creates new traces that were not used during training.

```bash
python synthetic/test_synthetic.py --n-traces 1000 --seed 100000
```

Results are saved to:

```text
synthetic/evaluation/latest_synthetic_metrics.json
```

The saved v3 ensemble previously achieved approximately:

```text
MAE:  0.398
RMSE: 0.541
```

These numbers describe performance on simulated data only.

## 4. Test on real data

Place a real recording with exactly three sensor channels at:

```text
real/input/temp_channels.npy
```

Accepted array shapes are:

```text
(number_of_samples, 3)
(3, number_of_samples)
```

Run the real-data inference script:

```bash
python real/test_real.py
```

The script:

1. loads the four trained models;
2. processes the real recording in overlapping windows;
3. averages the model predictions;
4. combines overlapping predictions; and
5. saves one temperature estimate for every input sample.

Results are written under:

```text
real/predictions/
```

Important settings in `real/test_real.py` include:

- input file path;
- sample rate;
- channel order;
- window size and stride.

These settings must match the real recording. Do not independently normalize
the real data unless the conversion matches the units used during training.

## Real-data limitation

The current model was trained using synthetic sensor values near zero with a
standard deviation of roughly 2–3. The current real recordings contain values
around 25,000–45,000. This difference is large enough to put the real data
outside the model's training distribution.

Before trusting real predictions, the real data must be calibrated into the
training units, or the training data/model must be redesigned to support the
real sensor ranges.

Without an independent real temperature measurement, the real predictions can
only be inspected qualitatively. Real MAE and RMSE cannot be calculated.

## Cluster execution

[`run_temp_seq_nn.sh`](run_temp_seq_nn.sh) is a Slurm script for running real
inference on the cluster. Adjust the working directory and requested resources
for your system before submitting it.
