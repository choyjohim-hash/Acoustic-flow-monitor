# Acoustic Monitoring of Water-Tap Opening

## 1. Project Overview

This project investigates whether the opening percentage of a water tap can be
estimated from audio recordings alone. Recordings captured at several tap
openings are converted into acoustic feature vectors and used to train a machine
learning regression model. Once trained, the model predicts tap opening from a
new recording without using its filename or folder label.

The project combines Python signal processing, acoustic feature extraction,
machine learning, and visual analysis.

## 2. Motivation

Traditional flow monitoring often requires a dedicated flow meter, pressure
sensor, or modification to the pipework. This project explores whether a
microphone and signal-processing software could provide a lower-cost,
non-contact method for estimating tap state.

The objective is exploratory rather than production-ready: determine whether
water-flow sounds contain enough repeatable information to distinguish closed,
partially open, and fully open conditions.

## 3. Methodology

### Processing Pipeline

```text
Labelled audio recording
          |
          v
Resampling, normalization and bandpass filtering
          |
          v
Two-second overlapping audio windows
          |
          v
Feature extraction with librosa and scipy.signal
          |
          v
Fixed-size acoustic feature vector
          |
          v
Random Forest Regressor
          |
          v
Predicted tap opening percentage
```

### Data Collection

The current dataset uses these labelled opening levels:

| Tap opening | Recordings currently present |
|---|---:|
| Closed / 0% | 30 |
| 25% | 30 |
| 50% | 30 |
| 75% | 33 |
| 100% | 30 |
| **Total** | **153** |

The recording device, microphone-to-tap distance, recording duration, room
conditions, and water-pressure conditions should be documented here before the
project is presented as a completed experiment. These details affect whether
another person can reproduce the results.

Recordings are stored in folders whose names provide the training labels:

```text
Data/
`-- Tap Audio/
    |-- closed/
    |-- open_25/
    |-- open_50/
    |-- open_75/
    `-- open_100/
```

Folder percentages are used only during training. Prediction uses acoustic
features extracted from the new sound.

### Preprocessing

Each recording is:

1. Loaded as mono audio and resampled to 22,050 Hz.
2. Normalized to reduce sensitivity to recording level.
3. Bandpass-filtered using `scipy.signal` to reduce low-frequency rumble and
   frequencies above the useful analysis range.
4. Split into two-second windows with a one-second hop.

Windowing increases the number of training samples and allows predictions to be
made across different parts of a recording. All windows from one original file
remain together during the train/test split to reduce data leakage.

### Feature Extraction

The model does not use raw waveform samples directly. It uses a fixed-size
feature vector containing:

- **MFCCs:** compact descriptors of sound timbre and spectral shape.
- **RMS energy:** short-term acoustic energy or loudness.
- **Zero-crossing rate:** how frequently the waveform changes sign.
- **Spectral centroid:** the perceived brightness of the sound.
- **Spectral bandwidth:** the spread of energy around the centroid.
- **Spectral roll-off:** the frequency below which most spectral energy occurs.
- **Spectral flatness and contrast:** tonal/noise-like properties and spectral
  differences.
- **Welch power spectral density:** estimated power across frequency bands.
- **Spectral entropy:** how evenly power is distributed across frequencies.
- **Hilbert amplitude envelope:** changes in signal strength over time.

MFCCs were selected because they preserve useful frequency-pattern information
using far fewer values than a complete spectrogram or raw waveform. This is
appropriate for a relatively small environmental-audio dataset.

### Model

The target is a continuous value between `0.0` and `1.0`, so the project uses
regression rather than classification. This allows predictions such as `43%`
instead of restricting output to the five recorded classes.

`RandomForestRegressor` was selected because it:

- Models nonlinear relationships between acoustic features and tap opening.
- Works well with modest tabular datasets.
- Is relatively tolerant of noisy measurements.
- Requires less data and computation than a spectrogram-based neural network.
- Does not require GPU training.

`StandardScaler` is retained in the pipeline to keep feature ranges comparable
and support later comparison with scale-sensitive models such as SVR or linear
regression. Random Forest itself is not strongly dependent on feature scaling.

## 4. Results

A trained model has been produced and saved as:

```text
tap_flow_model.joblib
```

The training script reports error both as a 0-to-1 ratio and as percentage
points of tap opening. For example, a ratio of `0.0004724409448818899` is
equivalent to `0.04724409448818899` percentage points.

| Evaluation metric | Final value |
|---|---:|
| Mean Absolute Error (MAE) | 0.000472 ratio, approximately 0.0472 percentage points |
| Root Mean Squared Error (RMSE) | 0.003986 ratio, approximately 0.3986 percentage points |
| R-squared score | 0.999865952746726 |

MAE should usually be reported as percentage points of tap opening. For example,
an MAE of `0.0472` means the prediction differs from the labelled opening by
about 0.0472 percentage points on average.

Before presenting final results, validate the model on a separate recording
session and record:

- Predicted versus actual opening plot.
- Feature-importance plot.
- Prediction-error distribution.
- MAE, RMSE, and R-squared from a held-out test set.

These results are very strong and should be treated as preliminary until they
are checked on recordings made in a different session, ideally with the same tap
and also with at least one different microphone position.

## 5. Limitations

- The dataset is now approximately balanced, but still relatively small for
  real-world acoustic generalisation.
- Only one tap/environment may be represented.
- Background speech, appliance noise, and microphone movement may affect
  predictions.
- Changes in microphone type, distance, room acoustics, and water pressure may
  reduce accuracy.
- Folder labels represent approximate tap-handle positions, not measured flow
  rate.
- Intermediate regression values are estimates learned from a limited number of
  discrete opening levels.
- Overlapping windows increase sample count but do not replace genuinely
  independent recordings.

## 6. Future Work

- Balance the dataset, especially the fully open condition.
- Record different taps, rooms, microphones, and water-pressure conditions.
- Add RMSE, predicted-versus-actual, feature-importance, and error-distribution
  outputs to the evaluation pipeline.
- Compare Random Forest with SVR, gradient boosting, and linear regression.
- Train a CNN using mel-spectrogram images after collecting a larger dataset.
- Predict measured flow rate in litres per minute instead of handle position.
- Add real-time microphone monitoring and rolling predictions.
- Investigate anomaly detection for leaks, cavitation, or abnormal flow.

## 7. Installation

From the folder containing the project files:

```powershell
py -3 -m pip install -r requirements.txt
```

The main dependencies are `librosa`, `scipy`, `numpy`, `scikit-learn`,
`matplotlib`, and `joblib`.

## 8. Usage

### Readiness Check and Automatic Training

```powershell
py -3 acoustic_flow_monitor_updated.py
```

If recordings are available, the script starts training automatically.
Otherwise, it reports which folders or dependencies are missing.

### Explicit Training

```powershell
py -3 acoustic_flow_monitor_updated.py train --data "Data\Tap Audio" --model tap_flow_model.joblib
```

### Predict a New Recording

```powershell
py -3 acoustic_flow_monitor_updated.py predict --model tap_flow_model.joblib --audio "Test_recording.m4a"
```

Example output format:

```json
{
  "audio": "Test_recording.m4a",
  "estimated_opening_percent": 47.83,
  "state": "open",
  "window_predictions_percent": [45.2, 48.4, 49.9]
}
```

### Generate Acoustic Graphs

```powershell
py -3 acoustic_flow_monitor_updated.py visualize --audio "Test_recording.m4a" --show
```

This generates:

- Waveform.
- Log-frequency spectrogram.
- Welch power spectral density.
- MFCC visualization.

## 9. Repository Structure

```text
outputs/
|-- Data/
|   `-- Tap Audio/
|       |-- closed/
|       |-- open_25/
|       |-- open_50/
|       |-- open_75/
|       `-- open_100/
|-- acoustic_flow_monitor.py
|-- acoustic_flow_monitor_updated.py
|-- README_acoustic_flow_monitor.md
|-- requirements.txt
|-- tap_flow_model.joblib
`-- test recordings and generated graphs
```

## Disclaimer

This is an educational and exploratory engineering project. It is not a
calibrated flow meter or a production safety-monitoring system.


