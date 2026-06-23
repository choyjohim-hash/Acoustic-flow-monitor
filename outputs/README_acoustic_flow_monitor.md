# Acoustic Monitoring of Fluid Flow Systems

This is a Python signal-processing and machine-learning starter project for
estimating how open a water tap is from recorded sound.

The script uses:

- `librosa` for audio loading, MFCCs, spectral descriptors, RMS energy, and zero-crossing rate
- `scipy.signal` for bandpass filtering, Welch power spectral density, and amplitude envelope features
- `scikit-learn` for a regression model that predicts tap opening from `0%` to `100%`

## Files

- `acoustic_flow_monitor.py` - train and predict from the command line
- `requirements.txt` - Python dependencies

## Dataset Layout

Record several examples at each tap setting. Use folder names that encode the
opening percentage:

```text
data/tap_audio/
  closed/
    closed_001.wav
    closed_002.wav
  open_25/
    open25_001.wav
  open_50/
    open50_001.wav
  open_75/
    open75_001.wav
  open_100/
    open100_001.wav
```

Good recordings should include normal background variation, different distances
from the tap, and multiple sessions. This helps the model learn tap flow rather
than one exact recording condition.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Check Before You Have Recordings

You can run the file before any `.wav` files exist:

```bash
python acoustic_flow_monitor.py
```

This performs a readiness check and exits successfully, so VS Code should show a
green tick. Once labelled recordings are present, pressing VS Code's Run
triangle automatically trains the model and saves `tap_flow_model.joblib` beside
the Python script.

## Train

```bash
python acoustic_flow_monitor.py train --data data/tap_audio --model tap_flow_model.joblib
```

The script prints test metrics and saves the trained model. The target is a
continuous opening ratio, so `open_25` is learned as `25%`, `open_50` as `50%`,
and so on.

If no recordings are found, the script now prints what folder structure is
needed and exits normally instead of appearing to hang or crash.

## Predict

```bash
python acoustic_flow_monitor.py predict --model tap_flow_model.joblib --audio recordings/new_tap.wav
```

Example output:

```json
{
  "audio": "recordings/new_tap.wav",
  "estimated_opening_percent": 47.83,
  "state": "open",
  "window_predictions_percent": [45.2, 48.4, 49.9]
}
```

## Explain a Prediction Locally

The optional `explain` command uses a lightweight rule-based explanation module.
It does not require OpenAI credits, internet access, or a downloaded language
model. It now returns interpretation, insights, and practical recommendations.

```bash
py -3 acoustic_flow_monitor_updated.py explain --model tap_flow_model.joblib --audio "recordings/new_tap.wav"
```

The explanation uses:

- estimated tap opening percentage
- window-level predictions
- selected median acoustic features such as RMS energy, spectral centroid,
  Welch peak frequency, spectral entropy, and band-power ratios

The output is useful for reports and discussion, but it should not be treated as
a separate physical flow-rate measurement.

Example output sections:

```json
{
  "rule_based_explanation": [
    "The tap is predicted to be partially open.",
    "RMS energy is moderate..."
  ],
  "insights": [
    "The model indicates a mid-range opening where broadband water-flow sound is expected."
  ],
  "recommendations": [
    "Compare this recording with nearby classes such as 25%, 50%, and 75% using the spectrogram view.",
    "For stronger validation, test on recordings from a different day or microphone position."
  ]
}
```

## Create Acoustic Graphs

Create a PNG containing the waveform, spectrogram, Welch power spectrum, and
MFCC features:

```bash
py -3 acoustic_flow_monitor.py visualize --audio "Test_recording.m4a"
```

The image is saved beside the recording as
`Test_recording_acoustic_analysis.png`. To choose a location:

```bash
py -3 acoustic_flow_monitor.py visualize --audio "Test_recording.m4a" --output "graphs\test_analysis.png"
```

Add `--show` to open the graph window as well:

```bash
py -3 acoustic_flow_monitor.py visualize --audio "Test_recording.m4a" --show
```

## Open a Recording in Sonic Visualiser

After installing Sonic Visualiser, the Python script can launch it with a
recording:

```bash
py -3 acoustic_flow_monitor.py sonic --audio "Test_recording.m4a"
```

If Sonic Visualiser is not found automatically, provide its executable:

```bash
py -3 acoustic_flow_monitor.py sonic --audio "Test_recording.m4a" --exe "C:\Program Files\Sonic Visualiser\Sonic Visualiser.exe"
```

Inside Sonic Visualiser, use **Layer > Add Spectrogram**. Sonic Visualiser is
used for interactive inspection; Python still extracts the features and makes
the tap-opening prediction.

## Practical Notes

- Keep the microphone position reasonably consistent at first.
- Capture at least 20 to 50 recordings per opening level if possible.
- Add examples of noise-only conditions if the deployment environment is noisy.
- If you only need discrete classes, round the predicted percentage to the
  nearest known opening level.
- For real deployment, retrain with data from the exact sink, pipe, room, and
  microphone you plan to use.





  ______________________________________________________________________________________________________________________________
  Points to include:
  For a student ML project, the README doesn't need to be fancy. It needs to answer:

What is this?

Why did you build it?

How does it work?

What were the results?

A structure like this would work well:

1. Project Overview

A short paragraph.

This project investigates whether the opening percentage of a water tap can be estimated from audio recordings alone. Audio samples were collected at different tap openings and used to train a machine learning model to predict tap position from acoustic features.

2. Motivation

Why the project exists.

Traditional flow monitoring often requires dedicated sensors. This project explores whether a low-cost acoustic sensing approach could provide an alternative method for estimating tap state.

(You don't need to claim it's revolutionary.)

3. Methodology

A simple pipeline diagram is nice.

Audio Recording
      ↓
Preprocessing
      ↓
Feature Extraction (librosa)
      ↓
Feature Vector
      ↓
Random Forest Regressor
      ↓
Predicted Tap Opening %

Then explain each step briefly.

Data Collection
Recording device used
Distance from tap
Number of recordings
Opening percentages tested

Example:

Recordings were collected at 0%, 10%, 20% ... 100% tap opening under consistent environmental conditions.

Feature Extraction

Mention things like:

MFCCs
Spectral centroid
Spectral bandwidth
RMS energy
Zero-crossing rate

(if you're using them)

Model

Explain why you chose Random Forest.

Random Forest was selected because it can model non-linear relationships and requires relatively little feature scaling.

4. Results

This is the section recruiters often jump to.

Include:

MAE (Mean Absolute Error)
RMSE
R² score

Example:

The final model achieved an MAE of X% tap opening and an R² score of Y on the test dataset.

Graphs help a lot:

Predicted vs Actual
Feature importance
Error distribution
5. Limitations

This section makes you sound more mature as an engineer.

Example:

Limitations include background noise sensitivity, limited dataset size, and potential variation between different taps and recording devices.

6. Future Work

Very important.

Ideas:

Deep learning models
CNNs on spectrograms
Different taps
Different microphones
Direct flow-rate prediction
Real-time monitoring
7. Installation

Keep it simple.

pip install -r requirements.txt
8. Usage

Example:

python train.py
python predict.py sample.wav
9. Repository Structure
project/
│
├── data/
├── notebooks/
├── models/
├── src/
├── train.py
├── predict.py
└── README.md

For internship purposes, the most important sections are honestly:

Project Overview
Methodology
Results
Future Work
