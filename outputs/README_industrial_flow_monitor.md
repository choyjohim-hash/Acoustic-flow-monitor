# Controlled Tubing/Pump Acoustic Flow Monitoring

This is an extension of the tap-opening acoustic monitoring project. The core
feature extraction method is reused, but the experiment is reframed around a
controlled pump-and-tubing rig that better resembles an industrial fluid-flow
process.

## Concept

```text
Pump/tubing test rig
        |
Known operating condition
        |
Audio or vibration recording
        |
Preprocessing and filtering
        |
Acoustic feature extraction
        |
Regression or classification model
        |
Predicted flow rate, pump setting, valve setting, or condition
```

## Suggested Test Rig

```text
Reservoir -> Pump -> Tubing -> Valve/restriction -> Flow meter -> Return
```

Useful measurements to record:

- Measured flow rate in L/min.
- Pump speed percentage.
- Valve opening percentage.
- Tube diameter and material.
- Microphone or accelerometer location.
- Condition label, such as normal, restricted, bubbly, leaking, or cavitating.

## Metadata Format

Use a CSV file instead of folder names:

```csv
audio_path,flow_rate_lpm,pump_speed_percent,valve_open_percent,condition
normal/run_001.wav,1.25,40,100,normal
restricted/run_002.wav,0.72,40,50,restricted
bubbly/run_003.wav,1.05,60,100,bubbly
```

This is more flexible than the tap folder structure because one recording can
have several labels.

## Training Examples

Predict measured flow rate:

```powershell
py -3 industrial_flow_monitor.py train --metadata "Data\Pump Loop\metadata.csv" --audio-root "Data\Pump Loop" --target flow_rate_lpm --model flow_rate_model.joblib
```

Predict multiple numeric operating variables:

```powershell
py -3 industrial_flow_monitor.py train --metadata "Data\Pump Loop\metadata.csv" --audio-root "Data\Pump Loop" --target flow_rate_lpm,pump_speed_percent,valve_open_percent --model pump_regression_model.joblib
```

Classify operating condition:

```powershell
py -3 industrial_flow_monitor.py train --metadata "Data\Pump Loop\metadata.csv" --audio-root "Data\Pump Loop" --target condition --model condition_model.joblib
```

## Prediction

```powershell
py -3 industrial_flow_monitor.py predict --model flow_rate_model.joblib --audio "new_run.wav"
```

## Visualization

```powershell
py -3 industrial_flow_monitor.py visualize --audio "new_run.wav" --show
```

The graph output includes waveform, spectrogram, Welch power spectrum, and MFCC
features.

## How This References the Tap Code

The new script keeps the same signal-processing foundation:

- `librosa` loading and MFCC extraction.
- `scipy.signal` bandpass filtering, Welch PSD, and Hilbert envelope.
- Short overlapping audio windows.
- Random Forest models.
- Saved `.joblib` model packages.

The main change is the labelling system. The tap model used folder names such as
`open_25`. The pump/tubing model uses a metadata CSV so that measured flow rate,
pump speed, valve position, and condition labels can all be stored together.
