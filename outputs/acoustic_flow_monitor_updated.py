"""
Acoustic monitoring of fluid flow systems from tap audio.

This script trains an ML model that estimates how open a tap is from sound.
It uses librosa for audio descriptors, scipy.signal for filtering and spectral
analysis, and scikit-learn for the machine learning pipeline.

Example dataset layout:

    data/tap_audio/
        closed/
            sample_001.wav
        open_25/
            sample_001.wav
        open_50/
            sample_001.wav
        open_75/
            sample_001.wav
        open_100/
            sample_001.wav

Train:
    python acoustic_flow_monitor.py train --data data/tap_audio --model tap_model.joblib

Predict:
    python acoustic_flow_monitor.py predict --model tap_model.joblib --audio new_recording.wav

Run a no-data readiness check:
    python acoustic_flow_monitor.py

Why these methods are used:

    librosa / MFCC:
        MFCCs provide a compact description of sound timbre and spectral shape.
        Different tap openings produce different turbulence and frequency
        patterns. MFCCs capture more information than loudness alone while
        requiring much less training data than a CNN using spectrogram images.

    scipy.signal:
        Provides tested implementations of Butterworth filtering, Welch power
        spectral density, and the Hilbert amplitude envelope. These operations
        remove irrelevant frequencies and describe where acoustic energy occurs.

    RandomForestRegressor:
        Tap opening is treated as a continuous value from 0.0 to 1.0. Random
        Forest can learn nonlinear relationships between acoustic features and
        opening size, works well with modest datasets, and does not require a
        GPU. Linear regression may be too simple, while neural networks normally
        require substantially more recordings.

    StandardScaler:
        Features have very different units and ranges, such as MFCC values,
        power ratios, and frequencies in hertz. Scaling keeps the pipeline
        suitable for comparison with other models, although Random Forest itself
        is not strongly affected by feature scale.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

# =============================================================================
# OPTIONAL THIRD-PARTY DEPENDENCIES
# =============================================================================
# Imports are wrapped so that running the script with no command can still
# report missing packages instead of immediately crashing.
try:
    import joblib
    import librosa
    import librosa.display
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import signal
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError as exc:
    DEPENDENCY_ERROR = exc
else:
    DEPENDENCY_ERROR = None


SUPPORTED_AUDIO = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"}
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = 'C:/Users/jhc125/Documents/Codex/2026-06-11/please-write-a-code-for-acoustic/outputs/Data/Tap Audio'
DEFAULT_MODEL_PATH = SCRIPT_DIR / "tap_flow_model.joblib"


# =============================================================================
# AUDIO CONFIGURATION
# =============================================================================
@dataclass(frozen=True)
class AudioConfig:
    """Settings that must remain consistent during training and prediction."""

    sample_rate: int = 22_050
    window_seconds: float = 2.0
    hop_seconds: float = 1.0
    lowcut_hz: float = 40.0
    highcut_hz: float = 8_000.0
    n_mfcc: int = 20


class DatasetNotReadyError(RuntimeError):
    """Raised when training is requested before labelled recordings exist."""


# =============================================================================
# SIGNAL PROCESSING AND FEATURE EXTRACTION
# =============================================================================
# Hand-designed features are used instead of raw waveform samples. Raw audio is
# very large and sensitive to exact timing, whereas these descriptors summarize
# energy, noisiness, spectral shape, and changes over time.
def bandpass_filter(
    y: np.ndarray,
    sr: int,
    lowcut_hz: float,
    highcut_hz: float,
    order: int = 5,
) -> np.ndarray:
    """Remove very low rumble and extreme high-frequency noise."""
    nyquist = sr / 2.0
    low = max(lowcut_hz / nyquist, 1e-5)
    high = min(highcut_hz / nyquist, 0.999)
    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, y)


def spectral_entropy(power_spectrum: np.ndarray) -> float:
    """Return normalized Shannon entropy for a power spectrum."""
    power = np.asarray(power_spectrum, dtype=float)
    power = power[power > 0]
    if power.size == 0:
        return 0.0
    probabilities = power / np.sum(power)
    return float(-np.sum(probabilities * np.log2(probabilities)) / np.log2(power.size)) # Shannon Entropy


def summarize(values: np.ndarray, prefix: str) -> dict[str, float]:
    """Reduce a changing feature to mean, spread, minimum, and maximum."""
    values = np.asarray(values, dtype=float).ravel()
    if values.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
        }
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
    }


def extract_features(y: np.ndarray, sr: int, cfg: AudioConfig) -> dict[str, float]:
    """Extract robust acoustic features for flow-state estimation."""
    # Padding prevents errors when a recording is extremely short.
    if y.size < 256:
        y = np.pad(y, (0, 256 - y.size))

    # Normalization reduces sensitivity to microphone gain and recording level.
    y = librosa.util.normalize(y)
    y = bandpass_filter(y, sr, cfg.lowcut_hz, cfg.highcut_hz)

    features: dict[str, float] = {}

    # RMS measures short-term energy; ZCR is often higher for noisy sounds.
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    # MFCCs provide a compact description of timbre and spectral shape. They
    # retain more useful frequency information than RMS alone, but produce far
    # fewer inputs than a complete spectrogram or raw waveform.
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=cfg.n_mfcc)
    if mfcc.shape[1] >= 3:
        delta_width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
        mfcc_delta = librosa.feature.delta(mfcc, width=delta_width)
    else:
        mfcc_delta = np.zeros_like(mfcc)

    # Fixed-size summaries allow recordings of different lengths to be used by
    # the same machine-learning model.
    features.update(summarize(rms, "rms"))
    features.update(summarize(zcr, "zcr"))
    features.update(summarize(centroid, "centroid"))
    features.update(summarize(bandwidth, "bandwidth"))
    features.update(summarize(rolloff, "rolloff"))
    features.update(summarize(flatness, "flatness"))

    for i, row in enumerate(contrast, start=1):
        features.update(summarize(row, f"contrast_{i:02d}"))
    for i, row in enumerate(mfcc, start=1):
        features.update(summarize(row, f"mfcc_{i:02d}"))
    for i, row in enumerate(mfcc_delta, start=1):
        features.update(summarize(row, f"mfcc_delta_{i:02d}"))

    freqs, psd = signal.welch(y, fs=sr, nperseg=min(2048, y.size))
    total_power = float(np.trapezoid(psd, freqs)) + 1e-12
    features["welch_total_power"] = total_power
    features["welch_entropy"] = spectral_entropy(psd)
    features["welch_peak_hz"] = float(freqs[int(np.argmax(psd))])
    
    bands = [
        (40, 200),
        (200, 500),
        (500, 1_000),
        (1_000, 2_000),
        (2_000, 4_000),
        (4_000, min(8_000, sr / 2)),
    ]
    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        band_power = float(np.trapezoid(psd[mask], freqs[mask])) if np.any(mask) else 0.0
        features[f"band_{int(low)}_{int(high)}_ratio"] = band_power / total_power

    # The Hilbert-transform magnitude follows changes in sound amplitude.
    envelope = np.abs(signal.hilbert(y))
    features.update(summarize(envelope, "amplitude_envelope"))
    features["duration_seconds"] = float(y.size / sr)

    return features


# =============================================================================
# AUDIO WINDOWING AND DATASET CREATION
# =============================================================================
def split_into_windows(y: np.ndarray, sr: int, cfg: AudioConfig) -> Iterable[np.ndarray]:
    """Split a long recording into short overlapping analysis segments."""
    window = int(cfg.window_seconds * sr)
    hop = int(cfg.hop_seconds * sr)
    if window <= 0 or hop <= 0:
        raise ValueError("window_seconds and hop_seconds must both be greater than zero.")
    if y.size <= window:
        yield y
        return
    for start in range(0, y.size - window + 1, hop):
        yield y[start : start + window]


def load_audio_windows(path: Path, cfg: AudioConfig) -> list[np.ndarray]:
    y, sr = librosa.load(path, sr=cfg.sample_rate, mono=True)
    return list(split_into_windows(y, sr, cfg))


def print_status(message: str, quiet: bool = False) -> None:
    if not quiet:
        print(message, flush=True)


def label_from_folder(folder_name: str) -> float:
    """Map folder names such as closed, open_25, open_100 to a 0.0-1.0 label."""
    name = folder_name.lower().strip()
    if name in {"closed", "shut", "off", "0", "open_0"}:
        return 0.0

    match = re.search(r"(\d+(?:\.\d+)?)", name)
    if not match:
        raise ValueError(
            f"Cannot infer tap opening from folder '{folder_name}'. "
            "Use names like closed, open_25, open_50, open_100."
        )

    value = float(match.group(1))
    if value > 1.0:
        value /= 100.0
    return float(np.clip(value, 0.0, 1.0))


def collect_dataset(
    data_dir: Path,
    cfg: AudioConfig,
    quiet: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Create feature rows and numeric labels from the folder structure."""
    rows: list[dict[str, float]] = []
    labels: list[float] = []
    sources: list[str] = []

    if not data_dir.exists():
        raise DatasetNotReadyError(
            f"Dataset folder does not exist yet: {data_dir}\n"
            "Create labelled folders such as data/tap_audio/closed and data/tap_audio/open_50."
        )

    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        # The folder name supplies the known answer for supervised learning.
        label = label_from_folder(class_dir.name)
        audio_files = sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in SUPPORTED_AUDIO)
        for audio_path in audio_files:
            print_status(f"Processing {audio_path}", quiet)
            windows = load_audio_windows(audio_path, cfg)
            print_status(f"  extracted {len(windows)} window(s)", quiet)
            for window_audio in windows:
                rows.append(extract_features(window_audio, cfg.sample_rate, cfg))
                labels.append(label)
                sources.append(str(audio_path))

    if not rows:
        raise DatasetNotReadyError(
            f"No audio files found under {data_dir}.\n"
            "Add recordings under folders named closed, open_25, open_50, open_75, open_100, etc."
        )

    # A fixed column order must be reused when processing unseen recordings.
    feature_names = sorted(rows[0])
    x = np.array([[row[name] for name in feature_names] for row in rows], dtype=float)
    y = np.array(labels, dtype=float)
    return x, y, feature_names, sources


# =============================================================================
# MACHINE-LEARNING MODEL AND TRAINING
# =============================================================================
def make_model(random_state: int) -> Pipeline:
    """Build the scaling and Random Forest regression pipeline."""
    return Pipeline(
        steps=[
            # Random Forest does not strictly require scaling, but including it
            # keeps all features comparable and supports fair experiments with
            # scale-sensitive alternatives such as SVR or linear regression.
            ("scale", StandardScaler()),
            (
                "model",
                # Regression predicts intermediate values such as 43% open,
                # whereas a classifier would be limited to known categories.
                # Random Forest handles nonlinear feature relationships, noisy
                # measurements, and relatively small datasets without a GPU.
                RandomForestRegressor(
                    n_estimators=400,
                    min_samples_leaf=2,
                    random_state=random_state,
                    n_jobs=-1,  # Use all available CPU cores.
                ),
            ),
        ]
    )


def readiness_check(args: argparse.Namespace) -> None:
    """Check readiness and automatically train when recordings are available."""
    data_dir = Path(args.data)
    print("Acoustic flow monitor readiness check")
    print(f"Expected dataset folder: {data_dir}")

    if DEPENDENCY_ERROR is None:
        print("Python dependencies: available")
    else:
        print(f"Python dependencies: not installed yet ({DEPENDENCY_ERROR.name})")
        print("Install later with: pip install -r requirements.txt")

    if not data_dir.exists():
        print("Dataset: not created yet")
        print("Next step: create folders like data/tap_audio/closed and data/tap_audio/open_50")
        return

    audio_files = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in SUPPORTED_AUDIO)
    if not audio_files:
        print("Dataset: folder exists, but no audio files are loaded yet")
        print("Status: ready for recordings")
        return

    print(f"Dataset: found {len(audio_files)} audio file(s)")
    if DEPENDENCY_ERROR is not None:
        print("Status: recordings found; install dependencies before training")
        return

    print("Status: starting training automatically...")
    train(
        argparse.Namespace(
            data=str(data_dir),
            model=str(DEFAULT_MODEL_PATH),
            sample_rate=22_050,
            window_seconds=2.0,
            hop_seconds=1.0,
            lowcut_hz=40.0,
            highcut_hz=8_000.0,
            test_size=0.25,
            random_state=42,
            quiet=False,
        )
    )


def train(args: argparse.Namespace) -> None:
    """Extract features, train the model, evaluate it, and save it."""
    cfg = AudioConfig(
        sample_rate=args.sample_rate,
        window_seconds=args.window_seconds,
        hop_seconds=args.hop_seconds,
        lowcut_hz=args.lowcut_hz,
        highcut_hz=args.highcut_hz,
    )

    x, y, feature_names, sources = collect_dataset(Path(args.data), cfg, quiet=args.quiet)
    groups = np.array(sources)
    if len(set(sources)) < 2:
        raise DatasetNotReadyError("At least two audio files are needed so the model can be evaluated.")

    # All windows from one recording stay together. This prevents the model
    # being tested on near-duplicates of windows it already saw in training.
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.random_state)
    train_index, test_index = next(splitter.split(x, y, groups=groups))
    x_train, x_test = x[train_index], x[test_index]
    y_train, y_test = y[train_index], y[test_index]

    print_status("Training model...", args.quiet)
    # Other reasonable choices include SVR and gradient boosting. They may
    # perform well, but usually need more parameter tuning. A CNN could learn
    # directly from spectrograms, but generally needs a much larger dataset.
    model = make_model(args.random_state)
    model.fit(x_train, y_train)
    predictions = np.clip(model.predict(x_test), 0.0, 1.0)

    mae = mean_absolute_error(y_test, predictions)
    rmse = math.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions) if len(np.unique(y_test)) > 1 else math.nan

    # Save the model together with the exact feature order and audio settings.
    package = {
        "model": model,
        "feature_names": feature_names,
        "audio_config": asdict(cfg),
        "metrics": {
            "test_mae_ratio_0_to_1": float(mae),
            "test_mae_percentage_points": float(mae * 100.0),
            "test_rmse_ratio_0_to_1": float(rmse),
            "test_rmse_percentage_points": float(rmse * 100.0),
            "test_r_squared": float(r2) if not math.isnan(r2) else None,
            "num_files": int(len(set(sources))),
            "num_windows": int(x.shape[0]),
            "num_features": int(x.shape[1]),
        },
    }
    joblib.dump(package, args.model)

    print(json.dumps(package["metrics"], indent=2))
    print(f"Saved model to {args.model}")


# =============================================================================
# PREDICTION FROM A NEW RECORDING
# =============================================================================
def features_for_prediction(audio_path: Path, package: dict) -> np.ndarray:
    """Convert unseen sound into the numeric rows expected by the model."""
    cfg = AudioConfig(**package["audio_config"])
    feature_names: list[str] = package["feature_names"]
    windows = load_audio_windows(audio_path, cfg)
    rows = [extract_features(window, cfg.sample_rate, cfg) for window in windows]
    return np.array([[row[name] for name in feature_names] for row in rows], dtype=float)


def predict(args: argparse.Namespace) -> None:
    """Estimate tap opening from audio without reading any folder label."""
    package = joblib.load(args.model) #loads the joblib file
    model: Pipeline = package["model"]
    x = features_for_prediction(Path(args.audio), package)
    window_predictions = np.clip(model.predict(x), 0.0, 1.0)
    # The median is robust against one unusually noisy audio window.
    opening = float(np.median(window_predictions))

    result = {
        "audio": str(args.audio),
        "estimated_opening_percent": round(opening * 100.0, 2),
        "state": "closed" if opening < args.closed_threshold else "open",
        "window_predictions_percent": [round(float(v) * 100.0, 2) for v in window_predictions],
    }
    print(json.dumps(result, indent=2))


# =============================================================================
# LOCAL RULE-BASED EXPLANATION AGENT
# =============================================================================
def summarize_features_for_agent(x: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    """Select compact, human-readable acoustic features for the explanation."""
    median_features = {
        name: float(np.median(x[:, index]))
        for index, name in enumerate(feature_names)
    }
    preferred_names = [
        "rms_mean",
        "zcr_mean",
        "centroid_mean",
        "bandwidth_mean",
        "rolloff_mean",
        "flatness_mean",
        "welch_peak_hz",
        "welch_entropy",
        "welch_total_power",
        "amplitude_envelope_mean",
        "band_40_200_ratio",
        "band_200_500_ratio",
        "band_500_1000_ratio",
        "band_1000_2000_ratio",
        "band_2000_4000_ratio",
        "band_4000_8000_ratio",
    ]
    return {
        name: median_features[name]
        for name in preferred_names
        if name in median_features
    }


def classify_value(value: float, low: float, high: float) -> str:
    """Convert a numeric feature into a simple low/moderate/high description."""
    if value <= low:
        return "low"
    if value >= high:
        return "high"
    return "moderate"


def describe_opening(opening_percent: float) -> str:
    """Describe tap state from the predicted percentage."""
    if opening_percent < 5:
        return "The tap is predicted to be closed or almost closed."
    if opening_percent < 35:
        return "The tap is predicted to be slightly to moderately open."
    if opening_percent < 70:
        return "The tap is predicted to be partially open."
    if opening_percent < 90:
        return "The tap is predicted to be mostly open."
    return "The tap is predicted to be close to fully open."


def generate_rule_based_explanation(
    opening_percent: float,
    feature_summary: dict[str, float],
    window_predictions_percent: list[float],
) -> list[str]:
    """Generate a local explanation without API calls or downloaded models."""
    explanation = [describe_opening(opening_percent)]

    rms = feature_summary.get("rms_mean")
    centroid = feature_summary.get("centroid_mean")
    bandwidth = feature_summary.get("bandwidth_mean")
    entropy = feature_summary.get("welch_entropy")
    peak_hz = feature_summary.get("welch_peak_hz")

    if rms is not None:
        rms_level = classify_value(rms, low=0.015, high=0.08)
        explanation.append(
            f"RMS energy is {rms_level} ({rms:.4f}), which reflects the overall loudness of the flow sound."
        )

    if centroid is not None:
        centroid_level = classify_value(centroid, low=900.0, high=2500.0)
        explanation.append(
            f"The spectral centroid is {centroid_level} ({centroid:.1f} Hz), indicating how bright or high-frequency the sound is."
        )

    if bandwidth is not None:
        bandwidth_level = classify_value(bandwidth, low=1200.0, high=3000.0)
        explanation.append(
            f"Spectral bandwidth is {bandwidth_level} ({bandwidth:.1f} Hz), showing how widely the sound energy is spread across frequencies."
        )

    if entropy is not None:
        entropy_level = classify_value(entropy, low=0.45, high=0.75)
        explanation.append(
            f"Welch spectral entropy is {entropy_level} ({entropy:.3f}), which describes whether frequency energy is concentrated or broadband."
        )

    if peak_hz is not None:
        explanation.append(
            f"The strongest Welch PSD peak occurs near {peak_hz:.1f} Hz."
        )

    low_band = feature_summary.get("band_40_200_ratio", 0.0) + feature_summary.get("band_200_500_ratio", 0.0)
    high_band = (
        feature_summary.get("band_1000_2000_ratio", 0.0)
        + feature_summary.get("band_2000_4000_ratio", 0.0)
        + feature_summary.get("band_4000_8000_ratio", 0.0)
    )
    if low_band or high_band:
        if high_band > low_band:
            explanation.append("More relative power appears in higher frequency bands, which is consistent with broadband water-flow noise.")
        else:
            explanation.append("More relative power appears in lower frequency bands, so the recording may contain rumble, pump noise, or quieter flow.")

    if window_predictions_percent:
        spread = max(window_predictions_percent) - min(window_predictions_percent)
        if spread < 10:
            explanation.append(
                f"Window predictions are consistent across the recording, with a spread of about {spread:.2f} percentage points."
            )
        else:
            explanation.append(
                f"Window predictions vary by about {spread:.2f} percentage points, so the recording may contain changing flow or background noise."
            )

    explanation.append(
        "This is a rule-based explanation of the trained model output, not a direct physical flow-rate measurement."
    )
    return explanation


def generate_insights_and_recommendations(
    opening_percent: float,
    feature_summary: dict[str, float],
    window_predictions_percent: list[float],
) -> dict[str, list[str]]:
    """Turn feature patterns into practical insights and next actions."""
    insights: list[str] = []
    recommendations: list[str] = []

    rms = feature_summary.get("rms_mean", 0.0)
    centroid = feature_summary.get("centroid_mean", 0.0)
    bandwidth = feature_summary.get("bandwidth_mean", 0.0)
    entropy = feature_summary.get("welch_entropy", 0.0)
    low_band = feature_summary.get("band_40_200_ratio", 0.0) + feature_summary.get("band_200_500_ratio", 0.0)
    high_band = (
        feature_summary.get("band_1000_2000_ratio", 0.0)
        + feature_summary.get("band_2000_4000_ratio", 0.0)
        + feature_summary.get("band_4000_8000_ratio", 0.0)
    )
    prediction_spread = (
        max(window_predictions_percent) - min(window_predictions_percent)
        if window_predictions_percent
        else 0.0
    )

    if opening_percent < 5:
        insights.append("The recording is consistent with a closed or near-closed tap state.")
        recommendations.append("If this was meant to be an open-flow recording, check that the microphone captured the water stream clearly.")
    elif opening_percent < 35:
        insights.append("The model indicates a low-flow or slightly open operating state.")
        recommendations.append("Collect extra recordings around low openings, because small changes near closed/open boundaries can be acoustically subtle.")
    elif opening_percent < 70:
        insights.append("The model indicates a mid-range opening where broadband water-flow sound is expected.")
        recommendations.append("Compare this recording with nearby classes such as 25%, 50%, and 75% using the spectrogram view.")
    else:
        insights.append("The model indicates a high-flow state with the tap mostly or fully open.")
        recommendations.append("Verify that high-opening recordings are not dominated by splashing or microphone clipping.")

    if rms < 0.015 and opening_percent > 10:
        insights.append("The predicted opening is non-zero, but RMS energy is low, suggesting the recording may be quiet or distant.")
        recommendations.append("Repeat the recording with a consistent microphone distance and gain.")
    elif rms > 0.08:
        insights.append("High RMS energy suggests a loud recording or strong flow activity.")
        recommendations.append("Check for clipping or excessive splashing if the waveform appears flattened.")

    if centroid > 2500 and bandwidth > 3000:
        insights.append("High spectral centroid and bandwidth suggest broadband, higher-frequency flow noise.")
        recommendations.append("Use the spectrogram to confirm whether this comes from water turbulence rather than unrelated background noise.")
    elif centroid < 900 and low_band > high_band:
        insights.append("Low-frequency energy is relatively dominant, which may indicate rumble, sink resonance, or pump-like noise.")
        recommendations.append("Consider using a quieter environment or adjusting the low-frequency filter if rumble is not part of the target signal.")

    if entropy > 0.75:
        insights.append("High spectral entropy suggests the sound energy is spread across many frequencies.")
        recommendations.append("This supports active flow interpretation, but also makes it worth checking for broadband background noise.")
    elif entropy < 0.45:
        insights.append("Low spectral entropy suggests frequency energy is more concentrated.")
        recommendations.append("Check whether the recording contains a tonal background sound that could bias prediction.")

    if prediction_spread > 15:
        insights.append("Window-level predictions vary noticeably across the recording.")
        recommendations.append("Trim unstable sections or record a steadier sample before relying on this prediction.")
    else:
        insights.append("Window-level predictions are relatively consistent across the recording.")
        recommendations.append("This prediction is more reliable if the recording setup matches the training data.")

    recommendations.append("For stronger validation, test on recordings from a different day or microphone position.")
    return {
        "insights": insights,
        "recommendations": recommendations,
    }


def explain(args: argparse.Namespace) -> None:
    """Predict and explain locally using fixed engineering rules."""
    audio_path = Path(args.audio)
    package = joblib.load(args.model)
    model: Pipeline = package["model"]
    feature_names: list[str] = package["feature_names"]
    x = features_for_prediction(audio_path, package)
    window_predictions = np.clip(model.predict(x), 0.0, 1.0)
    opening = float(np.median(window_predictions))
    window_predictions_percent = [round(float(v) * 100.0, 2) for v in window_predictions]
    opening_percent = round(opening * 100.0, 2)
    feature_summary = summarize_features_for_agent(x, feature_names)
    advice = generate_insights_and_recommendations(
        opening_percent,
        feature_summary,
        window_predictions_percent,
    )

    result = {
        "audio": str(audio_path),
        "prediction": {
            "estimated_opening_percent": opening_percent,
            "state": "closed" if opening < args.closed_threshold else "open",
            "window_predictions_percent": window_predictions_percent,
        },
        "selected_feature_summary": feature_summary,
        "rule_based_explanation": generate_rule_based_explanation(
            opening_percent,
            feature_summary,
            window_predictions_percent,
        ),
        "insights": advice["insights"],
        "recommendations": advice["recommendations"],
    }
    print(json.dumps(result, indent=2))


# =============================================================================
# WAVEFORM AND SPECTRAL GRAPHS
# =============================================================================
def visualize(args: argparse.Namespace) -> None:
    """Create waveform, spectrogram, power spectrum, and MFCC plots."""
    audio_path = Path(args.audio).resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if audio_path.suffix.lower() not in SUPPORTED_AUDIO:
        raise ValueError(f"Unsupported audio format: {audio_path.suffix}")

    y, sr = librosa.load(audio_path, sr=args.sample_rate, mono=True) 
    if y.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    filtered = bandpass_filter(y, sr, args.lowcut_hz, args.highcut_hz) #Applies bandpass filter
    stft = librosa.stft(filtered, n_fft=2048, hop_length=512)
    spectrogram_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max) 
    mfcc = librosa.feature.mfcc(y=filtered, sr=sr, n_mfcc=20)
    frequencies, psd = signal.welch(filtered, fs=sr, nperseg=min(4096, filtered.size)) 
    #Welch's method: used for estimating the power spectral density (PSD) of a random signal.

    # Use a taller figure and add spacing so plots are not visually compressed
    figure, axes = plt.subplots(
        4,
        1,
        figsize=(12, 18),
        constrained_layout=False,
        gridspec_kw={"height_ratios": [1, 1.2, 1, 1]},
    )
    figure.suptitle(f"Acoustic analysis: {audio_path.name}", fontsize=15)
    # Adjust layout to provide room for the suptitle and spacing between subplots
    figure.subplots_adjust(top=0.92, hspace=0.35)

    times = np.arange(y.size) / sr
    axes[0].plot(times, y, color="#176B87", linewidth=0.7)
    axes[0].set(title="Waveform", xlabel="Time (seconds)", ylabel="Amplitude")
    axes[0].grid(alpha=0.25)

    spectrogram_image = librosa.display.specshow(
        spectrogram_db,
        sr=sr,
        hop_length=512,
        x_axis="time",
        y_axis="log",
        ax=axes[1],
        cmap="magma",
    )
    axes[1].set_title("Log-frequency spectrogram")
    figure.colorbar(spectrogram_image, ax=axes[1], format="%+2.0f dB")

    # Logarithmic power scaling keeps weaker frequency components visible.
    axes[2].semilogy(frequencies, psd + 1e-15, color="#B04759", linewidth=1.0)
    axes[2].set(
        title="Welch power spectral density",
        xlabel="Frequency (Hz)",
        ylabel="Power / Hz",
        xlim=(0, min(args.highcut_hz, sr / 2)),
    )
    axes[2].grid(alpha=0.25)

    mfcc_image = librosa.display.specshow(mfcc, x_axis="time", sr=sr, ax=axes[3], cmap="viridis")
    axes[3].set(title="MFCC acoustic features", ylabel="MFCC coefficient")
    figure.colorbar(mfcc_image, ax=axes[3])

    output_path = (
        Path(args.output).resolve()
        if args.output
        else audio_path.with_name(f"{audio_path.stem}_acoustic_analysis.png")
    )
    # Create the destination folder when the requested output path needs one.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"Saved acoustic graphs to: {output_path}")

    if args.show:
        plt.show()
    else:
        plt.close(figure)


# =============================================================================
# COMMAND-LINE INTERFACE
# =============================================================================
def build_parser() -> argparse.ArgumentParser:
    """Define commands that can be run from PowerShell or VS Code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(
        func=readiness_check,
        data=str(DEFAULT_DATA_DIR),
        require_dependencies=False,
    )
    subparsers = parser.add_subparsers()

    check_parser = subparsers.add_parser("check", help="Run a no-data readiness check.")
    check_parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA_DIR),
        help="Directory that will contain labelled audio folders.",
    )
    check_parser.set_defaults(func=readiness_check, require_dependencies=False)

    train_parser = subparsers.add_parser("train", help="Train a tap-opening estimator.")
    train_parser.add_argument("--data", required=True, help="Directory containing labelled audio folders.")
    train_parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Output model path.")
    train_parser.add_argument("--sample-rate", type=int, default=22_050)
    train_parser.add_argument("--window-seconds", type=float, default=2.0)
    train_parser.add_argument("--hop-seconds", type=float, default=1.0)
    train_parser.add_argument("--lowcut-hz", type=float, default=40.0) #Low-cut: frequencies below lowcut_hz are attenuated, preserving frequencies above lowcut_hz
    train_parser.add_argument("--highcut-hz", type=float, default=8_000.0) #High-cut: frequencies above highcut_hz are attenuated, preserving frequencies below (between lowcut_hz and highcut_hz)
    train_parser.add_argument("--test-size", type=float, default=0.25)
    train_parser.add_argument("--random-state", type=int, default=42)
    train_parser.add_argument("--quiet", action="store_true", help="Hide per-file progress messages.")
    train_parser.set_defaults(func=train, require_dependencies=True)

    predict_parser = subparsers.add_parser("predict", help="Estimate tap opening from a recording.")
    predict_parser.add_argument("--model", required=True, help="Path to trained .joblib model.")
    predict_parser.add_argument("--audio", required=True, help="Audio file to classify.")
    predict_parser.add_argument(
        "--closed-threshold",
        type=float,
        default=0.05,
        help="Opening ratio below which the tap is reported as closed.",
    )
    predict_parser.set_defaults(func=predict, require_dependencies=True)

    explain_parser = subparsers.add_parser(
        "explain",
        help="Predict tap opening and generate a local rule-based explanation.",
    )
    explain_parser.add_argument("--model", required=True, help="Path to trained .joblib model.")
    explain_parser.add_argument("--audio", required=True, help="Audio file to explain.")
    explain_parser.add_argument(
        "--closed-threshold",
        type=float,
        default=0.05,
        help="Opening ratio below which the tap is reported as closed.",
    )
    explain_parser.set_defaults(func=explain, require_dependencies=True)

    visualize_parser = subparsers.add_parser(
        "visualize",
        help="Save waveform, spectrogram, power spectrum, and MFCC graphs.",
    )
    visualize_parser.add_argument("--audio", required=True, help="Audio file to visualize.")
    visualize_parser.add_argument("--output", help="Optional output PNG path.")
    visualize_parser.add_argument("--sample-rate", type=int, default=22_050)
    visualize_parser.add_argument("--lowcut-hz", type=float, default=40.0)
    visualize_parser.add_argument("--highcut-hz", type=float, default=8_000.0)
    visualize_parser.add_argument("--show", action="store_true", help="Also open an interactive graph window.")
    visualize_parser.set_defaults(func=visualize, require_dependencies=True)

    return parser


def main() -> None:
    """Run the selected command and report expected errors clearly."""
    parser = build_parser()
    args = parser.parse_args()
    if args.require_dependencies and DEPENDENCY_ERROR is not None:
        missing = DEPENDENCY_ERROR.name
        print(
            f"Missing dependency: {missing}\n"
            "Install dependencies with: pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1)
    try:
        args.func(args)
    except DatasetNotReadyError as exc:
        print(str(exc))
        print("Nothing was trained yet, but the program finished normally.")
        raise SystemExit(0)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
