"""
Acoustic monitoring for controlled tubing/pump fluid-flow systems.

This script extends the tap-opening methodology to a more industrial-style test
rig. It keeps the same core idea from acoustic_flow_monitor.py:

    audio recording -> preprocessing -> acoustic features -> ML model -> flow estimate

The difference is that labels now come from a metadata CSV, so the same code can
learn measured flow rate, pump speed, valve opening, or operating condition.

Example metadata.csv:

    audio_path,flow_rate_lpm,pump_speed_percent,valve_open_percent,condition
    normal/run_001.wav,1.25,40,100,normal
    restricted/run_002.wav,0.72,40,50,restricted
    bubbly/run_003.wav,1.05,60,100,bubbly

Regression example:

    py -3 industrial_flow_monitor.py train --metadata metadata.csv --audio-root data/pump_loop --target flow_rate_lpm --model flow_rate_model.joblib

Classification example:

    py -3 industrial_flow_monitor.py train --metadata metadata.csv --audio-root data/pump_loop --target condition --model condition_model.joblib

Prediction example:

    py -3 industrial_flow_monitor.py predict --model flow_rate_model.joblib --audio new_run.wav

Why this version exists:

    The original tap-opening script uses folder names such as open_25 as labels.
    That is fine for a simple tap experiment, but a pump/tubing rig may have
    several labels at once: measured flow rate, pump speed, valve opening, and
    operating condition. A metadata CSV is therefore more suitable.

    The same acoustic features are retained because they are still useful for
    characterising pump noise, valve restrictions, turbulence, bubbles, and
    flow-related vibration.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback 
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

# =============================================================================
# OPTIONAL THIRD-PARTY DEPENDENCIES
# =============================================================================
# The imports are wrapped so that a readiness check can still run before the
# scientific Python packages have been installed.
try:
    import joblib
    import librosa
    import librosa.display
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import signal
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import GroupShuffleSplit 
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler
except ModuleNotFoundError as exc:
    DEPENDENCY_ERROR = exc
else:
    DEPENDENCY_ERROR = None

    # set working dir so the module is importable
#import os, sys, importlib, traceback
#os.chdir(r"C:\Users\jhc125\Documents\Codex\2026-06-11\please-write-a-code-for-acoustic\outputs\Pump Loop\metadata.csv")
#sys.path.insert(0, os.getcwd())

# import and reload safely, showing any import traceback
#try:
    #import industrial_flow_monitor
    #importlib.reload(industrial_flow_monitor)
    #print("Imported industrial_flow_monitor OK")
#except Exception:
    #traceback.print_exc()
SUPPORTED_AUDIO = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"}
SCRIPT_DIR = Path(__file__).resolve().parent

# Option 1 — raw string (keeps your absolute path)
DEFAULT_METADATA = Path(r"C:\Users\jhc125\Documents\Codex\2026-06-11\please-write-a-code-for-acoustic\outputs\Data\Pump Loop\metadata.csv")
# add after DEFAULT_METADATA
DEFAULT_MODEL = SCRIPT_DIR / "industrial_flow_model.joblib"
# Option 2 — forward slashes (also safe on Windows)
#DEFAULT_METADATA = Path("C:/Users/jhc125/Documents/Codex/2026-06-11/please-write-a-code-for-acoustic/outputs/Data/Pump Loop/metadata.csv")

# =============================================================================
# AUDIO SETTINGS
# =============================================================================
@dataclass(frozen=True)
class AudioConfig:
    """Shared audio settings used during training and prediction."""

    sample_rate: int = 22_050
    window_seconds: float = 2.0
    hop_seconds: float = 1.0
    lowcut_hz: float = 40.0
    highcut_hz: float = 8_000.0
    n_mfcc: int = 20


class DatasetNotReadyError(RuntimeError):
    """Raised when the metadata file or labelled recordings are not ready."""


# =============================================================================
# SIGNAL PROCESSING AND FEATURE EXTRACTION
# =============================================================================
# This section deliberately mirrors acoustic_flow_monitor.py. The industrial
# extension should be comparable with the original tap experiment, so it uses the
# same filtering, MFCC, spectral, Welch PSD, and envelope-style features.
def bandpass_filter(y: np.ndarray, sr: int, lowcut_hz: float, highcut_hz: float) -> np.ndarray:
    """Remove low rumble and frequencies outside the selected analysis band."""
    nyquist = sr / 2.0
    low = max(lowcut_hz / nyquist, 1e-5)
    high = min(highcut_hz / nyquist, 0.999)
    sos = signal.butter(5, [low, high], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, y)


def summarize(values: np.ndarray, prefix: str) -> dict[str, float]:
    """Turn a time-varying feature into fixed-size summary statistics."""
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


def spectral_entropy(power_spectrum: np.ndarray) -> float:
    """Measure whether frequency power is concentrated or spread out."""
    power = np.asarray(power_spectrum, dtype=float)
    power = power[power > 0]
    if power.size == 0:
        return 0.0
    probabilities = power / np.sum(power)
    return float(-np.sum(probabilities * np.log2(probabilities)) / np.log2(power.size))


def extract_features(y: np.ndarray, sr: int, cfg: AudioConfig) -> dict[str, float]:
    """Extract the acoustic descriptors used by the ML model."""
    # Some audio operations need a minimum number of samples, so very short
    # recordings are padded rather than rejected.
    if y.size < 256:
        y = np.pad(y, (0, 256 - y.size))

    # Normalize loudness and isolate the frequency band likely to contain
    # flow, pump, turbulence, and valve-restriction information.
    y = librosa.util.normalize(y)
    y = bandpass_filter(y, sr, cfg.lowcut_hz, cfg.highcut_hz)

    features: dict[str, float] = {}
    # RMS and zero-crossing rate capture energy and noisiness.
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]

    # Spectral descriptors capture brightness, bandwidth, tonal/noise-like
    # behaviour, and broad frequency-shape differences between flow states.
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    # MFCCs compactly describe spectral shape and timbre. They are useful when
    # the dataset is too small for spectrogram-based deep learning.
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=cfg.n_mfcc)
    mfcc_delta = librosa.feature.delta(mfcc) if mfcc.shape[1] >= 9 else np.zeros_like(mfcc)

    for name, values in {
        "rms": rms,
        "zcr": zcr,
        "centroid": centroid,
        "bandwidth": bandwidth,
        "rolloff": rolloff,
        "flatness": flatness,
    }.items():
        features.update(summarize(values, name))

    for i, row in enumerate(contrast, start=1):
        features.update(summarize(row, f"contrast_{i:02d}"))
    for i, row in enumerate(mfcc, start=1):
        features.update(summarize(row, f"mfcc_{i:02d}"))
    for i, row in enumerate(mfcc_delta, start=1):
        features.update(summarize(row, f"mfcc_delta_{i:02d}"))

    # Welch PSD estimates how signal power is distributed across frequencies.
    freqs, psd = signal.welch(y, fs=sr, nperseg=min(2048, y.size))
    total_power = float(np.trapezoid(psd, freqs)) + 1e-12
    features["welch_total_power"] = total_power
    features["welch_entropy"] = spectral_entropy(psd)
    features["welch_peak_hz"] = float(freqs[int(np.argmax(psd))])

    # Relative band power is less sensitive to microphone volume than raw power.
    for low, high in [(40, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, min(8000, sr / 2))]:
        mask = (freqs >= low) & (freqs < high)
        band_power = float(np.trapezoid(psd[mask], freqs[mask])) if np.any(mask) else 0.0
        features[f"band_{int(low)}_{int(high)}_ratio"] = band_power / total_power

    # The Hilbert-transform magnitude gives the amplitude envelope over time.
    envelope = np.abs(signal.hilbert(y))
    features.update(summarize(envelope, "amplitude_envelope"))
    features["duration_seconds"] = float(y.size / sr)
    return features


def split_into_windows(y: np.ndarray, sr: int, cfg: AudioConfig) -> Iterable[np.ndarray]:
    """Yield short overlapping sections from a recording."""
    window = int(cfg.window_seconds * sr)
    hop = int(cfg.hop_seconds * sr)
    if window <= 0 or hop <= 0:
        raise ValueError("window_seconds and hop_seconds must be greater than zero.")
    if y.size <= window:
        yield y
        return
    for start in range(0, y.size - window + 1, hop):
        yield y[start : start + window]


# =============================================================================
# METADATA-DRIVEN DATASET CREATION
# =============================================================================
# Unlike the tap script, labels are not inferred from folder names. Industrial
# experiments often need several measured values per recording, so metadata.csv
# is used as the source of truth.
def load_audio_windows(path: Path, cfg: AudioConfig) -> list[np.ndarray]:
    """Load one audio file and split it into model-ready windows."""
    y, sr = librosa.load(path, sr=cfg.sample_rate, mono=True)
    return list(split_into_windows(y, sr, cfg))


def read_metadata(metadata_path: Path, audio_root: Path) -> list[dict[str, str]]:
    """Load CSV rows and resolve audio paths relative to audio_root."""
    if not metadata_path.is_file():
        raise DatasetNotReadyError(f"Metadata CSV not found: {metadata_path}")

    with metadata_path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise DatasetNotReadyError(f"Metadata CSV is empty: {metadata_path}")
    if "audio_path" not in rows[0]:
        raise DatasetNotReadyError("metadata.csv must contain an audio_path column.")

    # Store a resolved audio path in each row so later code can use one
    # consistent field whether audio_path was relative or absolute.
    for row in rows:
        audio_path = Path(row["audio_path"])
        row["_resolved_audio_path"] = str(audio_path if audio_path.is_absolute() else audio_root / audio_path)
    return rows


def target_is_numeric(rows: list[dict[str, str]], targets: list[str]) -> bool:
    """Detect whether all requested target columns can be treated as numbers."""
    try:
        for row in rows:
            for target in targets:
                float(row[target])
    except (KeyError, TypeError, ValueError):
        return False
    return True


def collect_dataset(
    metadata_path: Path,
    audio_root: Path,
    targets: list[str],
    cfg: AudioConfig,
    quiet: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[dict[str, str]], str]:
    """Create feature rows and labels from metadata-driven experiments."""
    rows = read_metadata(metadata_path, audio_root)

    # Numeric targets use regression, e.g. flow_rate_lpm or valve_open_percent.
    # Text targets use classification, e.g. condition = normal/restricted/bubbly.
    task = "regression" if target_is_numeric(rows, targets) else "classification"
    if task == "classification" and len(targets) != 1:
        raise ValueError("Classification mode supports exactly one target column.")

    feature_rows: list[dict[str, float]] = []
    labels: list[list[float] | str] = []
    groups: list[str] = []

    for row in rows:
        audio_path = Path(row["_resolved_audio_path"])
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file listed in metadata was not found: {audio_path}")
        if audio_path.suffix.lower() not in SUPPORTED_AUDIO:
            raise ValueError(f"Unsupported audio file: {audio_path}")

        if not quiet:
            print(f"Processing {audio_path}", flush=True)
        windows = load_audio_windows(audio_path, cfg)
        if not quiet:
            print(f"  extracted {len(windows)} window(s)", flush=True)

        for window_audio in windows:
            feature_rows.append(extract_features(window_audio, cfg.sample_rate, cfg))
            if task == "regression":
                # Multi-output regression is allowed, so one recording can
                # teach flow rate, pump speed, and valve position together.
                labels.append([float(row[target]) for target in targets])
            else:
                labels.append(row[targets[0]])

            # Group is the original file path. This prevents windows from the
            # same recording appearing in both train and test splits.
            groups.append(str(audio_path))

    feature_names = sorted(feature_rows[0])
    x = np.array([[row[name] for name in feature_names] for row in feature_rows], dtype=float)
    if task == "regression":
        y = np.array(labels, dtype=float)
        if len(targets) == 1:
            y = y.ravel()
    else:
        y = np.array(labels, dtype=str)
    return x, y, feature_names, groups, rows, task


# =============================================================================
# MODEL SELECTION AND EVALUATION
# =============================================================================
def make_model(task: str, random_state: int) -> Pipeline:
    """Build either a regressor for numeric targets or a classifier for states."""
    # Random Forest is used because it handles nonlinear relationships in
    # tabular acoustic features without requiring a large neural-network dataset.
    estimator = (
        RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=random_state, n_jobs=-1)
        if task == "regression"
        else RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=random_state, n_jobs=-1)
    )
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


def regression_metrics(y_test: np.ndarray, predictions: np.ndarray, targets: list[str]) -> dict[str, object]:
    """Report MAE, RMSE, and R-squared for each regression target."""
    y_matrix = np.asarray(y_test)
    p_matrix = np.asarray(predictions)
    if y_matrix.ndim == 1:
        y_matrix = y_matrix.reshape(-1, 1)
        p_matrix = p_matrix.reshape(-1, 1)

    results: dict[str, object] = {}
    for index, target in enumerate(targets):
        # MAE and RMSE are in the same units as the target column. If the target
        # is flow_rate_lpm, the error is L/min; if it is valve_open_percent, the
        # error is percentage points.
        mae = mean_absolute_error(y_matrix[:, index], p_matrix[:, index])
        rmse = math.sqrt(mean_squared_error(y_matrix[:, index], p_matrix[:, index]))
        r2 = r2_score(y_matrix[:, index], p_matrix[:, index]) if len(np.unique(y_matrix[:, index])) > 1 else math.nan
        results[target] = {
            "mae": float(mae),
            "rmse": float(rmse),
            "r_squared": float(r2) if not math.isnan(r2) else None,
        }
    return results


def train(args: argparse.Namespace) -> None:
    """Train a model from metadata and save the complete pipeline."""
    cfg = AudioConfig(
        sample_rate=args.sample_rate,
        window_seconds=args.window_seconds,
        hop_seconds=args.hop_seconds,
        lowcut_hz=args.lowcut_hz,
        highcut_hz=args.highcut_hz,
    )
    targets = [target.strip() for target in args.target.split(",") if target.strip()]
    x, y, feature_names, groups, metadata_rows, task = collect_dataset(
        Path(args.metadata),
        Path(args.audio_root),
        targets,
        cfg,
        quiet=args.quiet,
    )

    if len(set(groups)) < 2:
        raise DatasetNotReadyError("At least two independent audio files are required.")

    # GroupShuffleSplit is important because each recording produces multiple
    # windows. Keeping all windows from one file in the same split gives a more
    # honest evaluation than random window-level splitting.
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.random_state)
    train_index, test_index = next(splitter.split(x, y, groups=np.array(groups)))
    x_train, x_test = x[train_index], x[test_index]
    y_train, y_test = y[train_index], y[test_index]

    label_encoder = None
    if task == "classification":
        # Classifiers need numeric class IDs internally, but results are decoded
        # back to the original text labels during prediction.
        label_encoder = LabelEncoder()
        y_train_for_model = label_encoder.fit_transform(y_train)
        y_test_for_metrics = label_encoder.transform(y_test)
    else:
        y_train_for_model = y_train
        y_test_for_metrics = y_test

    print(f"Training {task} model for target(s): {', '.join(targets)}")
    model = make_model(task, args.random_state)
    model.fit(x_train, y_train_for_model)
    raw_predictions = model.predict(x_test)

    if task == "regression":
        metrics = regression_metrics(y_test_for_metrics, raw_predictions, targets)
    else:
        metrics = {
            "accuracy": float(accuracy_score(y_test_for_metrics, raw_predictions)),
            "macro_f1": float(f1_score(y_test_for_metrics, raw_predictions, average="macro")),
            "classes": label_encoder.classes_.tolist(),
        }

    # Save feature order, audio settings, model, encoder, and metrics together.
    # Prediction can then reproduce the training-time preprocessing exactly.
    package = {
        "task": task,
        "targets": targets,
        "model": model,
        "label_encoder": label_encoder,
        "feature_names": feature_names,
        "audio_config": asdict(cfg),
        "metrics": metrics,
        "metadata_rows": len(metadata_rows),
        "num_files": len(set(groups)),
        "num_windows": int(x.shape[0]),
        "num_features": int(x.shape[1]),
    }
    joblib.dump(package, args.model)

    print(json.dumps({key: value for key, value in package.items() if key not in {"model", "label_encoder"}}, indent=2))
    print(f"Saved model to {args.model}")


# =============================================================================
# PREDICTION
# =============================================================================
def features_for_prediction(audio_path: Path, package: dict) -> np.ndarray:
    """Extract feature rows for an unseen pump/tubing recording."""
    cfg = AudioConfig(**package["audio_config"])
    windows = load_audio_windows(audio_path, cfg)
    rows = [extract_features(window, cfg.sample_rate, cfg) for window in windows]
    feature_names = package["feature_names"]
    return np.array([[row[name] for name in feature_names] for row in rows], dtype=float)


def predict(args: argparse.Namespace) -> None:
    """Predict a numeric flow variable or operating class from new audio."""
    package = joblib.load(args.model)
    audio_path = Path(args.audio)
    x = features_for_prediction(audio_path, package)
    raw_predictions = package["model"].predict(x)

    if package["task"] == "classification":
        encoder = package["label_encoder"]
        classes = encoder.inverse_transform(np.asarray(raw_predictions, dtype=int))
        result = {
            "audio": str(audio_path),
            "task": "classification",
            "target": package["targets"][0],
            "predicted_class": str(classes[0]),
            "window_predictions": classes.tolist(),
        }
    else:
        predictions = np.asarray(raw_predictions)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        # Use the median across windows to reduce the effect of one noisy segment
        # in a longer recording.
        median_values = np.median(predictions, axis=0)
        result = {
            "audio": str(audio_path),
            "task": "regression",
            "predictions": {
                target: float(median_values[index]) for index, target in enumerate(package["targets"])
            },
        }
    print(json.dumps(result, indent=2))


# =============================================================================
# VISUALIZATION
# =============================================================================
def visualize(args: argparse.Namespace) -> None:
    """Save waveform, spectrogram, PSD, and MFCC plots for one recording."""
    audio_path = Path(args.audio).resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    y, sr = librosa.load(audio_path, sr=args.sample_rate, mono=True)
    # Visualizations use the same filtering approach as the ML feature pipeline.
    filtered = bandpass_filter(y, sr, args.lowcut_hz, args.highcut_hz)
    stft = librosa.stft(filtered, n_fft=2048, hop_length=512)
    spectrogram_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
    mfcc = librosa.feature.mfcc(y=filtered, sr=sr, n_mfcc=20)
    frequencies, psd = signal.welch(filtered, fs=sr, nperseg=min(4096, filtered.size))

    figure, axes = plt.subplots(4, 1, figsize=(12, 16))
    figure.suptitle(f"Controlled flow acoustic analysis: {audio_path.name}", fontsize=15)
    figure.subplots_adjust(top=0.92, hspace=0.35)

    axes[0].plot(np.arange(y.size) / sr, y, color="#176B87", linewidth=0.7)
    axes[0].set(title="Waveform", xlabel="Time (s)", ylabel="Amplitude")
    axes[0].grid(alpha=0.25)

    image = librosa.display.specshow(spectrogram_db, sr=sr, hop_length=512, x_axis="time", y_axis="log", ax=axes[1], cmap="magma")
    axes[1].set_title("Log-frequency spectrogram")
    figure.colorbar(image, ax=axes[1], format="%+2.0f dB")

    # Semilog scaling makes smaller frequency components visible beside peaks.
    axes[2].semilogy(frequencies, psd + 1e-15, color="#B04759", linewidth=1.0)
    axes[2].set(title="Welch power spectral density", xlabel="Frequency (Hz)", ylabel="Power / Hz")
    axes[2].grid(alpha=0.25)

    mfcc_image = librosa.display.specshow(mfcc, x_axis="time", sr=sr, ax=axes[3], cmap="viridis")
    axes[3].set(title="MFCC acoustic features", ylabel="MFCC coefficient")
    figure.colorbar(mfcc_image, ax=axes[3])

    output_path = Path(args.output).resolve() if args.output else audio_path.with_name(f"{audio_path.stem}_industrial_analysis.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"Saved acoustic graphs to: {output_path}")
    if args.show:
        plt.show()
    else:
        plt.close(figure)


# =============================================================================
# READINESS CHECK AND COMMAND-LINE INTERFACE
# =============================================================================
def readiness_check(args: argparse.Namespace) -> None:
    """Explain the expected controlled-flow metadata layout."""
    print("Industrial flow monitor readiness check")
    print(f"Expected metadata file: {args.metadata}")
    if DEPENDENCY_ERROR is None:
        print("Python dependencies: available")
    else:
        print(f"Python dependencies: not installed yet ({DEPENDENCY_ERROR.name})")
        print("Install with: py -3 -m pip install -r requirements.txt")
    if Path(args.metadata).is_file():
        print("Metadata: found")
    else:
        print("Metadata: not found yet")
        print("Create a CSV with columns such as audio_path, flow_rate_lpm, pump_speed_percent, valve_open_percent, condition.")


def build_parser() -> argparse.ArgumentParser:
    """Define the commands users can run from PowerShell or VS Code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(func=readiness_check, require_dependencies=False, metadata=str(DEFAULT_METADATA))
    subparsers = parser.add_subparsers()

    check_parser = subparsers.add_parser("check", help="Run a readiness check.")
    check_parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    check_parser.set_defaults(func=readiness_check, require_dependencies=False)

    train_parser = subparsers.add_parser("train", help="Train a controlled-flow acoustic model.")
    train_parser.add_argument("--metadata", required=True, help="CSV containing audio_path and target columns.")
    train_parser.add_argument("--audio-root", default=".", help="Base folder for relative audio paths in metadata.")
    train_parser.add_argument("--target", required=True, help="Target column, or comma-separated regression targets.")
    train_parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Output .joblib model path.")
    train_parser.add_argument("--sample-rate", type=int, default=22_050)
    train_parser.add_argument("--window-seconds", type=float, default=2.0)
    train_parser.add_argument("--hop-seconds", type=float, default=1.0)
    train_parser.add_argument("--lowcut-hz", type=float, default=40.0)
    train_parser.add_argument("--highcut-hz", type=float, default=8_000.0)
    train_parser.add_argument("--test-size", type=float, default=0.25)
    train_parser.add_argument("--random-state", type=int, default=42)
    train_parser.add_argument("--quiet", action="store_true")
    train_parser.set_defaults(func=train, require_dependencies=True)

    predict_parser = subparsers.add_parser("predict", help="Predict flow state from a new recording.")
    predict_parser.add_argument("--model", required=True)
    predict_parser.add_argument("--audio", required=True)
    predict_parser.set_defaults(func=predict, require_dependencies=True)

    visualize_parser = subparsers.add_parser("visualize", help="Create acoustic graphs for one recording.")
    visualize_parser.add_argument("--audio", required=True)
    visualize_parser.add_argument("--output")
    visualize_parser.add_argument("--sample-rate", type=int, default=22_050)
    visualize_parser.add_argument("--lowcut-hz", type=float, default=40.0)
    visualize_parser.add_argument("--highcut-hz", type=float, default=8_000.0)
    visualize_parser.add_argument("--show", action="store_true")
    visualize_parser.set_defaults(func=visualize, require_dependencies=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.require_dependencies and DEPENDENCY_ERROR is not None:
        print(
            f"Missing dependency: {DEPENDENCY_ERROR.name}\n"
            "Install dependencies with: py -3 -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1)
    try:
        args.func(args)
    except DatasetNotReadyError as exc:
        print(str(exc))
        raise SystemExit(0)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
