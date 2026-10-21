"""ECG screening inference used by the CardioSense dashboard.

This is a research/educational screening component, not a clinical diagnostic
system. The trained model expects 360 Hz, 360-sample windows.
"""
from pathlib import Path
import json
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "ecg_model.keras"
META_PATH = BASE_DIR / "models" / "ecg_model_metadata.json"


def _load_metadata():
    if not META_PATH.exists():
        return {}
    try:
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _preprocess(samples, source_fs, target_fs):
    """Convert raw ADC-like samples to the model's expected 360 Hz format."""
    from scipy.signal import butter, sosfiltfilt, resample_poly

    x = np.asarray(samples, dtype=np.float32)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return x

    # Remove ADC DC offset first. The training pipeline also centers each
    # record before normalization.
    x = x - np.median(x)

    fs = float(source_fs or target_fs)
    if fs <= 0:
        fs = float(target_fs)

    # Gentle ECG band-pass. This removes baseline drift and high-frequency
    # noise from the ESP32/AD8232 stream before the model sees it.
    try:
        low = 0.5
        high = min(40.0, fs * 0.45)
        if high > low + 1:
            sos = butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
            if x.size >= 32:
                x = sosfiltfilt(sos, x).astype(np.float32)
    except Exception:
        # Filtering is a quality improvement, not a reason to discard a
        # complete recording when scipy cannot construct a valid filter.
        pass

    if abs(fs - target_fs) > 1.0:
        # resample_poly is more stable than a single FFT resample for ECG data.
        from math import gcd
        src = int(round(fs))
        dst = int(round(target_fs))
        g = gcd(src, dst)
        up, down = dst // g, src // g
        x = resample_poly(x, up, down).astype(np.float32)

    # Match the training normalization convention.
    x = x - np.median(x)
    x = x / (np.std(x) + 1e-6)
    return x.astype(np.float32)


def predict_session(samples, sample_rate_hz=0):
    """Return a dominant normal/abnormal screening result for a session."""
    if not MODEL_PATH.exists():
        return {"result": "Model not installed", "confidence": None,
                "windows": 0, "abnormal_windows": 0}

    try:
        import tensorflow as tf
        import scipy  # noqa: F401 - validates the preprocessing dependency
    except Exception as exc:
        return {"result": "ML dependencies unavailable", "confidence": None,
                "windows": 0, "abnormal_windows": 0, "error": str(exc)}

    meta = _load_metadata()
    target_fs = int(meta.get("sampling_rate_hz", 360))
    window = int(meta.get("window_samples", target_fs))
    stride = int(meta.get("stride_samples", max(1, window // 2)))
    threshold = float(meta.get("threshold", 0.5))

    try:
        x = _preprocess(samples, sample_rate_hz, target_fs)
    except Exception as exc:
        return {"result": "Preprocessing failed", "confidence": None,
                "windows": 0, "abnormal_windows": 0, "error": str(exc)}

    if x.size < window:
        return {"result": "Insufficient ECG samples", "confidence": None,
                "windows": 0, "abnormal_windows": 0}

    windows = []
    for start in range(0, len(x) - window + 1, stride):
        w = x[start:start + window]
        if not np.isfinite(w).all() or np.std(w) < 0.02:
            continue
        windows.append(w)

    if not windows:
        return {"result": "No usable ECG windows", "confidence": None,
                "windows": 0, "abnormal_windows": 0}

    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        batch = np.asarray(windows, dtype=np.float32)[..., None]
        probs = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
    except Exception as exc:
        return {"result": "ML inference failed", "confidence": None,
                "windows": 0, "abnormal_windows": 0, "error": str(exc)}

    abnormal = probs >= threshold
    abnormal_count = int(np.sum(abnormal))
    normal_count = int(len(probs) - abnormal_count)
    dominant_abnormal = abnormal_count > normal_count
    confidence = float(np.mean(np.maximum(probs, 1.0 - probs)))

    return {
        "result": "Abnormal-pattern dominant" if dominant_abnormal else "Normal-pattern dominant",
        "confidence": round(confidence, 4),
        "windows": int(len(probs)),
        "normal_windows": normal_count,
        "abnormal_windows": abnormal_count,
        "threshold": threshold,
        "target_sampling_rate_hz": target_fs,
    }
