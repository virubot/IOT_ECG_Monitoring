"""
Train a prototype ECG screening model from the MIT-BIH Arrhythmia Database.

Purpose:
- Beat-centered 1-D CNN
- Binary label: N annotation = "Normal beat"; every other beat annotation = "Abnormal beat"
- Record-level train/validation/test split to reduce leakage between subjects/records
- Saves models/ecg_model.keras and models/ecg_model_metadata.json

This is a research/academic prototype, not a clinical diagnostic model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import wfdb
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 1.0 sec at 360 Hz: enough context around a beat for a compact prototype.
FS = 360
LEFT = 180
RIGHT = 180
WINDOW = LEFT + RIGHT
NORMAL_SYMBOLS = {"N"}


def find_dataset(data_dir: Path):
    """
    Auto-detect whether data_dir contains WFDB (.hea) files or Kaggle CSV (.csv + annotations.txt) files.
    Returns format_type ('wfdb' or 'kaggle_csv'), resolved_dir (Path), records (list[str]).
    """
    data_dir = data_dir.resolve()

    hea_files = list(data_dir.glob("*.hea")) or list(data_dir.rglob("*.hea"))
    if hea_files:
        base_folder = hea_files[0].parent
        records = sorted(set(p.stem for p in base_folder.glob("*.hea")))
        return "wfdb", base_folder, records

    csv_files = list(data_dir.glob("*.csv")) or list(data_dir.rglob("*.csv"))
    if csv_files:
        base_folder = csv_files[0].parent
        all_csvs = sorted(set(p.stem for p in base_folder.glob("*.csv")))
        valid_records = []
        for rec in all_csvs:
            ann1 = base_folder / f"{rec}annotations.txt"
            ann2 = base_folder / f"{rec}.txt"
            ann3 = base_folder / f"{rec}_annotations.txt"
            if ann1.exists() or ann2.exists() or ann3.exists():
                valid_records.append(rec)
        if valid_records:
            return "kaggle_csv", base_folder, valid_records

    raise RuntimeError(f"Could not find valid ECG dataset (WFDB .hea files or Kaggle CSV + annotations.txt files) in {data_dir}")


def list_records(data_dir: Path) -> tuple[str, Path, list[str]]:
    return find_dataset(data_dir)


def split_records(records: list[str]):
    rng = np.random.default_rng(SEED)
    records = records.copy()
    rng.shuffle(records)
    n = len(records)
    n_test = max(5, round(n * 0.20))
    n_val = max(5, round(n * 0.15))
    test = sorted(records[:n_test])
    val = sorted(records[n_test:n_test + n_val])
    train = sorted(records[n_test + n_val:])
    return train, val, test


def load_single_record(data_dir: Path, rec: str, fmt: str) -> tuple[np.ndarray, np.ndarray]:
    if fmt == "wfdb":
        record_path = str(data_dir / rec)
        sig, fields = wfdb.rdsamp(record_path, channels=[0])
        ann = wfdb.rdann(record_path, "atr")
        signal = sig[:, 0].astype(np.float32)
        abnormal_samples = np.asarray([
            int(sample) for sample, symbol in zip(ann.sample, ann.symbol)
            if symbol not in NORMAL_SYMBOLS and symbol not in {"[", "]", "+", "~", "|", '"'}
        ], dtype=np.int64)
    elif fmt == "kaggle_csv":
        rec_csv = data_dir / f"{rec}.csv"
        ann_file = data_dir / f"{rec}annotations.txt"
        if not ann_file.exists():
            ann_file = data_dir / f"{rec}.txt"
        if not ann_file.exists():
            ann_file = data_dir / f"{rec}_annotations.txt"

        import csv
        with rec_csv.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            header = [c.strip().strip("'\"") for c in next(reader)]
            sig_col = 1
            for idx, col in enumerate(header):
                if "MLII" in col or "ML2" in col or "ECG" in col:
                    sig_col = idx
                    break
            raw_sig = []
            for row in reader:
                if row and len(row) > sig_col:
                    try:
                        raw_sig.append(float(row[sig_col]))
                    except ValueError:
                        pass
        signal = np.array(raw_sig, dtype=np.float32)

        abnormal_samples_list = []
        with ann_file.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if not parts or parts[0] == "Time" or len(parts) < 3:
                    continue
                try:
                    sample_idx = int(parts[1])
                    symbol = parts[2]
                    if symbol not in NORMAL_SYMBOLS and symbol not in {"[", "]", "+", "~", "|", '"'}:
                        abnormal_samples_list.append(sample_idx)
                except (ValueError, IndexError):
                    continue
        abnormal_samples = np.array(abnormal_samples_list, dtype=np.int64)
    else:
        raise ValueError(f"Unknown format: {fmt}")

    if len(signal) > 0:
        signal = (signal - np.median(signal)) / (np.std(signal) + 1e-6)
    return signal, abnormal_samples


def load_windows(data_dir: Path, records: list[str], fmt: str, window_seconds: float = 1.0, stride_seconds: float = 0.5, max_windows_per_record: int = 2500):
    X, y = [], []
    used = []
    window = int(FS * window_seconds)
    stride = int(FS * stride_seconds)

    for rec in records:
        signal, abnormal_samples = load_single_record(data_dir, rec, fmt)
        if len(signal) < window:
            continue

        count = 0
        for start in range(0, len(signal) - window + 1, stride):
            end = start + window
            x = signal[start:end]
            if np.std(x) < 0.02:
                continue
            has_abnormal = np.any((abnormal_samples >= start) & (abnormal_samples < end))
            X.append(x)
            y.append(1 if has_abnormal else 0)
            count += 1
            if count >= max_windows_per_record:
                break
        used.append((rec, count))

    if not X:
        raise RuntimeError("No training windows were extracted. Check --data-dir and the MIT-BIH files.")
    return np.asarray(X, dtype=np.float32)[..., None], np.asarray(y, dtype=np.int32), used


def build_model():
    inputs = tf.keras.Input(shape=(WINDOW, 1))
    x = tf.keras.layers.Conv1D(32, 7, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
    )
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Folder containing MIT-BIH dataset (WFDB or Kaggle CSV format)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-beats-per-record", type=int, default=1500)
    ap.add_argument("--out-dir", default="models")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fmt, data_dir, records = find_dataset(data_dir)
    print(f"Detected dataset format: '{fmt}' in {data_dir} with {len(records)} records.")

    if len(records) < 10:
        raise RuntimeError(f"Expected at least 10 records in dataset; found only {len(records)} in {data_dir}.")

    train_records, val_records, test_records = split_records(records)
    print("Record split:")
    print(" train:", train_records)
    print(" val  :", val_records)
    print(" test :", test_records)

    X_train, y_train, train_used = load_windows(data_dir, train_records, fmt, max_windows_per_record=args.max_beats_per_record)
    X_val, y_val, val_used = load_windows(data_dir, val_records, fmt, max_windows_per_record=args.max_beats_per_record)
    X_test, y_test, test_used = load_windows(data_dir, test_records, fmt, max_windows_per_record=args.max_beats_per_record)

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

    model = build_model()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        tf.keras.callbacks.ModelCheckpoint(out_dir / "ecg_model.keras", monitor="val_loss", save_best_only=True),
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    model = tf.keras.models.load_model(out_dir / "ecg_model.keras")
    probabilities = model.predict(X_test, batch_size=args.batch_size, verbose=0).ravel()
    pred = (probabilities >= 0.5).astype(int)

    print("\nTest accuracy:", accuracy_score(y_test, pred))
    print("\nConfusion matrix:\n", confusion_matrix(y_test, pred))
    print("\nClassification report:\n", classification_report(y_test, pred, target_names=["Normal", "Abnormal"], zero_division=0))

    metadata = {
        "model_type": "1D CNN",
        "sampling_rate_hz": FS,
        "window_samples": WINDOW,
        "left_samples": LEFT,
        "right_samples": RIGHT,
        "window_seconds": 1.0,
        "stride_seconds": 0.5,
        "labels": {"0": "Window with no non-N annotation", "1": "Window containing one or more non-N annotations"},
        "threshold": 0.5,
        "seed": SEED,
        "train_records": train_records,
        "validation_records": val_records,
        "test_records": test_records,
        "class_weight": class_weight,
        "warning": "Prototype screening model. Not clinically validated and not a diagnosis.",
    }
    (out_dir / "ecg_model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("\nSaved:", out_dir / "ecg_model.keras")
    print("Saved:", out_dir / "ecg_model_metadata.json")


if __name__ == "__main__":
    main()
