"""
train_model.py
--------------
Downloads the EMNIST ByClass dataset, prepares all 62 target classes
(digits 0-9, uppercase English letters A-Z, and lowercase English letters a-z),
builds and trains a Convolutional Neural Network (CNN), saves the trained model,
and generates accuracy, loss, sample, and confusion-matrix visualizations.

Usage:
    python3 train_model.py
    python3 train_model.py --epochs 12 --batch-size 256 --max-per-class 2000

Dataset:
    EMNIST ByClass IDX files stored in ./dataset/
    (Automatically extracted from dataset/emnist_gzip.zip or downloaded if missing.)
    Note: Raw EMNIST IDX images are transposed; fix_emnist_orientation()
    restores upright characters before training.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import ssl
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")  # Safe headless backend for saving PNG charts
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from preprocessing import (
    CLASSES,
    IMAGE_SIZE,
    NUM_CLASSES,
    fix_emnist_orientation,
    preprocess_dataset,
)

# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MODEL_OUTPUT_PATH = MODELS_DIR / "character_model.keras"

# Official EMNIST gzip archive URLs (primary NIST + fallback mirror)
EMNIST_URLS = [
    "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
    "https://www.itl.nist.gov/iaui/vip/cs_links/EMNIST/gzip.zip",
]

# Expected IDX filenames for EMNIST ByClass (all 62 classes: 0-9, A-Z, a-z).
# Raw ByClass is heavily imbalanced (e.g., '1' has 38,374 samples vs 'j' with 1,896),
# so load_emnist_62_classes() applies a balanced per-class cap during training to
# ensure fair uppercase, lowercase, and digit accuracy.
EMNIST_SPLIT = "byclass"
EXPECTED_FILES = {
    "train_images": f"emnist-{EMNIST_SPLIT}-train-images-idx3-ubyte.gz",
    "train_labels": f"emnist-{EMNIST_SPLIT}-train-labels-idx1-ubyte.gz",
    "test_images": f"emnist-{EMNIST_SPLIT}-test-images-idx3-ubyte.gz",
    "test_labels": f"emnist-{EMNIST_SPLIT}-test-labels-idx1-ubyte.gz",
    "mapping": f"emnist-{EMNIST_SPLIT}-mapping.txt",
}

# EMNIST ByClass official ASCII mapping verified against emnist-byclass-mapping.txt:
#   0..9   -> '0'..'9'
#   10..35 -> 'A'..'Z'
#   36..61 -> 'a'..'z'


def _download_progress(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    downloaded = min(block_num * block_size, total_size)
    pct = (downloaded / total_size) * 100.0
    mb_done = downloaded / (1024 * 1024)
    mb_tot = total_size / (1024 * 1024)
    sys.stdout.write(f"\rDownloading EMNIST: {pct:5.1f}% ({mb_done:.1f}/{mb_tot:.1f} MB)")
    sys.stdout.flush()


def _find_file_in_dataset(filename: str) -> Path | None:
    """Search dataset/ recursively for a given EMNIST .gz file."""
    direct = DATASET_DIR / filename
    if direct.exists():
        return direct
    for match in DATASET_DIR.rglob(filename):
        return match
    return None


def ensure_emnist_files() -> Dict[str, Path]:
    """
    Ensure the 4 EMNIST IDX gzip files exist in dataset/.
    If missing, attempts automatic download and selective extraction.
    """
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    found: Dict[str, Path] = {}
    for key, fname in EXPECTED_FILES.items():
        path = _find_file_in_dataset(fname)
        if path is not None:
            found[key] = path

    if len(found) == len(EXPECTED_FILES):
        print("[OK] Found all required EMNIST files in dataset/.")
        return found

    zip_path = DATASET_DIR / "emnist_gzip.zip"
    if not zip_path.exists():
        print("EMNIST dataset files not found locally. Attempting download...")
        downloaded = False
        last_error = None
        for url in EMNIST_URLS:
            try:
                print(f"Trying: {url}")
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (AirWritingRecognition)"},
                )
                try:
                    import certifi

                    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
                except Exception:
                    ssl_ctx = ssl.create_default_context()
                with urllib.request.urlopen(req, timeout=90, context=ssl_ctx) as resp:
                    total = int(resp.headers.get("Content-Length", 0))
                    chunk_size = 1024 * 256
                    read_bytes = 0
                    with open(zip_path, "wb") as out_f:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            read_bytes += len(chunk)
                            if total > 0:
                                pct = (read_bytes / total) * 100.0
                                sys.stdout.write(
                                    f"\rDownloading EMNIST: {pct:5.1f}% "
                                    f"({read_bytes/1e6:.1f}/{total/1e6:.1f} MB)"
                                )
                                sys.stdout.flush()
                print()
                if not zipfile.is_zipfile(zip_path):
                    raise ValueError("Downloaded file is not a valid ZIP archive (likely HTML redirect).")
                downloaded = True
                break
            except Exception as exc:
                last_error = exc
                print(f"\n[WARN] Download failed from {url}: {exc}")
                if zip_path.exists():
                    zip_path.unlink()

        if not downloaded:
            raise RuntimeError(
                "Could not download EMNIST dataset automatically.\n"
                f"Last error: {last_error}\n\n"
                "Manual setup:\n"
                "1. Download 'gzip.zip' from https://www.nist.gov/itl/products-and-services/emnist-dataset\n"
                "2. Extract these 4 files into the 'dataset/' folder:\n"
                + "\n".join(f"   - {f}" for f in EXPECTED_FILES.values())
                + "\n3. Re-run: python3 train_model.py"
            )

    # Extract only the files we need to save disk space
    print(f"Extracting EMNIST '{EMNIST_SPLIT}' files into {DATASET_DIR} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for key, target_name in EXPECTED_FILES.items():
            matches = [m for m in members if m.endswith(target_name)]
            if not matches:
                raise RuntimeError(
                    f"Archive did not contain expected file: {target_name}"
                )
            dest = DATASET_DIR / target_name
            with zf.open(matches[0]) as src, open(dest, "wb") as dst:
                dst.write(src.read())
            found[key] = dest
            print(f"  Extracted: {target_name}")

    return found


def read_idx_images(gz_path: Path) -> np.ndarray:
    """Read IDX3 image file (.gz) into uint8 array of shape (N, rows, cols)."""
    with gzip.open(gz_path, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX3 magic number {magic} in {gz_path}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(num_images, rows, cols)


def read_idx_labels(gz_path: Path) -> np.ndarray:
    """Read IDX1 label file (.gz) into uint8 array of shape (N,)."""
    with gzip.open(gz_path, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX1 magic number {magic} in {gz_path}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(num_labels)


def verify_emnist_mapping(mapping_path: Path) -> None:
    """Verify EMNIST ByClass label mapping exactly matches preprocessing.CLASSES."""
    lines = [line.strip() for line in mapping_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} mapping entries, found {len(lines)}")
    mapped_chars = []
    for line in lines:
        idx_str, ascii_str = line.split()
        idx, ascii_code = int(idx_str), int(ascii_str)
        if idx != len(mapped_chars):
            raise ValueError(f"Non-sequential EMNIST mapping index: {idx}")
        mapped_chars.append(chr(ascii_code))
    if mapped_chars != CLASSES:
        raise ValueError(
            "EMNIST ByClass mapping mismatch!\n"
            f"  Expected: {''.join(CLASSES)}\n"
            f"  Got:      {''.join(mapped_chars)}"
        )
    print(f"[OK] Verified EMNIST ByClass mapping ({NUM_CLASSES} classes): {''.join(CLASSES)}")


def _cap_samples_per_class(
    x: np.ndarray,
    y: np.ndarray,
    max_per_class: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Subsample classes above max_per_class so training is balanced across 0-9, A-Z, a-z."""
    if max_per_class <= 0:
        return x, y
    rng = np.random.default_rng(seed)
    selected_indices = []
    for cls_idx in range(NUM_CLASSES):
        cls_pos = np.where(y == cls_idx)[0]
        if len(cls_pos) > max_per_class:
            cls_pos = rng.choice(cls_pos, size=max_per_class, replace=False)
        selected_indices.append(cls_pos)
    indices = np.concatenate(selected_indices)
    rng.shuffle(indices)
    return x[indices], y[indices]


def load_emnist_62_classes(
    files: Dict[str, Path],
    max_train_per_class: int = 2000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load EMNIST ByClass split across all 62 classes (0-9, A-Z, a-z)."""
    verify_emnist_mapping(files["mapping"])
    print("Reading EMNIST ByClass IDX files...")
    x_train_raw = read_idx_images(files["train_images"])
    y_train_raw = read_idx_labels(files["train_labels"])
    x_test_raw = read_idx_images(files["test_images"])
    y_test_raw = read_idx_labels(files["test_labels"])

    raw_train_total = len(x_train_raw)
    x_train_raw, y_train_raw = _cap_samples_per_class(
        x_train_raw, y_train_raw, max_per_class=max_train_per_class, seed=42
    )

    counts = np.bincount(y_train_raw, minlength=NUM_CLASSES)
    print(
        f"[OK] Loaded {len(x_train_raw):,} balanced training samples "
        f"(capped from {raw_train_total:,} raw, min={counts.min()}, max={counts.max()} per class) "
        f"and {len(x_test_raw):,} unseen test samples across {NUM_CLASSES} classes (0-9, A-Z, a-z)."
    )

    x_train, y_train = preprocess_dataset(x_train_raw, y_train_raw, fix_orientation=True)
    x_test, y_test = preprocess_dataset(x_test_raw, y_test_raw, fix_orientation=True)
    return x_train, y_train, x_test, y_test


def save_sample_grid(x_images: np.ndarray, y_labels: np.ndarray, out_path: Path) -> None:
    """Save an 8x8 grid showing one upright sample per class (all 62: 0-9, A-Z, a-z)."""
    fig, axes = plt.subplots(8, 8, figsize=(10, 10))
    fig.suptitle(
        "EMNIST ByClass Samples (Upright Orientation Verified: 0-9, A-Z, a-z)",
        fontsize=13,
        fontweight="bold",
    )
    for slot, ax in enumerate(axes.flat):
        if slot < NUM_CLASSES:
            matches = np.where(y_labels == slot)[0]
            if len(matches) > 0:
                img = x_images[matches[0]].squeeze()
                ax.imshow(img, cmap="gray")
                ax.set_title(CLASSES[slot], fontsize=10, fontweight="bold")
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[OK] Saved sample grid: {out_path}")


def build_cnn_model():
    """
    Build an improved, compact, high-capacity 3-block CNN for 62-class
    handwritten character recognition (0-9, A-Z, a-z).

    Key improvements over baseline:
        - Adds a 2nd Conv(128) + 3rd MaxPool(2x2), expanding the receptive field
          and cutting the flattened Dense input from 6,272 -> 1,152 (~2.4x fewer
          parameters, faster training & inference, less overfitting).
        - Two-stage regularized Dense head (512 -> 256 -> 62) with BatchNorm
          and tuned Dropout rates for cleaner case differentiation.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential(
        [
            layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
            # Block 1: 28x28 -> 14x14
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.15),
            # Block 2: 14x14 -> 7x7
            layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.20),
            # Block 3: 7x7 -> 3x3
            layers.Conv2D(128, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(128, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            # Compact regularized classification head
            layers.Flatten(),
            layers.Dense(512, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(0.40),
            layers.Dense(256, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(0.25),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="AirWriting_CNN_62Class_Optimized",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1.2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_data_augmentation():
    """
    Create gentle geometric augmentation matching natural air-writing variance:
    small tilt/rotation, slight translation, and mild zoom.
    Avoids excessive distortion or flips that alter character identity.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential(
        [
            layers.RandomRotation(0.03, fill_mode="constant", fill_value=0.0),
            layers.RandomTranslation(0.06, 0.06, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom(0.07, fill_mode="constant", fill_value=0.0),
        ],
        name="air_writing_augmentation",
    )


def plot_training_history(history, results_dir: Path) -> None:
    """Save accuracy.png and loss.png charts using Matplotlib."""
    epochs = range(1, len(history.history["accuracy"]) + 1)

    # Accuracy graph
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["accuracy"], "o-", label="Training Accuracy", linewidth=2)
    plt.plot(epochs, history.history["val_accuracy"], "s-", label="Validation Accuracy", linewidth=2)
    plt.title("CNN Model Accuracy (EMNIST ByClass: 0-9, A-Z, a-z)", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.02)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="lower right")
    plt.tight_layout()
    acc_path = results_dir / "accuracy.png"
    plt.savefig(acc_path, dpi=150)
    plt.close()
    print(f"[OK] Saved accuracy graph: {acc_path}")

    # Loss graph
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["loss"], "o-", label="Training Loss", linewidth=2)
    plt.plot(epochs, history.history["val_loss"], "s-", label="Validation Loss", linewidth=2)
    plt.title("CNN Model Loss (EMNIST ByClass: 0-9, A-Z, a-z)", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Sparse Categorical Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="upper right")
    plt.tight_layout()
    loss_path = results_dir / "loss.png"
    plt.savefig(loss_path, dpi=150)
    plt.close()
    print(f"[OK] Saved loss graph: {loss_path}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    """Save normalized 62x62 confusion matrix heatmap for evaluation."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(18, 16))
    im = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title("Normalized Confusion Matrix (62 Classes: 0-9, A-Z, a-z)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Character")
    ax.set_ylabel("True Character")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASSES, fontsize=6.5)
    ax.set_yticklabels(CLASSES, fontsize=6.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[OK] Saved confusion matrix: {out_path}")


def plot_per_character_accuracy(cm_norm: np.ndarray, results_dir: Path) -> None:
    """Save per-character accuracy CSV and horizontal bar chart for all 62 classes."""
    per_cls_acc = np.diag(cm_norm)
    csv_path = results_dir / "per_character_accuracy.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("class_index,character,accuracy,accuracy_pct\n")
        for idx, ch in enumerate(CLASSES):
            acc = float(per_cls_acc[idx])
            f.write(f"{idx},{ch},{acc:.6f},{acc * 100:.2f}\n")
    print(f"[OK] Saved per-character accuracy CSV: {csv_path}")

    order = np.argsort(per_cls_acc)
    labels_sorted = [CLASSES[i] for i in order]
    vals_sorted = per_cls_acc[order] * 100.0
    colors = ["#22c55e" if v >= 85 else ("#f59e0b" if v >= 60 else "#ef4444") for v in vals_sorted]

    fig, ax = plt.subplots(figsize=(10, 14))
    ax.barh(range(NUM_CLASSES), vals_sorted, color=colors, edgecolor="none")
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels(labels_sorted, fontsize=8, fontweight="bold")
    ax.set_xlim(0, 102)
    ax.set_xlabel("Recall / Per-Character Accuracy (%)")
    ax.set_title("Per-Character Recognition Accuracy (EMNIST ByClass: 62 Classes)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    chart_path = results_dir / "per_character_accuracy.png"
    fig.savefig(chart_path, dpi=140)
    plt.close(fig)
    print(f"[OK] Saved per-character accuracy chart: {chart_path}")


def save_model_comparison(new_metrics: dict, results_dir: Path) -> None:
    """Compare optimized model against saved baseline metrics if available."""
    baseline_path = results_dir / "baseline_metrics.json"
    if not baseline_path.exists():
        return
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except Exception:
        return

    comparison = {
        "baseline": {
            "best_val_accuracy": baseline.get("best_val_accuracy"),
            "test_accuracy": baseline.get("test_accuracy"),
            "balanced_test_accuracy": baseline.get("balanced_test_accuracy"),
            "test_loss": baseline.get("test_loss"),
            "train_samples": baseline.get("train_samples"),
            "epochs_run": baseline.get("epochs_run"),
        },
        "optimized": {
            "best_val_accuracy": new_metrics.get("best_val_accuracy"),
            "test_accuracy": new_metrics.get("test_accuracy"),
            "balanced_test_accuracy": new_metrics.get("balanced_test_accuracy"),
            "test_loss": new_metrics.get("test_loss"),
            "train_samples": new_metrics.get("train_samples"),
            "epochs_run": new_metrics.get("epochs_run"),
            "total_params": new_metrics.get("total_params"),
        },
        "delta": {
            "val_accuracy_pp": (new_metrics["best_val_accuracy"] - baseline["best_val_accuracy"]) * 100.0,
            "test_accuracy_pp": (new_metrics["test_accuracy"] - baseline["test_accuracy"]) * 100.0,
            "balanced_accuracy_pp": (new_metrics["balanced_test_accuracy"] - baseline["balanced_test_accuracy"]) * 100.0,
            "test_loss_delta": new_metrics["test_loss"] - baseline["test_loss"],
        },
    }
    comp_json = results_dir / "model_comparison.json"
    comp_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    lines = [
        "Baseline vs Optimized 62-Class CNN Comparison",
        "=" * 52,
        f"Validation Accuracy : {baseline['best_val_accuracy']*100:6.2f}%  ->  {new_metrics['best_val_accuracy']*100:6.2f}%  ({comparison['delta']['val_accuracy_pp']:+.2f} pp)",
        f"Overall Test Acc    : {baseline['test_accuracy']*100:6.2f}%  ->  {new_metrics['test_accuracy']*100:6.2f}%  ({comparison['delta']['test_accuracy_pp']:+.2f} pp)",
        f"Balanced Macro Acc  : {baseline['balanced_test_accuracy']*100:6.2f}%  ->  {new_metrics['balanced_test_accuracy']*100:6.2f}%  ({comparison['delta']['balanced_accuracy_pp']:+.2f} pp)",
        f"Test Loss           : {baseline['test_loss']:6.4f}   ->  {new_metrics['test_loss']:6.4f}   ({comparison['delta']['test_loss_delta']:+.4f})",
        f"Train Samples       : {baseline['train_samples']:,} -> {new_metrics['train_samples']:,}",
        f"Optimized Params    : {new_metrics.get('total_params', 0):,}",
    ]
    comp_txt = results_dir / "model_comparison.txt"
    comp_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def train(
    epochs: int = 12,
    batch_size: int = 256,
    val_split: float = 0.12,
    max_per_class: int = 2000,
) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow import keras

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)

    print("=" * 64)
    print("  AI-Based Real-Time Air Writing Recognition - 62-Class CNN")
    print("=" * 64)

    # 1. Load & prepare dataset
    files = ensure_emnist_files()
    x_full, y_full, x_test, y_test = load_emnist_62_classes(
        files, max_train_per_class=max_per_class
    )

    # Stratified train/validation split
    x_train, x_val, y_train, y_val = train_test_split(
        x_full, y_full, test_size=val_split, random_state=42, stratify=y_full
    )
    print(
        f"Split -> Train: {len(x_train):,} | Val: {len(x_val):,} | Test: {len(x_test):,}"
    )

    # Save visual check of upright samples
    save_sample_grid(x_train, y_train, RESULTS_DIR / "sample_emnist_characters.png")

    # 2. Build tf.data pipeline with on-the-fly augmentation for training only
    augmenter = build_data_augmentation()
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=min(20000, len(x_train)), seed=42)
        .batch(batch_size)
        .map(lambda bx, by: (augmenter(bx, training=True), by), num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    # 3. Build CNN model
    model = build_cnn_model()
    model.summary()

    # 4. Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_OUTPUT_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    # 5. Train
    print(f"\nStarting CNN training for up to {epochs} epochs (batch_size={batch_size})...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # 6. Evaluate best model on full unseen test set
    best_model = keras.models.load_model(MODEL_OUTPUT_PATH)
    test_loss, test_acc = best_model.evaluate(x_test, y_test, batch_size=512, verbose=0)

    y_pred = np.argmax(best_model.predict(x_test, batch_size=512, verbose=0), axis=1)
    cm_norm = confusion_matrix(y_test, y_pred, normalize="true")
    balanced_test_acc = float(np.mean(np.diag(cm_norm)))

    print(
        f"\n[RESULT] Test Accuracy: {test_acc * 100:.2f}% | "
        f"Balanced (Macro) Accuracy: {balanced_test_acc * 100:.2f}% | "
        f"Test Loss: {test_loss:.4f}"
    )

    report = classification_report(y_test, y_pred, target_names=CLASSES, digits=3)
    print("\nClassification Report (0-9, A-Z, a-z):")
    print(report)

    report_path = RESULTS_DIR / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"[OK] Saved classification report: {report_path}")

    # 7. Save graphs, per-character accuracy, and metrics
    plot_training_history(history, RESULTS_DIR)
    plot_confusion_matrix(y_test, y_pred, RESULTS_DIR / "confusion_matrix.png")
    plot_per_character_accuracy(cm_norm, RESULTS_DIR)

    metrics = {
        "architecture": best_model.name,
        "total_params": int(best_model.count_params()),
        "dataset": f"EMNIST-{EMNIST_SPLIT} (all 62 classes: 0-9, A-Z, a-z; capped {max_per_class}/class train)",
        "num_classes": NUM_CLASSES,
        "classes": CLASSES,
        "max_train_per_class": int(max_per_class),
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
        "epochs_run": len(history.history["accuracy"]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "test_accuracy": float(test_acc),
        "balanced_test_accuracy": balanced_test_acc,
        "test_loss": float(test_loss),
        "model_path": str(MODEL_OUTPUT_PATH),
    }
    metrics_path = RESULTS_DIR / "training_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[OK] Saved metrics summary: {metrics_path}")
    print(f"[OK] Saved best CNN model:  {MODEL_OUTPUT_PATH}")
    save_model_comparison(metrics, RESULTS_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the 62-class CNN model on EMNIST ByClass (0-9, A-Z, a-z)."
    )
    parser.add_argument("--epochs", type=int, default=12, help="Maximum training epochs (default: 12)")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size (default: 256)")
    parser.add_argument(
        "--val-split", type=float, default=0.12, help="Validation split fraction (default: 0.12)"
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=2000,
        help="Max training samples per class for balanced training (0 = use all, default: 2000)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_split=args.val_split,
        max_per_class=args.max_per_class,
    )
