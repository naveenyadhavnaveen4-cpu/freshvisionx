"""
FreshVision AI - Two-Stage EfficientNet-B0 Transfer Learning Pipeline

Stage 1: Freeze the pretrained EfficientNet-B0 backbone and train the custom
         classification head.
Stage 2: Unfreeze the top layers of EfficientNet-B0 (keeping BatchNorm frozen
         for stability) and fine-tune end-to-end with a low learning rate.

Outputs saved:
    - model/freshvision_efficientnetb0.keras
    - model/class_names.json
    - model/training_history.json
    - model/model_metadata.json
    - outputs/graphs/training_curves.png
    - outputs/graphs/class_distribution.png

Usage:
    python train.py
    python train.py --stage1-epochs 12 --stage2-epochs 12 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from download_dataset import count_split_images, print_manual_instructions


def verify_dataset() -> tuple[list[str], dict[str, int], dict[str, int]]:
    """Verify train & validation directories exist and contain valid images."""
    train_counts = count_split_images(config.TRAIN_DIR)
    val_counts = count_split_images(config.VALIDATION_DIR)

    if len(train_counts) < 2:
        print("\n[ERROR] Training dataset is missing or contains fewer than 2 classes.")
        print(f"Expected class subfolders inside: {config.TRAIN_DIR}")
        print_manual_instructions()
        sys.exit(1)

    if len(val_counts) < 2:
        print("\n[ERROR] Validation dataset is missing or contains fewer than 2 classes.")
        print(f"Expected class subfolders inside: {config.VALIDATION_DIR}")
        print_manual_instructions()
        sys.exit(1)

    train_classes = sorted(train_counts.keys())
    val_classes = sorted(val_counts.keys())
    if train_classes != val_classes:
        missing_in_val = sorted(set(train_classes) - set(val_classes))
        extra_in_val = sorted(set(val_classes) - set(train_classes))
        print(
            "\n[WARNING] Class folders differ slightly between train and validation!\n"
            f"  Missing in validation: {missing_in_val}\n"
            f"  Extra in validation:   {extra_in_val}"
        )

    return train_classes, train_counts, val_counts


def save_class_distribution_plot(train_counts: dict[str, int], val_counts: dict[str, int]) -> Path:
    """Save a bar chart showing image counts per class across train & validation."""
    classes = sorted(train_counts.keys())
    tr_vals = [train_counts.get(c, 0) for c in classes]
    va_vals = [val_counts.get(c, 0) for c in classes]

    x = np.arange(len(classes))
    width = 0.42

    fig, ax = plt.subplots(figsize=(max(10, len(classes) * 0.62), 5.5))
    ax.bar(x - width / 2, tr_vals, width, label="Train", color="#15803d")
    ax.bar(x + width / 2, va_vals, width, label="Validation", color="#86efac", edgecolor="#166534")
    ax.set_title("FreshVision AI — Dataset Class Distribution", fontsize=13, fontweight="bold", color="#064e3b")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8.5)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    config.GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.GRAPHS_DIR / "class_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_training_curves(history_dict: dict[str, list[float]], stage1_len: int) -> Path:
    """Plot combined Stage 1 + Stage 2 accuracy and loss curves."""
    epochs = range(1, len(history_dict["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Accuracy subplot
    ax = axes[0]
    ax.plot(epochs, history_dict["accuracy"], color="#15803d", linewidth=2, label="Train Accuracy")
    ax.plot(epochs, history_dict["val_accuracy"], color="#0d9488", linewidth=2, linestyle="--", label="Val Accuracy")
    if 0 < stage1_len < len(history_dict["accuracy"]):
        ax.axvline(stage1_len + 0.5, color="#dc2626", linestyle=":", linewidth=1.6, label="Fine-Tuning Start")
    ax.set_title("Training & Validation Accuracy", fontsize=12, fontweight="bold", color="#064e3b")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

    # Loss subplot
    ax = axes[1]
    ax.plot(epochs, history_dict["loss"], color="#15803d", linewidth=2, label="Train Loss")
    ax.plot(epochs, history_dict["val_loss"], color="#f59e0b", linewidth=2, linestyle="--", label="Val Loss")
    if 0 < stage1_len < len(history_dict["loss"]):
        ax.axvline(stage1_len + 0.5, color="#dc2626", linestyle=":", linewidth=1.6, label="Fine-Tuning Start")
    ax.set_title("Training & Validation Loss", fontsize=12, fontweight="bold", color="#064e3b")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

    fig.suptitle("FreshVision AI — EfficientNet-B0 Two-Stage Training History", fontsize=14, fontweight="bold", color="#064e3b")
    fig.tight_layout()

    config.GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.GRAPHS_DIR / "training_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def build_datasets(batch_size: int, image_size: tuple[int, int]):
    """Load train and validation tf.data pipelines with augmentation."""
    import tensorflow as tf

    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.TRAIN_DIR,
        labels="inferred",
        label_mode="categorical",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        seed=config.RANDOM_SEED,
    )
    class_names = list(train_ds.class_names)

    # Ensure validation directory has matching class names so indices align strictly
    val_ds = tf.keras.utils.image_dataset_from_directory(
        config.VALIDATION_DIR,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    # EfficientNet-B0 expects float32 pixel values in [0, 255]
    # Data augmentation applied only to the training stream
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.12),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.12),
            tf.keras.layers.RandomBrightness(0.10),
        ],
        name="data_augmentation",
    )

    autotune = tf.data.AUTOTUNE

    def _augment(x, y):
        return augmentation(x, training=True), y

    train_ds = train_ds.map(_augment, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    return train_ds, val_ds, class_names


def build_efficientnet_model(num_classes: int, weights: str | None = "imagenet"):
    """Build EfficientNet-B0 transfer learning model with a regularized head."""
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import EfficientNetB0

    inputs = layers.Input(shape=config.INPUT_SHAPE, name="input_image")

    base_model = EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=config.INPUT_SHAPE,
    )
    base_model.trainable = False  # Stage 1: freeze pretrained backbone

    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(config.DROPOUT_RATE_1, name="head_dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="head_dense_256")(x)
    x = layers.Dropout(config.DROPOUT_RATE_2, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="FreshVision_EfficientNetB0")
    return model, base_model


def compute_class_weights(class_names: list[str], train_counts: dict[str, int]) -> dict[int, float]:
    """Balanced class weights to handle uneven sample counts across classes."""
    total = sum(train_counts.get(c, 0) for c in class_names)
    num_classes = len(class_names)
    weights: dict[int, float] = {}
    for idx, cls in enumerate(class_names):
        count = max(1, train_counts.get(cls, 1))
        weights[idx] = float(total / (num_classes * count))
    return weights


def merge_histories(h1: dict[str, list[float]], h2: dict[str, list[float]]) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {}
    for key in set(h1.keys()).union(h2.keys()):
        merged[key] = [float(v) for v in h1.get(key, [])] + [float(v) for v in h2.get(key, [])]
    return merged


def train(
    stage1_epochs: int = config.STAGE1_EPOCHS,
    stage2_epochs: int = config.STAGE2_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    unfreeze_layers: int = config.UNFREEZE_LAYERS,
    weights: str | None = "imagenet",
) -> dict[str, Any]:
    """Execute complete two-stage training and save all artifacts."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(config.RANDOM_SEED)

    _, train_counts, val_counts = verify_dataset()
    save_class_distribution_plot(train_counts, val_counts)

    print(f"\n[1/5] Loading datasets (batch_size={batch_size}, image_size={config.IMAGE_SIZE})...")
    train_ds, val_ds, class_names = build_datasets(batch_size, config.IMAGE_SIZE)
    num_classes = len(class_names)
    class_weights = compute_class_weights(class_names, train_counts)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with config.CLASS_NAMES_PATH.open("w", encoding="utf-8") as fh:
        json.dump(class_names, fh, indent=2)

    print(f"Detected {num_classes} classes: {class_names}")

    print(f"\n[2/5] Building EfficientNet-B0 model (weights={weights})...")
    model, base_model = build_efficientnet_model(num_classes, weights=weights)

    # ---- Stage 1: Train classification head ----
    print(f"\n[3/5] Stage 1 — Training classification head for up to {stage1_epochs} epochs...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.STAGE1_LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    best_checkpoint = str(config.MODEL_PATH)
    s1_callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_checkpoint,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history_s1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        class_weight=class_weights,
        callbacks=s1_callbacks,
    )
    h1_dict = history_s1.history

    # Track best val_accuracy from stage 1 so stage 2 only overwrites if improved
    best_s1_val_acc = max(h1_dict.get("val_accuracy", [0.0])) if h1_dict.get("val_accuracy") else 0.0

    # ---- Stage 2: Fine-tune top pretrained layers ----
    h2_dict: dict[str, list[float]] = {}
    if stage2_epochs > 0:
        print(
            f"\n[4/5] Stage 2 — Unfreezing top {unfreeze_layers} backbone layers "
            f"(keeping BatchNormalization frozen) and fine-tuning for up to {stage2_epochs} epochs..."
        )
        base_model.trainable = True
        total_base_layers = len(base_model.layers)
        freeze_until = max(0, total_base_layers - unfreeze_layers)
        for i, layer in enumerate(base_model.layers):
            if i < freeze_until or isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config.STAGE2_LEARNING_RATE),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        s2_ckpt_kwargs: dict[str, Any] = {
            "filepath": best_checkpoint,
            "monitor": "val_accuracy",
            "mode": "max",
            "save_best_only": True,
            "verbose": 1,
        }
        if Path(best_checkpoint).exists() and best_s1_val_acc > 0.0:
            s2_ckpt_kwargs["initial_value_threshold"] = best_s1_val_acc

        s2_callbacks = [
            tf.keras.callbacks.ModelCheckpoint(**s2_ckpt_kwargs),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.3,
                patience=2,
                min_lr=1e-7,
                verbose=1,
            ),
        ]

        history_s2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=stage2_epochs,
            class_weight=class_weights,
            callbacks=s2_callbacks,
        )
        h2_dict = history_s2.history

    # Save final model if checkpoint wasn't triggered (e.g., 1-epoch sanity runs)
    if not Path(best_checkpoint).exists():
        model.save(best_checkpoint)

    # ---- Save history, metadata, and graphs ----
    print("\n[5/5] Saving training history, metadata, and graphs...")
    merged = merge_histories(h1_dict, h2_dict)
    stage1_len = len(h1_dict.get("accuracy", []))

    history_payload = {
        "stage1_epochs_completed": stage1_len,
        "stage2_epochs_completed": len(h2_dict.get("accuracy", [])),
        "history": merged,
    }
    with config.TRAINING_HISTORY_PATH.open("w", encoding="utf-8") as fh:
        json.dump(history_payload, fh, indent=2)

    best_val_acc = max(merged.get("val_accuracy", [0.0])) if merged.get("val_accuracy") else 0.0
    final_train_acc = merged.get("accuracy", [0.0])[-1] if merged.get("accuracy") else 0.0
    best_val_loss = min(merged.get("val_loss", [0.0])) if merged.get("val_loss") else 0.0

    metadata = {
        "model_name": config.APP_NAME,
        "model_version": f"EfficientNet-B0 v{config.APP_VERSION}",
        "architecture": "EfficientNet-B0",
        "weights_init": weights,
        "input_shape": list(config.INPUT_SHAPE),
        "num_classes": num_classes,
        "class_names": class_names,
        "train_images": sum(train_counts.values()),
        "validation_images": sum(val_counts.values()),
        "stage1_epochs": stage1_len,
        "stage2_epochs": len(h2_dict.get("accuracy", [])),
        "batch_size": batch_size,
        "unfreeze_layers": unfreeze_layers,
        "final_train_accuracy": round(float(final_train_acc), 4),
        "best_val_accuracy": round(float(best_val_acc), 4),
        "best_val_loss": round(float(best_val_loss), 4),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with config.MODEL_METADATA_PATH.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    curves_path = save_training_curves(merged, stage1_len)

    print("\n" + "=" * 64)
    print("Training Complete!")
    print(f"  Saved model      : {config.MODEL_PATH}")
    print(f"  Class names      : {config.CLASS_NAMES_PATH}")
    print(f"  History JSON     : {config.TRAINING_HISTORY_PATH}")
    print(f"  Training curves  : {curves_path}")
    print(f"  Best Val Accuracy: {best_val_acc * 100:.2f}%")
    print(f"  Best Val Loss    : {best_val_loss:.4f}")
    print("  Next step        : python evaluate.py")
    print("=" * 64 + "\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FreshVision AI EfficientNet-B0 Model")
    parser.add_argument("--stage1-epochs", type=int, default=config.STAGE1_EPOCHS)
    parser.add_argument("--stage2-epochs", type=int, default=config.STAGE2_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--unfreeze-layers", type=int, default=config.UNFREEZE_LAYERS)
    parser.add_argument(
        "--no-imagenet",
        action="store_true",
        help="Initialize without ImageNet weights (offline debugging only)",
    )
    args = parser.parse_args()

    train(
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        unfreeze_layers=args.unfreeze_layers,
        weights=None if args.no_imagenet else "imagenet",
    )


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
