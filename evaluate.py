"""
FreshVision AI - Model Evaluation Script

Evaluates the trained EfficientNet-B0 model against the held-out test set
(dataset/test/) and computes real:
    - Overall accuracy
    - Macro & weighted Precision, Recall, and F1-score
    - Per-class classification report
    - Confusion matrix heatmap PNG
    - Per-class F1-score bar chart PNG
    - outputs/evaluation_metrics.json

Never fabricates metrics: exits with an actionable error if the trained model
or test dataset is missing.

Usage:
    python evaluate.py
"""

from __future__ import annotations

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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config
from download_dataset import count_split_images, print_manual_instructions


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    """Save a crisp normalized + raw-count confusion matrix figure."""
    n = len(class_names)
    fig_size = max(8.0, n * 0.55)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1))

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Greens", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall")

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)

    # Annotate counts inside each cell when matrix is readable
    if n <= 24:
        for i in range(n):
            for j in range(n):
                val = cm[i, j]
                color = "white" if cm_norm[i, j] > 0.55 else "#0f172a"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=7.5)

    ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=10, fontweight="bold")
    ax.set_title("FreshVision AI — Test Set Confusion Matrix", fontsize=13, fontweight="bold", color="#064e3b")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_per_class_f1_chart(report: dict[str, Any], class_names: list[str], out_path: Path) -> None:
    """Save a horizontal bar chart of per-class F1-scores."""
    scores = [float(report.get(cls, {}).get("f1-score", 0.0)) for cls in class_names]
    order = np.argsort(scores)
    sorted_names = [class_names[i] for i in order]
    sorted_scores = [scores[i] for i in order]

    fig, ax = plt.subplots(figsize=(9, max(4.5, len(class_names) * 0.34)))
    colors = ["#15803d" if s >= 0.85 else "#d97706" if s >= 0.65 else "#dc2626" for s in sorted_scores]
    ax.barh(sorted_names, sorted_scores, color=colors)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-Score")
    ax.set_title("FreshVision AI — Per-Class F1-Score (Test Set)", fontsize=12, fontweight="bold", color="#064e3b")
    for idx, score in enumerate(sorted_scores):
        ax.text(min(score + 0.015, 1.0), idx, f"{score:.2f}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate() -> dict[str, Any]:
    import tensorflow as tf

    if not config.MODEL_PATH.exists() or not config.CLASS_NAMES_PATH.exists():
        print(f"\n[ERROR] Trained model not found at {config.MODEL_PATH}.")
        print("Run `python train.py` first before running evaluation.")
        sys.exit(1)

    test_counts = count_split_images(config.TEST_DIR)
    if sum(test_counts.values()) < 2 or len(test_counts) < 2:
        print(f"\n[ERROR] Test dataset missing or insufficient at {config.TEST_DIR}.")
        print_manual_instructions()
        sys.exit(1)

    with config.CLASS_NAMES_PATH.open("r", encoding="utf-8") as fh:
        class_names: list[str] = json.load(fh)

    print(f"Loading model: {config.MODEL_PATH}")
    model = tf.keras.models.load_model(str(config.MODEL_PATH), compile=False)

    print(f"Loading test dataset from: {config.TEST_DIR}")
    test_ds = tf.keras.utils.image_dataset_from_directory(
        config.TEST_DIR,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )

    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    for batch_images, batch_labels in test_ds:
        probs = model.predict(batch_images, verbose=0)
        y_true_list.append(batch_labels.numpy())
        y_pred_list.append(np.argmax(probs, axis=1))

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)

    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weight, r_weight, f1_weight, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    labels_idx = list(range(len(class_names)))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    cm_path = config.GRAPHS_DIR / "confusion_matrix.png"
    f1_path = config.GRAPHS_DIR / "per_class_f1.png"
    save_confusion_matrix(cm, class_names, cm_path)
    save_per_class_f1_chart(report_dict, class_names, f1_path)

    metrics = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_test_samples": int(len(y_true)),
        "num_classes": len(class_names),
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(p_weight), 4),
        "recall_weighted": round(float(r_weight), 4),
        "f1_weighted": round(float(f1_weight), 4),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "confusion_matrix_plot": str(cm_path),
        "per_class_f1_plot": str(f1_path),
    }

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with config.EVALUATION_METRICS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print("\n" + "=" * 64)
    print("FreshVision AI — Evaluation Results (Test Set)")
    print("=" * 64)
    print(f"  Samples Evaluated : {len(y_true)}")
    print(f"  Accuracy          : {acc * 100:.2f}%")
    print(f"  Precision (Macro) : {p_macro * 100:.2f}%")
    print(f"  Recall    (Macro) : {r_macro * 100:.2f}%")
    print(f"  F1-Score  (Macro) : {f1_macro * 100:.2f}%")
    print(f"  F1-Score (Weight) : {f1_weight * 100:.2f}%")
    print("\n" + report_text)
    print(f"Saved metrics JSON    : {config.EVALUATION_METRICS_PATH}")
    print(f"Saved confusion matrix: {cm_path}")
    print(f"Saved per-class F1    : {f1_path}")
    print("=" * 64 + "\n")
    return metrics


def main() -> None:
    evaluate()


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
