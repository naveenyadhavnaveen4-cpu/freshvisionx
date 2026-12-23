"""
FreshVision AI - Prediction Engine & Class Parsing
Loads the trained EfficientNet-B0 Keras model, caches it safely, parses
produce/freshness labels from arbitrary dataset naming schemes, and produces
structured predictions with confidence scores and human-readable explanations.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import config
from utils.preprocessing import preprocess_for_efficientnet


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained model artifact or class labels are missing."""


class ModelLoadError(RuntimeError):
    """Raised when the model file exists but cannot be loaded or validated."""


class _ModelCache:
    """Thread-safe lazy cache for the trained Keras model and metadata."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any | None = None
        self._model_mtime: float | None = None
        self._class_names: list[str] = []
        self._metadata: dict[str, Any] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._model = None
            self._model_mtime = None
            self._class_names = []
            self._metadata = {}

    def get(self) -> tuple[Any, list[str], dict[str, Any]]:
        model_path = Path(config.MODEL_PATH)
        class_path = Path(config.CLASS_NAMES_PATH)

        if not model_path.exists():
            raise ModelNotFoundError(
                "No trained FreshVision AI model was found at "
                f"'{model_path.name}'. Please download the dataset and run "
                "`python train.py` to train and save the EfficientNet-B0 model."
            )

        if not class_path.exists():
            raise ModelNotFoundError(
                f"Class label mapping file '{class_path.name}' is missing. "
                "Re-run `python train.py` to regenerate model artifacts."
            )

        current_mtime = model_path.stat().st_mtime
        with self._lock:
            if self._model is not None and self._model_mtime == current_mtime:
                return self._model, list(self._class_names), dict(self._metadata)

            try:
                with class_path.open("r", encoding="utf-8") as fh:
                    raw_classes = json.load(fh)
                if not isinstance(raw_classes, list) or not raw_classes:
                    raise ModelLoadError("class_names.json must be a non-empty JSON list.")
                class_names = [str(c) for c in raw_classes]
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(f"Failed to read class_names.json: {exc}") from exc

            metadata: dict[str, Any] = {}
            if config.MODEL_METADATA_PATH.exists():
                try:
                    with config.MODEL_METADATA_PATH.open("r", encoding="utf-8") as fh:
                        metadata = json.load(fh)
                except Exception:
                    metadata = {}

            try:
                import tensorflow as tf

                model = tf.keras.models.load_model(str(model_path), compile=False)
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load Keras model '{model_path.name}': {exc}"
                ) from exc

            self._model = model
            self._model_mtime = current_mtime
            self._class_names = class_names
            self._metadata = metadata
            return self._model, list(self._class_names), dict(self._metadata)


_cache = _ModelCache()


def invalidate_model_cache() -> None:
    """Force reloading the model on next prediction."""
    _cache.invalidate()


def get_model_status() -> dict[str, Any]:
    """Return status metadata about the trained model for UI banners & health checks."""
    model_path = Path(config.MODEL_PATH)
    class_path = Path(config.CLASS_NAMES_PATH)
    exists = model_path.exists() and class_path.exists()

    class_names: list[str] = []
    if class_path.exists():
        try:
            with class_path.open("r", encoding="utf-8") as fh:
                loaded_classes = json.load(fh)
            if isinstance(loaded_classes, list):
                class_names = [str(c) for c in loaded_classes]
        except Exception:
            class_names = []

    metadata: dict[str, Any] = {}
    if config.MODEL_METADATA_PATH.exists():
        try:
            with config.MODEL_METADATA_PATH.open("r", encoding="utf-8") as fh:
                metadata = json.load(fh)
        except Exception:
            metadata = {}

    eval_metrics: dict[str, Any] = {}
    if config.EVALUATION_METRICS_PATH.exists():
        try:
            with config.EVALUATION_METRICS_PATH.open("r", encoding="utf-8") as fh:
                eval_metrics = json.load(fh)
        except Exception:
            eval_metrics = {}

    return {
        "ready": exists,
        "model_path": str(model_path),
        "model_exists": model_path.exists(),
        "class_names_exists": class_path.exists(),
        "num_classes": len(class_names),
        "class_names": class_names,
        "metadata": metadata,
        "evaluation_metrics": eval_metrics,
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2)
        if model_path.exists()
        else None,
    }


def load_trained_model() -> tuple[Any, list[str], dict[str, Any]]:
    """Return cached (model, class_names, metadata)."""
    return _cache.get()


_PRODUCE_ALIASES: dict[str, str] = {
    "apples": "Apple",
    "apple": "Apple",
    "bananas": "Banana",
    "banana": "Banana",
    "oranges": "Orange",
    "orange": "Orange",
    "mangos": "Mango",
    "mangoes": "Mango",
    "mango": "Mango",
    "strawberries": "Strawberry",
    "strawberry": "Strawberry",
    "potatoes": "Potato",
    "potato": "Potato",
    "cucumbers": "Cucumber",
    "cucumber": "Cucumber",
    "carrots": "Carrot",
    "carrot": "Carrot",
    "tomatoes": "Tomato",
    "tomato": "Tomato",
    "bellpepper": "Bell Pepper",
    "bellpeppers": "Bell Pepper",
    "bell pepper": "Bell Pepper",
    "capsicum": "Bell Pepper",
    "bittergourd": "Bitter Gourd",
    "okra": "Okra",
    "grapes": "Grape",
    "grape": "Grape",
    "pears": "Pear",
    "pear": "Pear",
    "peaches": "Peach",
    "peach": "Peach",
    "pomegranates": "Pomegranate",
    "pomegranate": "Pomegranate",
    "guavas": "Guava",
    "guava": "Guava",
    "lemons": "Lemon",
    "lemon": "Lemon",
    "onions": "Onion",
    "onion": "Onion",
    "cabbages": "Cabbage",
    "cabbage": "Cabbage",
}


def parse_class_label(raw_label: str) -> tuple[str, str]:
    """
    Parse a dataset class folder name into (produce_name, freshness_status).

    Supports naming conventions such as:
      - `fresh_apple` / `rotten_bell_pepper`
      - `Fresh Apple` / `Rotten Tomato`
      - `freshapples` / `rottenbanana`
      - `FreshApple` / `RottenCucumber`
      - `apple_fresh` / `tomato_rotten`
    """
    cleaned = raw_label.strip()
    lower_spaced = re.sub(r"[_\-]+", " ", cleaned)
    # Split camelCase like FreshBellPepper -> Fresh Bell Pepper
    lower_spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", lower_spaced).lower().strip()

    freshness = "Unknown"
    produce_raw = lower_spaced

    fresh_tokens = ("fresh", "healthy", "good", "ripe")
    rotten_tokens = ("rotten", "spoiled", "stale", "bad", "decayed", "moldy", "mouldy")
    concat_fresh = ("fresh", "healthy", "ripe")
    concat_rotten = ("rotten", "spoiled", "stale", "decayed", "moldy", "mouldy")

    for tok in fresh_tokens:
        if lower_spaced.startswith(tok + " "):
            freshness = "Fresh"
            produce_raw = lower_spaced[len(tok) :].strip()
            break
        if lower_spaced.endswith(" " + tok):
            freshness = "Fresh"
            produce_raw = lower_spaced[: -len(tok)].strip()
            break
        if tok in concat_fresh and lower_spaced.startswith(tok) and len(lower_spaced) > len(tok):
            freshness = "Fresh"
            produce_raw = lower_spaced[len(tok) :].strip()
            break

    if freshness == "Unknown":
        for tok in rotten_tokens:
            if lower_spaced.startswith(tok + " "):
                freshness = "Rotten"
                produce_raw = lower_spaced[len(tok) :].strip()
                break
            if lower_spaced.endswith(" " + tok):
                freshness = "Rotten"
                produce_raw = lower_spaced[: -len(tok)].strip()
                break
            if tok in concat_rotten and lower_spaced.startswith(tok) and len(lower_spaced) > len(tok):
                freshness = "Rotten"
                produce_raw = lower_spaced[len(tok) :].strip()
                break

    compact = re.sub(r"\s+", "", produce_raw)
    if produce_raw in _PRODUCE_ALIASES:
        produce_name = _PRODUCE_ALIASES[produce_raw]
    elif compact in _PRODUCE_ALIASES:
        produce_name = _PRODUCE_ALIASES[compact]
    else:
        produce_name = produce_raw.title() if produce_raw else cleaned.title()

    return produce_name, freshness


def build_explanation(
    produce_name: str,
    freshness: str,
    confidence: float,
    top_predictions: list[dict[str, Any]],
) -> str:
    """Create a clear, honest natural-language explanation of the prediction."""
    pct = confidence * 100.0

    if pct >= 85.0:
        certainty = "high confidence"
    elif pct >= 60.0:
        certainty = "moderate confidence"
    else:
        certainty = "low confidence"

    if freshness == "Fresh":
        visual_note = (
            f"The visual patterns most strongly match healthy, intact {produce_name.lower()} "
            "surfaces (consistent color, texture, and absence of prominent spoilage cues)."
        )
    elif freshness == "Rotten":
        visual_note = (
            f"The model detected surface indicators associated with spoilage or decay in "
            f"{produce_name.lower()} (such as discoloration, bruising, darkening, or irregular texture)."
        )
    else:
        visual_note = (
            f"The model matched this sample to class '{produce_name}' based on learned surface "
            "features."
        )

    runner_up_note = ""
    if len(top_predictions) >= 2:
        alt = top_predictions[1]
        runner_up_note = (
            f" The second closest class was {alt['produce']} ({alt['freshness']}) "
            f"at {alt['confidence_pct']:.1f}%."
        )

    low_conf_warning = ""
    if pct < 60.0:
        low_conf_warning = (
            " Because confidence is below 60%, consider retaking the photo in bright, even "
            "lighting with the produce centered against a plain background."
        )

    return (
        f"Predicted as {freshness} {produce_name} with {certainty} ({pct:.1f}%). "
        f"{visual_note}{runner_up_note}{low_conf_warning}"
    )


def predict_image(
    pil_image: Image.Image,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Run EfficientNet-B0 inference on a PIL RGB image.

    Returns a dictionary containing predicted class, parsed produce & freshness,
    confidence, top-K breakdown, explanation, and the preprocessed batch tensor
    (so Grad-CAM can reuse it without redundant resizing).
    """
    model, class_names, metadata = load_trained_model()
    img_batch, _ = preprocess_for_efficientnet(pil_image, target_size=config.IMAGE_SIZE)

    preds = model.predict(img_batch, verbose=0)
    probs = np.asarray(preds[0], dtype=np.float64)

    # Ensure numerical validity
    if probs.ndim != 1 or len(probs) != len(class_names):
        raise ModelLoadError(
            f"Model output dimension ({len(probs)}) does not match "
            f"class_names.json length ({len(class_names)})."
        )

    # If model output does not sum closely to 1 (e.g., logits), apply softmax
    prob_sum = float(np.sum(probs))
    if not (0.95 <= prob_sum <= 1.05):
        shifted = probs - np.max(probs)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals)

    order = np.argsort(probs)[::-1]
    best_idx = int(order[0])
    best_label = class_names[best_idx]
    best_conf = float(probs[best_idx])
    produce_name, freshness = parse_class_label(best_label)

    top_predictions: list[dict[str, Any]] = []
    for idx in order[: min(top_k, len(class_names))]:
        raw = class_names[int(idx)]
        prod, fr = parse_class_label(raw)
        conf = float(probs[int(idx)])
        top_predictions.append(
            {
                "index": int(idx),
                "raw_label": raw,
                "produce": prod,
                "freshness": fr,
                "confidence": round(conf, 6),
                "confidence_pct": round(conf * 100.0, 2),
            }
        )

    # Aggregate total probability for Fresh vs Rotten across all classes
    fresh_prob = 0.0
    rotten_prob = 0.0
    for i, raw in enumerate(class_names):
        _, fr = parse_class_label(raw)
        if fr == "Fresh":
            fresh_prob += float(probs[i])
        elif fr == "Rotten":
            rotten_prob += float(probs[i])

    explanation = build_explanation(produce_name, freshness, best_conf, top_predictions)

    return {
        "model": model,
        "img_batch": img_batch,
        "class_index": best_idx,
        "predicted_label": best_label,
        "produce_category": produce_name,
        "freshness_result": freshness,
        "confidence": best_conf,
        "confidence_pct": round(best_conf * 100.0, 2),
        "fresh_probability_pct": round(fresh_prob * 100.0, 2),
        "rotten_probability_pct": round(rotten_prob * 100.0, 2),
        "top_predictions": top_predictions,
        "explanation": explanation,
        "model_version": metadata.get("model_version", f"EfficientNet-B0 v{config.APP_VERSION}"),
        "backbone": metadata.get("architecture", "EfficientNet-B0"),
    }
