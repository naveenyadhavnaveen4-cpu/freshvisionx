"""
FreshVision AI - Real Grad-CAM Explainability Module
Computes genuine Gradient-weighted Class Activation Mapping (Grad-CAM) using
TensorFlow GradientTape on the EfficientNet-B0 backbone's last convolutional
feature map. Works reliably with both flat and nested Functional Keras 3 models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

import config


class GradCAMError(RuntimeError):
    """Raised when Grad-CAM heatmap generation fails."""


def _find_backbone_and_conv_layer(model: Any) -> tuple[Any | None, int | None, str]:
    """
    Locate the nested EfficientNet backbone (if present) and its last 4D
    convolutional / activation layer for Grad-CAM.

    Returns (backbone_model_or_none, backbone_layer_index_or_none, conv_layer_name).
    """
    import tensorflow as tf

    # Check if EfficientNet is nested as a Functional sub-model
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) and "efficientnet" in layer.name.lower():
            for candidate in config.GRADCAM_LAYER_CANDIDATES:
                try:
                    target = layer.get_layer(candidate)
                    if len(target.output.shape) == 4:
                        return layer, idx, candidate
                except ValueError:
                    continue
            # Fallback: scan backwards for the last 4D feature map layer
            for sub in reversed(layer.layers):
                try:
                    if len(sub.output.shape) == 4:
                        return layer, idx, sub.name
                except (AttributeError, ValueError):
                    continue

    # Check any nested Keras Model containing 4D outputs
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            for sub in reversed(layer.layers):
                try:
                    if len(sub.output.shape) == 4 and (
                        "conv" in sub.name.lower() or "activation" in sub.name.lower()
                    ):
                        return layer, idx, sub.name
                except (AttributeError, ValueError):
                    continue

    # Flat model fallback
    for candidate in config.GRADCAM_LAYER_CANDIDATES:
        try:
            target = model.get_layer(candidate)
            if len(target.output.shape) == 4:
                return None, None, candidate
        except ValueError:
            continue

    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4 and (
                isinstance(layer, tf.keras.layers.Conv2D)
                or "conv" in layer.name.lower()
                or "activation" in layer.name.lower()
            ):
                return None, None, layer.name
        except (AttributeError, ValueError):
            continue

    raise GradCAMError("Could not locate a 4D convolutional layer for Grad-CAM.")


def compute_gradcam_heatmap(
    model: Any,
    img_batch: np.ndarray,
    class_index: int | None = None,
) -> tuple[np.ndarray, str]:
    """
    Compute a genuine normalized Grad-CAM heatmap in [0, 1].

    Uses a two-step GradientTape pass when EfficientNet-B0 is nested as a
    sub-model inside the classifier so Keras 3 never encounters disconnected
    symbolic graph errors.

    Returns:
        heatmap: 2D float32 numpy array normalized to [0, 1].
        layer_name: Name of the convolutional layer used.
    """
    import tensorflow as tf

    backbone, backbone_idx, conv_layer_name = _find_backbone_and_conv_layer(model)
    img_tensor = tf.convert_to_tensor(img_batch, dtype=tf.float32)

    try:
        if backbone is not None and backbone_idx is not None:
            conv_layer = backbone.get_layer(conv_layer_name)
            feature_extractor = tf.keras.Model(
                inputs=backbone.inputs,
                outputs=[conv_layer.output, backbone.output],
            )
            head_layers = model.layers[backbone_idx + 1 :]

            # Run any preprocessing layers before the backbone (e.g., augmentation/rescaling)
            pre_input = img_tensor
            for pre_layer in model.layers[:backbone_idx]:
                if isinstance(pre_layer, tf.keras.layers.InputLayer):
                    continue
                pre_input = pre_layer(pre_input, training=False)

            with tf.GradientTape() as tape:
                conv_outputs, backbone_out = feature_extractor(pre_input, training=False)
                tape.watch(conv_outputs)

                x = backbone_out
                for head_layer in head_layers:
                    x = head_layer(x, training=False)
                preds = x

                if class_index is None:
                    class_index = int(tf.argmax(preds[0]))
                class_channel = preds[:, class_index]

            grads = tape.gradient(class_channel, conv_outputs)
        else:
            conv_layer = model.get_layer(conv_layer_name)
            grad_model = tf.keras.Model(
                inputs=model.inputs,
                outputs=[conv_layer.output, model.output],
            )
            with tf.GradientTape() as tape:
                conv_outputs, preds = grad_model(img_tensor, training=False)
                tape.watch(conv_outputs)
                if class_index is None:
                    class_index = int(tf.argmax(preds[0]))
                class_channel = preds[:, class_index]

            grads = tape.gradient(class_channel, conv_outputs)
    except Exception as exc:
        raise GradCAMError(f"Grad-CAM gradient computation failed: {exc}") from exc

    if grads is None:
        raise GradCAMError("Gradients returned None during Grad-CAM computation.")

    # Global-average-pool gradients across spatial dimensions (batch, H, W, C)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]  # (H, W, C)

    # Weighted sum of activation maps
    heatmap = conv_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0.0)

    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = tf.zeros_like(heatmap)

    return heatmap.numpy().astype(np.float32), conv_layer_name


def render_and_save_gradcam(
    model: Any,
    img_batch: np.ndarray,
    original_pil: Image.Image,
    inspection_id: str,
    class_index: int | None = None,
    alpha: float = 0.45,
) -> dict[str, str]:
    """
    Compute Grad-CAM and save both the standalone JET heatmap image and the
    blended overlay aligned to the original image dimensions.

    Returns dict with keys: heatmap_path, overlay_path, layer_name.
    """
    heatmap, layer_name = compute_gradcam_heatmap(model, img_batch, class_index=class_index)

    orig_rgb = np.asarray(original_pil.convert("RGB"), dtype=np.uint8)
    orig_h, orig_w = orig_rgb.shape[:2]

    # Limit saved visualization resolution for fast web delivery and crisp PDFs
    max_side = 768
    if max(orig_h, orig_w) > max_side:
        scale = max_side / float(max(orig_h, orig_w))
        disp_w = max(1, int(round(orig_w * scale)))
        disp_h = max(1, int(round(orig_h * scale)))
        orig_rgb = cv2.resize(orig_rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        disp_h, disp_w = orig_h, orig_w

    # Upsample heatmap smoothly to match original image
    heatmap_resized = cv2.resize(heatmap, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    # Convert to OpenCV JET colormap (BGR -> RGB)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Blend original image with heatmap overlay
    overlay_rgb = cv2.addWeighted(orig_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)

    config.GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    heatmap_path = config.GRADCAM_DIR / f"{inspection_id}_heatmap.png"
    overlay_path = config.GRADCAM_DIR / f"{inspection_id}_overlay.png"

    Image.fromarray(heatmap_rgb).save(heatmap_path, format="PNG", optimize=True)
    Image.fromarray(overlay_rgb).save(overlay_path, format="PNG", optimize=True)

    return {
        "heatmap_path": str(heatmap_path),
        "overlay_path": str(overlay_path),
        "layer_name": layer_name,
    }
