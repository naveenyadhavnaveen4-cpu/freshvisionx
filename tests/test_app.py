"""
FreshVision AI - Automated Test Suite
Tests validation, SQLite persistence, class-label parsing, PDF/CSV generation,
Flask routes, error handling, and (when TensorFlow + model are present) real
EfficientNet-B0 inference + Grad-CAM computation.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import config
from app import create_app
from utils.database import (
    delete_inspection,
    get_dashboard_stats,
    get_inspection_by_id,
    init_db,
    list_inspections,
    save_inspection,
)
from utils.prediction import invalidate_model_cache, parse_class_label
from utils.preprocessing import ImageValidationError, validate_and_load_image
from utils.report_generator import generate_csv_bytes, generate_pdf_report


def _make_image_bytes(size=(224, 224), color=(34, 139, 34), fmt="JPEG") -> io.BytesIO:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    buf.seek(0)
    return buf


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch):
    """Isolate database, uploads, gradcam, reports, and model path per test."""
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "test_fv.db")
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "GRADCAM_DIR", tmp_path / "uploads" / "gradcam")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    config.GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    invalidate_model_cache()
    return tmp_path


def test_parse_class_labels():
    assert parse_class_label("fresh_apple") == ("Apple", "Fresh")
    assert parse_class_label("rotten_bell_pepper") == ("Bell Pepper", "Rotten")
    assert parse_class_label("FreshApple") == ("Apple", "Fresh")
    assert parse_class_label("RottenTomato") == ("Tomato", "Rotten")
    assert parse_class_label("freshapples") == ("Apple", "Fresh")
    assert parse_class_label("rottenbanana") == ("Banana", "Rotten")
    assert parse_class_label("mango_fresh") == ("Mango", "Fresh")
    assert parse_class_label("cucumber_rotten") == ("Cucumber", "Rotten")
    assert parse_class_label("good_apple") == ("Apple", "Fresh")
    assert parse_class_label("bad_tomato") == ("Tomato", "Rotten")
    # Ensure short tokens don't falsely strip prefixes from unrelated words
    assert parse_class_label("badam") == ("Badam", "Unknown")
    assert parse_class_label("gooseberry") == ("Gooseberry", "Unknown")


def test_image_validation_accepts_valid_and_rejects_bad():
    img = validate_and_load_image(_make_image_bytes((128, 128), fmt="PNG"))
    assert img.mode == "RGB"
    assert img.size == (128, 128)

    with pytest.raises(ImageValidationError):
        validate_and_load_image(io.BytesIO(b"not an image"))

    with pytest.raises(ImageValidationError):
        validate_and_load_image(_make_image_bytes((10, 10), fmt="JPEG"))


def test_database_crud_and_stats(isolated_env: Path):
    img_path = isolated_env / "sample.jpg"
    Image.new("RGB", (224, 224), (20, 160, 60)).save(img_path)

    rec1 = save_inspection(
        inspection_id="FV-TEST-001",
        image_filename="sample.jpg",
        original_filename="apple.jpg",
        stored_image_path=str(img_path),
        predicted_label="fresh_apple",
        produce_category="Apple",
        freshness_result="Fresh",
        confidence=0.942,
        explanation="Healthy apple surface.",
        top_predictions=[
            {"produce": "Apple", "freshness": "Fresh", "raw_label": "fresh_apple", "confidence_pct": 94.2}
        ],
    )
    assert rec1["inspection_id"] == "FV-TEST-001"

    save_inspection(
        inspection_id="FV-TEST-002",
        image_filename="sample2.jpg",
        original_filename="banana.jpg",
        stored_image_path=str(img_path),
        predicted_label="rotten_banana",
        produce_category="Banana",
        freshness_result="Rotten",
        confidence=0.875,
        explanation="Dark bruising detected.",
    )

    stats = get_dashboard_stats()
    assert stats["total_inspections"] == 2
    assert stats["fresh_count"] == 1
    assert stats["rotten_count"] == 1
    assert stats["fresh_rate"] == 50.0

    filtered = list_inspections(freshness="rotten")
    assert len(filtered) == 1
    assert filtered[0]["produce_category"] == "Banana"

    fetched = get_inspection_by_id("FV-TEST-001")
    assert fetched is not None
    assert fetched["top_predictions"][0]["raw_label"] == "fresh_apple"

    deleted = delete_inspection("FV-TEST-001")
    assert deleted is not None
    assert get_inspection_by_id("FV-TEST-001") is None


def test_pdf_and_csv_report_generation(isolated_env: Path):
    orig = isolated_env / "orig.jpg"
    heat = isolated_env / "heat.png"
    over = isolated_env / "over.png"
    Image.new("RGB", (224, 224), (20, 150, 50)).save(orig)
    Image.new("RGB", (224, 224), (220, 80, 30)).save(heat)
    Image.new("RGB", (224, 224), (140, 120, 40)).save(over)

    record = {
        "inspection_id": "FV-PDF-001",
        "created_at": "2026-12-21 19:30:00",
        "original_filename": "tomato.jpg",
        "image_filename": "tomato.jpg",
        "stored_image_path": str(orig),
        "gradcam_heatmap_path": str(heat),
        "gradcam_overlay_path": str(over),
        "predicted_label": "fresh_tomato",
        "produce_category": "Tomato",
        "freshness_result": "Fresh",
        "confidence": 0.913,
        "gradcam_layer": "top_activation",
        "model_version": "EfficientNet-B0 v1.0.0",
        "explanation": "Smooth red skin without visible decay.",
        "top_predictions": [
            {"produce": "Tomato", "freshness": "Fresh", "raw_label": "fresh_tomato", "confidence_pct": 91.3}
        ],
    }

    pdf_path = generate_pdf_report(record)
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF")

    csv_bytes = generate_csv_bytes([record])
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "FV-PDF-001" in csv_text
    assert "Tomato" in csv_text
    assert "91.30" in csv_text


def test_flask_routes_and_error_handling(isolated_env: Path, monkeypatch):
    # Force missing model scenario first
    monkeypatch.setattr(config, "MODEL_PATH", isolated_env / "missing.keras")
    app = create_app({"TESTING": True})
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/dashboard").status_code == 200
    assert client.get("/history").status_code == 200
    assert client.get("/results/DOES-NOT-EXIST").status_code == 404

    status_resp = client.get("/api/status").get_json()
    assert status_resp["ok"] is True
    assert status_resp["model"]["ready"] is False

    # Missing file upload -> 400 JSON
    r = client.post("/api/predict", data={})
    assert r.status_code == 400

    # Invalid file extension -> 400 JSON
    r = client.post("/api/predict", data={"image": (io.BytesIO(b"hello"), "notes.txt")})
    assert r.status_code == 400

    # Valid image when model is missing -> 503 actionable JSON
    r = client.post("/api/predict", data={"image": (_make_image_bytes(), "apple.jpg")})
    assert r.status_code == 503
    assert r.get_json()["code"] == "MODEL_NOT_FOUND"

    # CSV download works even when empty
    csv_resp = client.get("/report/csv")
    assert csv_resp.status_code == 200
    assert b"Inspection ID" in csv_resp.data


def test_real_gradcam_and_inference_with_model(isolated_env: Path, monkeypatch):
    """End-to-end test using a real TensorFlow EfficientNet-B0 graph + GradientTape Grad-CAM."""
    tf = pytest.importorskip("tensorflow")

    from utils.gradcam import compute_gradcam_heatmap
    from train import build_efficientnet_model

    model_path = isolated_env / "fv_test.keras"
    classes_path = isolated_env / "class_names.json"
    class_names = ["fresh_apple", "rotten_apple", "fresh_banana", "rotten_banana"]

    model, _ = build_efficientnet_model(num_classes=len(class_names), weights=None)
    model.save(model_path)
    classes_path.write_text(json.dumps(class_names), encoding="utf-8")

    monkeypatch.setattr(config, "MODEL_PATH", model_path)
    monkeypatch.setattr(config, "CLASS_NAMES_PATH", classes_path)
    invalidate_model_cache()

    # Check direct Grad-CAM computation
    dummy_batch = np.random.randint(0, 255, size=(1, 224, 224, 3)).astype(np.float32)
    heatmap, layer_name = compute_gradcam_heatmap(model, dummy_batch, class_index=0)
    assert heatmap.ndim == 2
    assert np.isfinite(heatmap).all()
    assert 0.0 <= float(heatmap.min()) and float(heatmap.max()) <= 1.0
    assert layer_name

    # Check full Flask /api/predict -> results -> PDF -> CSV -> delete flow
    app = create_app({"TESTING": True})
    client = app.test_client()

    resp = client.post(
        "/api/predict",
        data={"image": (_make_image_bytes((320, 240), (200, 40, 40)), "test_apple.jpg")},
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["ok"] is True
    ins = payload["inspection"]
    ins_id = ins["inspection_id"]
    assert ins["produce_category"] in {"Apple", "Banana"}
    assert ins["freshness_result"] in {"Fresh", "Rotten"}
    assert ins["heatmap_url"] is not None
    assert ins["overlay_url"] is not None

    assert client.get(f"/results/{ins_id}").status_code == 200
    pdf_resp = client.get(f"/report/pdf/{ins_id}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF")

    csv_resp = client.get("/report/csv")
    assert csv_resp.status_code == 200
    assert ins_id.encode() in csv_resp.data

    del_resp = client.post(f"/history/delete/{ins_id}", headers={"Accept": "application/json"})
    assert del_resp.status_code == 200
    assert client.get(f"/results/{ins_id}").status_code == 404


def test_full_dataset_train_eval_webapp_pipeline(isolated_env: Path, monkeypatch):
    """
    Full isolated integration test connecting:
      download_dataset.organize_from_source -> train.train (2 stages)
      -> evaluate.evaluate -> Flask dashboard/graphs/predict/Grad-CAM/PDF/CSV/delete
    Uses tmp_path so no synthetic files ever touch the real project folders.
    """
    pytest.importorskip("tensorflow")

    import download_dataset
    import evaluate as eval_mod
    import train as train_mod

    # Redirect ALL runtime paths into tmp_path
    ds_dir = isolated_env / "dataset"
    train_dir = ds_dir / "train"
    val_dir = ds_dir / "validation"
    test_dir = ds_dir / "test"
    model_dir = isolated_env / "model"
    outputs_dir = isolated_env / "outputs"
    graphs_dir = outputs_dir / "graphs"
    for d in (train_dir, val_dir, test_dir, model_dir, graphs_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "DATASET_DIR", ds_dir)
    monkeypatch.setattr(config, "TRAIN_DIR", train_dir)
    monkeypatch.setattr(config, "VALIDATION_DIR", val_dir)
    monkeypatch.setattr(config, "TEST_DIR", test_dir)
    monkeypatch.setattr(config, "MODEL_DIR", model_dir)
    monkeypatch.setattr(config, "MODEL_PATH", model_dir / "fv_pipe.keras")
    monkeypatch.setattr(config, "CLASS_NAMES_PATH", model_dir / "class_names.json")
    monkeypatch.setattr(config, "TRAINING_HISTORY_PATH", model_dir / "training_history.json")
    monkeypatch.setattr(config, "MODEL_METADATA_PATH", model_dir / "model_metadata.json")
    monkeypatch.setattr(config, "OUTPUTS_DIR", outputs_dir)
    monkeypatch.setattr(config, "GRAPHS_DIR", graphs_dir)
    monkeypatch.setattr(config, "EVALUATION_METRICS_PATH", outputs_dir / "evaluation_metrics.json")
    invalidate_model_cache()

    # 1. Build a nested Kaggle-like source folder + __MACOSX junk file
    src = isolated_env / "raw_kaggle"
    class_colors = {
        ("Fruits", "Fresh", "Apple"): (210, 30, 30),
        ("Fruits", "Rotten", "Apple"): (85, 55, 35),
        ("Vegetables", "Fresh", "Tomato"): (230, 45, 25),
        ("Vegetables", "Rotten", "Tomato"): (70, 50, 40),
    }
    for rel, rgb in class_colors.items():
        d = src.joinpath(*rel)
        d.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            Image.new("RGB", (64, 64), rgb).save(d / f"img_{i}.jpg", "JPEG")
    junk = src / "__MACOSX" / "Fruits" / "Fresh" / "Apple"
    junk.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (0, 0, 0)).save(junk / "._img_0.jpg", "JPEG")

    download_dataset.organize_from_source(src)
    tr_counts = download_dataset.count_split_images(train_dir)
    assert set(tr_counts.keys()) == {"fresh_apple", "rotten_apple", "fresh_tomato", "rotten_tomato"}
    assert sum(tr_counts.values()) == 16  # 4 per class out of 6

    # 2. Run actual two-stage EfficientNet-B0 training (1+1 epochs, no ImageNet download)
    meta = train_mod.train(stage1_epochs=1, stage2_epochs=1, batch_size=4, unfreeze_layers=10, weights=None)
    assert meta["num_classes"] == 4
    assert meta["stage1_epochs"] == 1
    assert meta["stage2_epochs"] == 1
    assert config.MODEL_PATH.exists()
    assert config.CLASS_NAMES_PATH.exists()
    assert config.TRAINING_HISTORY_PATH.exists()
    assert config.MODEL_METADATA_PATH.exists()
    assert (graphs_dir / "training_curves.png").exists()
    assert (graphs_dir / "class_distribution.png").exists()

    # 3. Run actual evaluation against held-out test set
    metrics = eval_mod.evaluate()
    assert metrics["num_classes"] == 4
    assert metrics["num_test_samples"] == 4
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert (graphs_dir / "confusion_matrix.png").exists()
    assert (graphs_dir / "per_class_f1.png").exists()
    assert config.EVALUATION_METRICS_PATH.exists()

    # 4. Verify Flask connects cleanly to every single generated artifact
    invalidate_model_cache()
    app = create_app({"TESTING": True})
    client = app.test_client()

    st = client.get("/api/status").get_json()
    assert st["model"]["ready"] is True
    assert st["model"]["num_classes"] == 4
    assert st["model"]["evaluation_metrics"]["num_test_samples"] == 4

    dash_html = client.get("/dashboard").get_data(as_text=True)
    for gname in ("training_curves.png", "confusion_matrix.png", "per_class_f1.png", "class_distribution.png"):
        assert gname in dash_html
        g_resp = client.get(f"/media/graph/{gname}")
        assert g_resp.status_code == 200
        assert g_resp.data.startswith(b"\x89PNG")

    # 5. Predict with a long filename, verify Grad-CAM, results split bar, PDF, CSV, and cleanup
    long_name = "very_long_produce_inspection_photo_name_for_pdf_wrapping_check_123456.jpg"
    pred_resp = client.post("/api/predict", data={"image": (_make_image_bytes((300, 240), (200, 40, 30)), long_name)})
    assert pred_resp.status_code == 200
    ins = pred_resp.get_json()["inspection"]
    ins_id = ins["inspection_id"]

    res_html = client.get(f"/results/{ins_id}").get_data(as_text=True)
    assert "Top Class Probabilities" in res_html
    assert "Fresh (Top-5 sum):" in res_html
    assert ins["heatmap_url"] is not None
    assert client.get(ins["heatmap_url"]).status_code == 200
    assert client.get(ins["overlay_url"]).status_code == 200

    pdf_resp = client.get(f"/report/pdf/{ins_id}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF")

    csv_resp = client.get(f"/report/csv?q={ins_id}")
    assert csv_resp.status_code == 200
    assert ins_id.encode() in csv_resp.data

    # 6. Verify delete removes DB record, upload, gradcam visuals, and cached PDF
    pdf_file = config.REPORTS_DIR / f"FreshVision_Report_{ins_id}.pdf"
    assert pdf_file.exists()
    del_resp = client.post(f"/history/delete/{ins_id}", headers={"Accept": "application/json"})
    assert del_resp.status_code == 200
    assert not pdf_file.exists()
    assert not Path(ins["stored_image_path"]).exists()
    assert not Path(ins["gradcam_heatmap_path"]).exists()
    assert not Path(ins["gradcam_overlay_path"]).exists()
