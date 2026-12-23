---
title: FreshVision AI
sdk: docker
app_port: 7860
---
# FreshVision AI

**Intelligent Food Freshness Detection & Quality Inspection System**

FreshVision AI is a full-stack computer vision web application built with **TensorFlow / Keras (EfficientNet-B0)**, **OpenCV**, **Grad-CAM**, **Flask**, **SQLite**, and **ReportLab**. It classifies fruits and vegetables as **Fresh** or **Rotten**, shows real prediction confidence scores, visualizes neural-network attention with live **Grad-CAM** heatmaps, logs inspections locally in SQLite, and exports downloadable **PDF** and **CSV** reports.

> **Important Food Safety Notice:** Image-based AI predictions are visual estimates only and do **not** guarantee food safety, edibility, or freedom from pathogens or internal decay. Always follow established food-safety guidelines.

---

## Project Structure

```text
FreshVision_AI/
├── app.py                   # Flask web application & JSON API routes
├── config.py                # Central paths, hyperparameters, and settings
├── download_dataset.py      # Dataset status checker & organizer (Kaggle / HF / local)
├── train.py                 # Two-stage EfficientNet-B0 transfer learning script
├── evaluate.py              # Test-set evaluation, confusion matrix & F1 charts
├── requirements.txt         # Python dependencies
├── README.md
├── model/                   # Saved .keras model, class_names.json, training_history.json
├── dataset/
│   ├── train/
│   ├── validation/
│   └── test/
├── uploads/                 # Sanitized uploaded images & generated Grad-CAM visuals
├── static/
│   ├── css/style.css        # Fresh green, white & dark green responsive UI
│   ├── js/main.js           # Drag-and-drop upload, preview, validation, lightbox
│   └── images/logo.svg      # FreshVision AI logo
├── templates/
│   ├── base.html
│   ├── index.html           # Image upload & quick inspection studio
│   ├── dashboard.html       # KPIs, freshness distribution, real model metrics & plots
│   ├── results.html         # Prediction verdict, Grad-CAM visuals & probability breakdown
│   ├── history.html         # Searchable/filterable SQLite archive & CSV export
│   └── error.html
├── utils/
│   ├── preprocessing.py     # Image validation, EXIF transpose & EfficientNet prep
│   ├── prediction.py        # Cached model inference, label parser & explanations
│   ├── gradcam.py           # Real GradientTape Grad-CAM (Keras 3 safe)
│   ├── report_generator.py  # Branded ReportLab PDF & CSV report builders
│   └── database.py          # SQLite persistence & dashboard aggregations
├── outputs/
│   ├── graphs/              # training_curves.png, confusion_matrix.png, per_class_f1.png
│   └── reports/             # Generated PDF inspection reports
└── tests/
    └── test_app.py          # Pytest suite (validation, DB, PDF/CSV, routes, Grad-CAM)
```

---

## Setup & Installation

### 1. Create and Activate Virtual Environment

```powershell
cd FreshVision_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(Or with `uv`)*:
```powershell
uv venv FreshVision_AI\.venv
uv pip install --python FreshVision_AI\.venv\Scripts\python.exe -r FreshVision_AI\requirements.txt
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

*(Python 3.10–3.14 supported; TensorFlow 2.22+ provides official Python 3.14 wheels.)*

---

## Dataset Setup (20 Produce Classes)

The recommended public dataset is Kaggle's **"Fruits and Vegetables dataset"** by Mukhriddin Mukhiddinov (20 classes: Fresh & Rotten Apple, Banana, Bell Pepper, Carrot, Cucumber, Mango, Orange, Potato, Strawberry, Tomato).

### Option A — Local Extracted Folder (Recommended)
1. Download and extract the dataset ZIP from Kaggle: https://www.kaggle.com/datasets/mukhriddinv/fruits-and-vegetables-dataset
2. Organize it into `dataset/train/`, `dataset/validation/`, and `dataset/test/`:
   ```powershell
   python download_dataset.py --source-dir "C:\path\to\extracted_dataset"
   ```

### Option B — Automatic Kaggle Download
```powershell
pip install kagglehub
# Ensure kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY are configured
python download_dataset.py --kaggle
```

### Option C — Hugging Face Hub
```powershell
pip install datasets pillow
python download_dataset.py --huggingface Densu341/Fresh-rotten-fruit
```

### Check Dataset Status
```powershell
python download_dataset.py --status
```

---

## Model Training (Two-Stage Transfer Learning)

```powershell
python train.py
```

Optional flags:
```powershell
python train.py --stage1-epochs 15 --stage2-epochs 15 --batch-size 32 --unfreeze-layers 35
```

What `train.py` does:
1. **Stage 1 (Head Training):** Freezes the pretrained ImageNet **EfficientNet-B0** backbone and trains a regularized classification head (`GlobalAveragePooling2D → BatchNormalization → Dropout → Dense(256, relu) → Dropout → Softmax`).
2. **Stage 2 (Fine-Tuning):** Unfreezes the top convolutional layers (keeping `BatchNormalization` layers frozen for stability) and fine-tunes at a low learning rate (`5e-5`).
3. Saves artifacts:
   - `model/freshvision_efficientnetb0.keras`
   - `model/class_names.json`
   - `model/training_history.json`
   - `model/model_metadata.json`
   - `outputs/graphs/training_curves.png`
   - `outputs/graphs/class_distribution.png`

---

## Model Evaluation

After training completes, evaluate on the held-out test set:

```powershell
python evaluate.py
```

This generates real test metrics (never fabricated):
- `outputs/evaluation_metrics.json` (accuracy, macro & weighted precision, recall, F1-score, classification report, confusion matrix)
- `outputs/graphs/confusion_matrix.png`
- `outputs/graphs/per_class_f1.png`

---

## Running the Web Application

```powershell
python app.py
```

Open your browser at:
**http://127.0.0.1:5000**

### Available Routes
- `/` — Upload & Quick Image Inspection studio
- `/dashboard` — Live SQLite KPIs, freshness distribution, real model evaluation metrics & graphs
- `/history` — Searchable/filterable inspection archive with PDF & CSV export and delete
- `/results/<inspection_id>` — Prediction verdict, confidence ring, Grad-CAM visuals (original, heatmap, overlay), top-5 probabilities & PDF download
- `/report/pdf/<inspection_id>` — Download ReportLab PDF inspection report
- `/report/csv` — Download CSV inspection history export
- `POST /api/predict` — JSON prediction endpoint (`multipart/form-data` field: `image`)
- `GET /api/status` — System, model, dataset & database health JSON
- `GET /api/stats` — Live KPI JSON

---

## Running Tests

```powershell
pytest -v
```

---

## Notes on Grad-CAM & Preprocessing

- In TensorFlow 2.x / Keras 3, `EfficientNetB0` contains built-in rescaling & normalization expecting float32 pixels in `[0, 255]`. Do not divide by `255` manually before passing images to the model.
- `utils/gradcam.py` uses a two-step `tf.GradientTape` pass across the nested `EfficientNetB0` backbone's last convolutional feature map (`top_activation` / `top_conv` / `block7a_project_conv`), ensuring mathematically exact Grad-CAM maps without Keras 3 disconnected-graph errors.
