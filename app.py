"""
FreshVision AI - Flask Web Application
Intelligent Food Freshness Detection and Quality Inspection System.

Routes:
    GET  /                          Upload & Quick Inspection studio
    GET  /dashboard                 Executive KPI dashboard & analytics
    GET  /history                   Searchable/filterable SQLite inspection archive
    GET  /results/<inspection_id>   Detailed prediction & Grad-CAM results view
    POST /predict                   Analyze uploaded image (form redirect or JSON API)
    POST /api/predict               JSON API endpoint for programmatic inspection
    GET  /api/status                System, model, dataset, and database health status
    GET  /api/stats                 Live dashboard KPIs from SQLite
    GET  /report/pdf/<id>           Download ReportLab PDF inspection report
    GET  /report/csv                Download CSV inspection history export
    POST /history/delete/<id>       Delete an inspection record and its artifacts
    GET  /media/upload/<filename>   Serve sanitized uploaded image safely
    GET  /media/gradcam/<filename>  Serve generated Grad-CAM visualization safely
    GET  /media/graph/<filename>    Serve real training/evaluation graph PNGs safely
"""

from __future__ import annotations

import io
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge

import config
from download_dataset import count_split_images
from utils.database import (
    DatabaseError,
    delete_inspection,
    get_dashboard_stats,
    get_inspection_by_id,
    init_db,
    list_inspections,
    save_inspection,
)
from utils.gradcam import GradCAMError, render_and_save_gradcam
from utils.prediction import (
    ModelLoadError,
    ModelNotFoundError,
    get_model_status,
    predict_image,
)
from utils.preprocessing import ImageValidationError, save_validated_upload
from utils.report_generator import (
    ReportGenerationError,
    generate_csv_bytes,
    generate_pdf_report,
)


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Application factory for FreshVision AI."""
    app = Flask(
        __name__,
        template_folder=str(config.TEMPLATES_DIR),
        static_folder=str(config.STATIC_DIR),
    )
    app.config.update(
        SECRET_KEY=config.SECRET_KEY,
        MAX_CONTENT_LENGTH=config.MAX_CONTENT_LENGTH,
    )
    if test_config:
        app.config.update(test_config)

    init_db()

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "app_name": config.APP_NAME,
            "app_tagline": config.APP_TAGLINE,
            "app_version": config.APP_VERSION,
            "safety_disclaimer": config.SAFETY_DISCLAIMER,
            "model_status": get_model_status(),
            "current_year": datetime.now().year,
        }

    # ------------------------------------------------------------------
    # Error handlers
    # ------------------------------------------------------------------
    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        limit_mb = config.MAX_CONTENT_LENGTH // (1024 * 1024)
        msg = f"Uploaded file is too large. Maximum allowed size is {limit_mb} MB."
        if _wants_json():
            return jsonify({"ok": False, "error": msg}), 413
        flash(msg, "error")
        return redirect(url_for("index"))

    @app.errorhandler(404)
    def handle_not_found(_err):
        if _wants_json():
            return jsonify({"ok": False, "error": "Resource not found."}), 404
        return render_template("error.html", code=404, title="Page Not Found", message="The requested page or inspection record could not be found."), 404

    @app.errorhandler(500)
    def handle_server_error(_err):
        if _wants_json():
            return jsonify({"ok": False, "error": "An internal server error occurred."}), 500
        return render_template("error.html", code=500, title="Internal Server Error", message="Something went wrong while processing your request. Please try again."), 500

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _wants_json() -> bool:
        if request.path.startswith("/api/"):
            return True
        best = request.accept_mimetypes.best_match(["application/json", "text/html"])
        return best == "application/json" and (
            request.accept_mimetypes[best] > request.accept_mimetypes["text/html"]
        )

    def _generate_inspection_id() -> str:
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        short = uuid.uuid4().hex[:6].upper()
        return f"FV-{stamp}-{short}"

    def _format_record_urls(record: dict[str, Any]) -> dict[str, Any]:
        item = dict(record)
        stored = Path(item.get("stored_image_path") or "")
        heat = Path(item.get("gradcam_heatmap_path") or "")
        over = Path(item.get("gradcam_overlay_path") or "")
        item["image_url"] = url_for("media_upload", filename=stored.name) if stored.name and stored.exists() else None
        item["heatmap_url"] = url_for("media_gradcam", filename=heat.name) if heat.name and heat.exists() else None
        item["overlay_url"] = url_for("media_gradcam", filename=over.name) if over.name and over.exists() else None
        conf = float(item.get("confidence", 0.0))
        item["confidence_pct"] = round(conf * 100.0 if conf <= 1.0 else conf, 2)
        return item

    def _run_inspection_pipeline(file_storage) -> dict[str, Any]:
        inspection_id = _generate_inspection_id()
        saved_path, orig_filename, pil_image = save_validated_upload(file_storage, inspection_id)

        try:
            prediction = predict_image(pil_image, top_k=5)
        except Exception:
            # Remove orphaned upload if prediction cannot run
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)
            raise

        heatmap_path: str | None = None
        overlay_path: str | None = None
        gradcam_layer: str | None = None
        gradcam_warning: str | None = None

        try:
            cam_result = render_and_save_gradcam(
                model=prediction["model"],
                img_batch=prediction["img_batch"],
                original_pil=pil_image,
                inspection_id=inspection_id,
                class_index=prediction["class_index"],
            )
            heatmap_path = cam_result["heatmap_path"]
            overlay_path = cam_result["overlay_path"]
            gradcam_layer = cam_result["layer_name"]
        except GradCAMError as exc:
            gradcam_warning = str(exc)

        try:
            record = save_inspection(
                inspection_id=inspection_id,
                image_filename=saved_path.name,
                original_filename=orig_filename,
                stored_image_path=str(saved_path),
                predicted_label=prediction["predicted_label"],
                produce_category=prediction["produce_category"],
                freshness_result=prediction["freshness_result"],
                confidence=prediction["confidence"],
                explanation=prediction["explanation"],
                top_predictions=prediction["top_predictions"],
                gradcam_heatmap_path=heatmap_path,
                gradcam_overlay_path=overlay_path,
                gradcam_layer=gradcam_layer,
                model_version=prediction["model_version"],
            )
        except Exception:
            for artifact in (saved_path, heatmap_path, overlay_path):
                if artifact:
                    try:
                        Path(artifact).unlink(missing_ok=True)
                    except OSError:
                        pass
            raise

        formatted = _format_record_urls(record)
        formatted["fresh_probability_pct"] = prediction["fresh_probability_pct"]
        formatted["rotten_probability_pct"] = prediction["rotten_probability_pct"]
        formatted["gradcam_warning"] = gradcam_warning
        return formatted

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        stats = get_dashboard_stats()
        return render_template("index.html", stats=stats)

    @app.route("/dashboard")
    def dashboard():
        stats = get_dashboard_stats()
        recent = [_format_record_urls(r) for r in list_inspections(limit=6)]
        status = get_model_status()

        available_graphs = {
            "training_curves": (config.GRAPHS_DIR / "training_curves.png").exists(),
            "confusion_matrix": (config.GRAPHS_DIR / "confusion_matrix.png").exists(),
            "per_class_f1": (config.GRAPHS_DIR / "per_class_f1.png").exists(),
            "class_distribution": (config.GRAPHS_DIR / "class_distribution.png").exists(),
        }
        dataset_summary = {
            "train": sum(count_split_images(config.TRAIN_DIR).values()),
            "validation": sum(count_split_images(config.VALIDATION_DIR).values()),
            "test": sum(count_split_images(config.TEST_DIR).values()),
            "classes": len(count_split_images(config.TRAIN_DIR)),
        }
        return render_template(
            "dashboard.html",
            stats=stats,
            recent_inspections=recent,
            model_info=status,
            available_graphs=available_graphs,
            dataset_summary=dataset_summary,
        )

    @app.route("/results/<inspection_id>")
    def results(inspection_id: str):
        record = get_inspection_by_id(inspection_id)
        if record is None:
            abort(404)
        formatted = _format_record_urls(record)

        # Derive Fresh vs Rotten bar proportions from top_predictions if available
        fresh_sum = 0.0
        rotten_sum = 0.0
        for p in formatted.get("top_predictions", []):
            pct = float(p.get("confidence_pct", float(p.get("confidence", 0.0)) * 100.0))
            if str(p.get("freshness", "")).lower() == "fresh":
                fresh_sum += pct
            elif str(p.get("freshness", "")).lower() == "rotten":
                rotten_sum += pct

        return render_template(
            "results.html",
            inspection=formatted,
            fresh_prob_sum=round(fresh_sum, 1),
            rotten_prob_sum=round(rotten_sum, 1),
        )

    @app.route("/history")
    def history():
        search = request.args.get("q", "").strip()
        freshness = request.args.get("status", "").strip().lower()
        records = [_format_record_urls(r) for r in list_inspections(search=search, freshness=freshness)]
        stats = get_dashboard_stats()
        return render_template(
            "history.html",
            inspections=records,
            search=search,
            status_filter=freshness,
            stats=stats,
        )

    # ------------------------------------------------------------------
    # Prediction endpoints
    # ------------------------------------------------------------------
    @app.route("/predict", methods=["POST"])
    def predict():
        """HTML upload form endpoint: always redirects to /results/<id> on success."""
        file_storage = request.files.get("image")

        try:
            result = _run_inspection_pipeline(file_storage)
        except ImageValidationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index"))
        except ModelNotFoundError as exc:
            flash(str(exc), "warning")
            return redirect(url_for("index"))
        except (ModelLoadError, DatabaseError) as exc:
            flash(str(exc), "error")
            return redirect(url_for("index"))
        except Exception as exc:
            flash(f"Unexpected error during image inspection: {exc}", "error")
            return redirect(url_for("index"))

        return redirect(url_for("results", inspection_id=result["inspection_id"]))

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        """Programmatic JSON API endpoint for image inspection."""
        file_storage = request.files.get("image")

        try:
            result = _run_inspection_pipeline(file_storage)
        except ImageValidationError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except ModelNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc), "code": "MODEL_NOT_FOUND"}), 503
        except (ModelLoadError, DatabaseError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Unexpected error during image inspection: {exc}"}), 500

        redirect_url = url_for("results", inspection_id=result["inspection_id"])
        return jsonify({"ok": True, "inspection": result, "redirect_url": redirect_url})

    # ------------------------------------------------------------------
    # Reports & History Management
    # ------------------------------------------------------------------
    @app.route("/report/pdf/<inspection_id>")
    def download_pdf(inspection_id: str):
        record = get_inspection_by_id(inspection_id)
        if record is None:
            abort(404)
        try:
            pdf_path = generate_pdf_report(record)
            pdf_bytes = pdf_path.read_bytes()
            return send_file(
                io.BytesIO(pdf_bytes),
                as_attachment=True,
                download_name=f"FreshVision_Report_{inspection_id}.pdf",
                mimetype="application/pdf",
            )
        except ReportGenerationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("results", inspection_id=inspection_id))

    @app.route("/report/csv")
    def download_csv():
        search = request.args.get("q", "").strip()
        freshness = request.args.get("status", "").strip().lower()
        records = list_inspections(search=search, freshness=freshness)
        try:
            csv_bytes = generate_csv_bytes(records)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return Response(
                csv_bytes,
                mimetype="text/csv; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="FreshVision_Inspections_{stamp}.csv"'
                },
            )
        except ReportGenerationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("history"))

    @app.route("/history/delete/<inspection_id>", methods=["POST"])
    def delete_record(inspection_id: str):
        deleted = delete_inspection(inspection_id)
        if deleted is None:
            if _wants_json():
                return jsonify({"ok": False, "error": "Record not found."}), 404
            flash("Inspection record not found.", "error")
            return redirect(url_for("history"))

        for key in ("stored_image_path", "gradcam_heatmap_path", "gradcam_overlay_path"):
            p_str = deleted.get(key)
            if p_str:
                try:
                    Path(p_str).unlink(missing_ok=True)
                except OSError:
                    pass
        # Clean up cached PDF if generated
        pdf_candidate = config.REPORTS_DIR / f"FreshVision_Report_{inspection_id}.pdf"
        if pdf_candidate.exists():
            try:
                pdf_candidate.unlink(missing_ok=True)
            except OSError:
                pass

        if _wants_json():
            return jsonify({"ok": True, "deleted_id": inspection_id})
        flash(f"Inspection {inspection_id} deleted.", "success")
        return redirect(url_for("history"))

    # ------------------------------------------------------------------
    # JSON Status & Stats APIs
    # ------------------------------------------------------------------
    @app.route("/api/status")
    def api_status():
        return jsonify(
            {
                "ok": True,
                "app": config.APP_NAME,
                "version": config.APP_VERSION,
                "model": get_model_status(),
                "dataset": {
                    "train": sum(count_split_images(config.TRAIN_DIR).values()),
                    "validation": sum(count_split_images(config.VALIDATION_DIR).values()),
                    "test": sum(count_split_images(config.TEST_DIR).values()),
                    "train_classes": len(count_split_images(config.TRAIN_DIR)),
                },
                "database": get_dashboard_stats(),
            }
        )

    @app.route("/api/stats")
    def api_stats():
        return jsonify({"ok": True, **get_dashboard_stats()})

    # ------------------------------------------------------------------
    # Safe Media Serving
    # ------------------------------------------------------------------
    @app.route("/media/upload/<path:filename>")
    def media_upload(filename: str):
        return send_from_directory(str(config.UPLOADS_DIR), filename)

    @app.route("/media/gradcam/<path:filename>")
    def media_gradcam(filename: str):
        return send_from_directory(str(config.GRADCAM_DIR), filename)

    @app.route("/media/graph/<path:filename>")
    def media_graph(filename: str):
        allowed = {"training_curves.png", "confusion_matrix.png", "per_class_f1.png", "class_distribution.png"}
        if filename not in allowed:
            abort(404)
        target = config.GRAPHS_DIR / filename
        if not target.exists():
            abort(404)
        return send_from_directory(str(config.GRAPHS_DIR), filename)

    return app


app = create_app()


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
