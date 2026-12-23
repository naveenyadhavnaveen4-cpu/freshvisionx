"""
FreshVision AI - PDF & CSV Report Generator
Generates professional, branded PDF quality inspection reports (ReportLab)
with embedded original images and Grad-CAM heatmaps, plus CSV history exports.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config


class ReportGenerationError(RuntimeError):
    """Raised when PDF or CSV generation fails."""


# FreshVision AI palette
DARK_GREEN = colors.HexColor("#064E3B")
BRAND_GREEN = colors.HexColor("#15803D")
LIGHT_GREEN_BG = colors.HexColor("#ECFDF5")
LIGHT_GREEN_BORDER = colors.HexColor("#A7F3D0")
ROTTEN_RED = colors.HexColor("#B91C1C")
ROTTEN_BG = colors.HexColor("#FEF2F2")
ROTTEN_BORDER = colors.HexColor("#FECACA")
SLATE_TEXT = colors.HexColor("#1E293B")
MUTED_TEXT = colors.HexColor("#64748B")
PANEL_BG = colors.HexColor("#F8FAFC")
GRID_LINE = colors.HexColor("#E2E8F0")


def _fit_rl_image(image_path: str | Path | None, max_w: float, max_h: float) -> RLImage | None:
    """Load an image preserving aspect ratio for ReportLab embedding."""
    if not image_path:
        return None
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return None
    try:
        with PILImage.open(path) as im:
            w, h = im.size
        if w <= 0 or h <= 0:
            return None
        scale = min(max_w / w, max_h / h)
        return RLImage(str(path), width=w * scale, height=h * scale)
    except Exception:
        return None


def _safe_text(value: Any) -> str:
    """Escape XML special characters for ReportLab Paragraph markup."""
    text = str(value if value is not None else "")
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def generate_pdf_report(inspection: dict[str, Any], output_path: Path | None = None) -> Path:
    """
    Build a polished A4 PDF inspection report and save it under outputs/reports/.

    Returns the generated PDF file path.
    """
    try:
        inspection_id = str(inspection.get("inspection_id", "UNKNOWN"))
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        pdf_path = output_path or (config.REPORTS_DIR / f"FreshVision_Report_{inspection_id}.pdf")

        doc = SimpleDocTemplate(
            str(pdf_path),
            pagesize=A4,
            leftMargin=1.6 * cm,
            rightMargin=1.6 * cm,
            topMargin=1.4 * cm,
            bottomMargin=1.5 * cm,
            title=f"FreshVision AI Inspection Report - {inspection_id}",
            author=config.APP_NAME,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "FVTitle",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=20,
            textColor=colors.white,
            leading=24,
            alignment=TA_LEFT,
        )
        subtitle_style = ParagraphStyle(
            "FVSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            textColor=colors.HexColor("#D1FAE5"),
            leading=13,
            alignment=TA_LEFT,
        )
        section_style = ParagraphStyle(
            "FVSection",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            textColor=DARK_GREEN,
            spaceBefore=12,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "FVBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            textColor=SLATE_TEXT,
            leading=14,
        )
        caption_style = ParagraphStyle(
            "FVCaption",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            textColor=MUTED_TEXT,
            alignment=TA_CENTER,
            spaceBefore=4,
        )
        disclaimer_style = ParagraphStyle(
            "FVDisclaimer",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            textColor=colors.HexColor("#78350F"),
            leading=11.5,
        )
        footer_style = ParagraphStyle(
            "FVFooter",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            textColor=MUTED_TEXT,
            alignment=TA_CENTER,
        )

        story: list[Any] = []
        usable_w = A4[0] - doc.leftMargin - doc.rightMargin

        # ---------------- Branded Header Banner ----------------
        header_tbl = Table(
            [
                [
                    Paragraph(_safe_text(config.APP_NAME), title_style),
                    Paragraph(
                        f"<b>INSPECTION ID</b><br/>{_safe_text(inspection_id)}",
                        ParagraphStyle(
                            "FVBadge",
                            parent=subtitle_style,
                            alignment=TA_RIGHT,
                            fontSize=9,
                            leading=13,
                            textColor=colors.white,
                        ),
                    ),
                ],
                [
                    Paragraph(_safe_text(config.APP_TAGLINE), subtitle_style),
                    Paragraph(
                        _safe_text(inspection.get("created_at", "")),
                        ParagraphStyle(
                            "FVDate",
                            parent=subtitle_style,
                            alignment=TA_RIGHT,
                            fontSize=8.5,
                        ),
                    ),
                ],
            ],
            colWidths=[usable_w * 0.66, usable_w * 0.34],
        )
        header_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), DARK_GREEN),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, 0), 14),
                    ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
                    ("LEFTPADDING", (0, 0), (0, -1), 16),
                    ("RIGHTPADDING", (1, 0), (1, -1), 16),
                    ("TOPPADDING", (0, 1), (-1, 1), 2),
                ]
            )
        )
        story.append(header_tbl)
        story.append(Spacer(1, 14))

        # ---------------- Classification Summary Callout ----------------
        freshness = str(inspection.get("freshness_result", "Unknown"))
        produce = str(inspection.get("produce_category", "Unknown"))
        confidence = float(inspection.get("confidence", 0.0))
        conf_pct = confidence * 100.0 if confidence <= 1.0 else confidence

        is_fresh = freshness.lower() == "fresh"
        is_rotten = freshness.lower() == "rotten"
        if is_fresh:
            status_color = BRAND_GREEN
            status_bg = LIGHT_GREEN_BG
            status_border = LIGHT_GREEN_BORDER
        elif is_rotten:
            status_color = ROTTEN_RED
            status_bg = ROTTEN_BG
            status_border = ROTTEN_BORDER
        else:
            status_color = colors.HexColor("#B45309")
            status_bg = colors.HexColor("#FFFBEB")
            status_border = colors.HexColor("#FCD34D")

        summary_cards = Table(
            [
                [
                    Paragraph(
                        "<font size='8' color='#64748B'>DETECTED PRODUCE</font><br/>"
                        f"<font size='15' color='#0F172A'><b>{_safe_text(produce)}</b></font>",
                        ParagraphStyle("CardL", parent=body_style, alignment=TA_CENTER, leading=20),
                    ),
                    Paragraph(
                        "<font size='8' color='#64748B'>FRESHNESS STATUS</font><br/>"
                        f"<font size='15' color='{status_color.hexval()}'><b>{_safe_text(freshness.upper())}</b></font>",
                        ParagraphStyle("CardM", parent=body_style, alignment=TA_CENTER, leading=20),
                    ),
                    Paragraph(
                        "<font size='8' color='#64748B'>CONFIDENCE SCORE</font><br/>"
                        f"<font size='15' color='#064E3B'><b>{conf_pct:.2f}%</b></font>",
                        ParagraphStyle("CardR", parent=body_style, alignment=TA_CENTER, leading=20),
                    ),
                ]
            ],
            colWidths=[usable_w / 3.0] * 3,
        )
        summary_cards.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, 0), PANEL_BG),
                    ("BACKGROUND", (1, 0), (1, 0), status_bg),
                    ("BACKGROUND", (2, 0), (2, 0), PANEL_BG),
                    ("BOX", (0, 0), (0, 0), 0.8, GRID_LINE),
                    ("BOX", (1, 0), (1, 0), 1.2, status_border),
                    ("BOX", (2, 0), (2, 0), 0.8, GRID_LINE),
                    ("TOPPADDING", (0, 0), (-1, -1), 12),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        story.append(summary_cards)
        story.append(Spacer(1, 10))

        # ---------------- Inspection Metadata Table ----------------
        story.append(Paragraph("Inspection Metadata", section_style))
        cell_style = ParagraphStyle(
            "FVCell",
            parent=body_style,
            fontSize=8.5,
            leading=11,
            wordWrap="CJK",
        )
        meta_rows = [
            [
                "Inspection ID",
                Paragraph(_safe_text(inspection_id), cell_style),
                "Date & Time",
                Paragraph(_safe_text(inspection.get("created_at", "N/A")), cell_style),
            ],
            [
                "Original Filename",
                Paragraph(_safe_text(inspection.get("original_filename") or inspection.get("image_filename") or "N/A"), cell_style),
                "Raw Model Class",
                Paragraph(_safe_text(inspection.get("predicted_label", "N/A")), cell_style),
            ],
            [
                "Model Architecture",
                Paragraph(_safe_text(inspection.get("model_version") or "EfficientNet-B0"), cell_style),
                "Grad-CAM Layer",
                Paragraph(_safe_text(inspection.get("gradcam_layer") or "N/A"), cell_style),
            ],
        ]
        meta_table = Table(
            meta_rows,
            colWidths=[usable_w * 0.21, usable_w * 0.29, usable_w * 0.21, usable_w * 0.29],
        )
        meta_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), PANEL_BG),
                    ("BACKGROUND", (2, 0), (2, -1), PANEL_BG),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("TEXTCOLOR", (0, 0), (-1, -1), SLATE_TEXT),
                    ("GRID", (0, 0), (-1, -1), 0.5, GRID_LINE),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(meta_table)

        # ---------------- Visual Evidence (Original + Grad-CAM) ----------------
        story.append(Paragraph("Visual Inspection &amp; Grad-CAM Explainability", section_style))
        cell_w = usable_w / 3.0 - 6
        img_max_h = 5.4 * cm

        orig_rl = _fit_rl_image(inspection.get("stored_image_path"), cell_w - 8, img_max_h)
        heat_rl = _fit_rl_image(inspection.get("gradcam_heatmap_path"), cell_w - 8, img_max_h)
        over_rl = _fit_rl_image(inspection.get("gradcam_overlay_path"), cell_w - 8, img_max_h)

        placeholder = Paragraph("Image unavailable", caption_style)
        visual_tbl = Table(
            [
                [orig_rl or placeholder, heat_rl or placeholder, over_rl or placeholder],
                [
                    Paragraph("Original Image", caption_style),
                    Paragraph("Grad-CAM Heatmap", caption_style),
                    Paragraph("Heatmap Overlay", caption_style),
                ],
            ],
            colWidths=[usable_w / 3.0] * 3,
        )
        visual_tbl.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                    ("BACKGROUND", (0, 0), (-1, 1), PANEL_BG),
                    ("BOX", (0, 0), (0, 1), 0.5, GRID_LINE),
                    ("BOX", (1, 0), (1, 1), 0.5, GRID_LINE),
                    ("BOX", (2, 0), (2, 1), 0.5, GRID_LINE),
                    ("TOPPADDING", (0, 0), (-1, 0), 8),
                    ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
                ]
            )
        )
        story.append(visual_tbl)
        story.append(Spacer(1, 4))
        story.append(
            Paragraph(
                "Warmer colors (red/yellow) in the Grad-CAM overlay indicate regions with the "
                "strongest influence on the neural network's freshness prediction; cooler colors "
                "(blue) contributed less.",
                ParagraphStyle("Hint", parent=body_style, fontSize=8, textColor=MUTED_TEXT),
            )
        )

        # ---------------- Inspection Summary ----------------
        story.append(Paragraph("AI Inspection Summary", section_style))
        explanation_text = inspection.get("explanation") or (
            f"Sample classified as {freshness} {produce} with {conf_pct:.2f}% confidence."
        )
        summary_box = Table(
            [[Paragraph(_safe_text(explanation_text), body_style)]],
            colWidths=[usable_w],
        )
        summary_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), status_bg),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.5, status_color),
                    ("TOPPADDING", (0, 0), (-1, -1), 9),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                    ("LEFTPADDING", (0, 0), (-1, -1), 12),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ]
            )
        )
        story.append(summary_box)

        # ---------------- Top Class Probabilities ----------------
        top_preds = inspection.get("top_predictions") or []
        if top_preds:
            story.append(Paragraph("Top Model Class Probabilities", section_style))
            pred_rows = [["Rank", "Produce Category", "Freshness", "Raw Label", "Confidence"]]
            for i, p in enumerate(top_preds[:5], start=1):
                pct_val = p.get("confidence_pct")
                if pct_val is None:
                    pct_val = float(p.get("confidence", 0.0)) * 100.0
                pred_rows.append(
                    [
                        str(i),
                        str(p.get("produce", "")),
                        str(p.get("freshness", "")),
                        str(p.get("raw_label", "")),
                        f"{float(pct_val):.2f}%",
                    ]
                )
            pred_tbl = Table(
                pred_rows,
                colWidths=[
                    usable_w * 0.09,
                    usable_w * 0.27,
                    usable_w * 0.16,
                    usable_w * 0.30,
                    usable_w * 0.18,
                ],
            )
            pred_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), DARK_GREEN),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("ALIGN", (0, 0), (0, -1), "CENTER"),
                        ("ALIGN", (4, 0), (4, -1), "RIGHT"),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PANEL_BG]),
                        ("GRID", (0, 0), (-1, -1), 0.5, GRID_LINE),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ]
                )
            )
            story.append(pred_tbl)

        # ---------------- Safety Disclaimer ----------------
        story.append(Spacer(1, 14))
        disc_tbl = Table(
            [
                [
                    Paragraph(
                        f"<b>Food Safety Notice:</b> {_safe_text(config.SAFETY_DISCLAIMER)}",
                        disclaimer_style,
                    )
                ]
            ],
            colWidths=[usable_w],
        )
        disc_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFBEB")),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#FCD34D")),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        story.append(disc_tbl)

        story.append(Spacer(1, 10))
        story.append(HRFlowable(width="100%", thickness=0.5, color=GRID_LINE))
        story.append(Spacer(1, 4))
        story.append(
            Paragraph(
                f"Generated by {config.APP_NAME} v{config.APP_VERSION} &bull; "
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &bull; Automated Quality Inspection Report",
                footer_style,
            )
        )

        doc.build(story)
        return pdf_path
    except Exception as exc:
        raise ReportGenerationError(f"Failed to generate PDF report: {exc}") from exc


def generate_csv_bytes(inspections: list[dict[str, Any]]) -> bytes:
    """
    Serialize inspection history rows to UTF-8 CSV bytes for download.
    """
    try:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "Inspection ID",
                "Timestamp",
                "Original Filename",
                "Stored Image Filename",
                "Produce Category",
                "Freshness Result",
                "Confidence (%)",
                "Raw Model Label",
                "Grad-CAM Layer",
                "Model Version",
                "Explanation",
            ]
        )
        for rec in inspections:
            conf = float(rec.get("confidence", 0.0))
            conf_pct = conf * 100.0 if conf <= 1.0 else conf
            writer.writerow(
                [
                    rec.get("inspection_id", ""),
                    rec.get("created_at", ""),
                    rec.get("original_filename", ""),
                    rec.get("image_filename", ""),
                    rec.get("produce_category", ""),
                    rec.get("freshness_result", ""),
                    f"{conf_pct:.2f}",
                    rec.get("predicted_label", ""),
                    rec.get("gradcam_layer", ""),
                    rec.get("model_version", ""),
                    rec.get("explanation", ""),
                ]
            )
        return output.getvalue().encode("utf-8-sig")
    except Exception as exc:
        raise ReportGenerationError(f"Failed to generate CSV report: {exc}") from exc
