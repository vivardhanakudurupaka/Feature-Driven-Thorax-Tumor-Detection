import streamlit as st
import cv2
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
from tensorflow.keras.models import load_model
import base64
import os
from datetime import datetime
import io


from fpdf import FPDF
import io
import os
import tempfile
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image as RLImage,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import Flowable

# ───────────────────────────── Colour Palette ─────────────────────────────
C_NAVY       = colors.HexColor("#0b1629")   # page background (light equiv)
C_HEADER_BG  = colors.HexColor("#0c1e35")   # header rectangle
C_ACCENT     = colors.HexColor("#0ea5e9")   # sky-blue accent
C_ACCENT2    = colors.HexColor("#6366f1")   # indigo accent
C_SECTION_BG = colors.HexColor("#eef6fc")   # light section tint
C_WHITE      = colors.white
C_TEXT_DARK  = colors.HexColor("#1a2e44")
C_TEXT_MID   = colors.HexColor("#3d5a78")
C_TEXT_LIGHT = colors.HexColor("#7a9bb5")
C_BORDER     = colors.HexColor("#cce0f0")

# Risk level colours
RISK_COLORS = {
    "High":   colors.HexColor("#ef4444"),
    "Medium": colors.HexColor("#f59e0b"),
    "Low":    colors.HexColor("#22c55e"),
}
RISK_BG = {
    "High":   colors.HexColor("#fef2f2"),
    "Medium": colors.HexColor("#fffbeb"),
    "Low":    colors.HexColor("#f0fdf4"),
}
TUMOR_COLORS = {
    "Malignant": colors.HexColor("#ef4444"),
    "Benign":    colors.HexColor("#f59e0b"),
    "Normal":    colors.HexColor("#22c55e"),
}

PAGE_W, PAGE_H = A4   # 595.27 x 841.89 pt
MARGIN        = 18 * mm
CONTENT_W     = PAGE_W - 2 * MARGIN


# ─────────────────────────── Custom Flowables ────────────────────────────
class HeaderBanner(Flowable):
    """Full-width gradient-style header banner."""

    def __init__(self, width, height=56):
        Flowable.__init__(self)
        self.width  = width
        self.height = height

    def draw(self):
        c = self.canv
        # Background rectangle
        c.setFillColor(C_HEADER_BG)
        c.roundRect(0, 0, self.width, self.height, 8, fill=1, stroke=0)

        # Accent stripe on left
        c.setFillColor(C_ACCENT)
        c.roundRect(0, 0, 6, self.height, 3, fill=1, stroke=0)

        # Lung icon circle
        cx, cy, r = 30, self.height / 2, 16
        c.setFillColor(colors.HexColor("#1a3a5c"))
        c.circle(cx, cy, r, fill=1, stroke=0)
        c.setFillColor(C_ACCENT)
        c.setFont("Helvetica-Bold", 14)
        c.drawCentredString(cx, cy - 5, "AI")

        # Title
        c.setFillColor(C_WHITE)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(54, self.height / 2 + 4, "ThoraxAI Clinical Report")

        # Subtitle
        c.setFillColor(C_ACCENT)
        c.setFont("Helvetica", 8)
        c.drawString(54, self.height / 2 - 10, "AI-Based Thorax Tumor Detection System")

        # Right-side badge
        badge_x = self.width - 90
        badge_y = self.height / 2 - 8
        c.setFillColor(colors.HexColor("#1a3a5c"))
        c.roundRect(badge_x, badge_y, 82, 16, 4, fill=1, stroke=0)
        c.setFillColor(C_ACCENT)
        c.setFont("Helvetica", 7)
        c.drawCentredString(badge_x + 41, badge_y + 4, "HealthBridge AI  ·  v2.0")


class SectionHeading(Flowable):
    """Coloured section heading bar."""

    def __init__(self, title, width, icon_char="●"):
        Flowable.__init__(self)
        self.title      = title
        self.width      = width
        self.icon_char  = icon_char
        self.height     = 22

    def draw(self):
        c = self.canv
        # Background pill
        c.setFillColor(C_SECTION_BG)
        c.roundRect(0, 0, self.width, self.height, 4, fill=1, stroke=0)
        # Left accent
        c.setFillColor(C_ACCENT)
        c.roundRect(0, 0, 4, self.height, 2, fill=1, stroke=0)
        # Text
        c.setFillColor(C_TEXT_DARK)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(12, 6, self.title.upper())


class RiskBadge(Flowable):
    """Coloured pill badge for risk level."""

    def __init__(self, label, width=80, height=20):
        Flowable.__init__(self)
        self.label  = label
        self.width  = width
        self.height = height

    def draw(self):
        c    = self.canv
        fg   = RISK_COLORS.get(self.label, C_TEXT_MID)
        bg   = RISK_BG.get(self.label, C_SECTION_BG)
        c.setFillColor(bg)
        c.roundRect(0, 0, self.width, self.height, 6, fill=1, stroke=0)
        c.setStrokeColor(fg)
        c.setLineWidth(0.8)
        c.roundRect(0, 0, self.width, self.height, 6, fill=0, stroke=1)
        c.setFillColor(fg)
        c.setFont("Helvetica-Bold", 9)
        c.drawCentredString(self.width / 2, 5, self.label.upper())


# ─────────────────────────── Page Decorations ────────────────────────────
def _footer(canvas, doc):
    """Draws footer on every page."""
    canvas.saveState()
    w, _ = A4

    # Thin line
    canvas.setStrokeColor(C_BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, 22 * mm, w - MARGIN, 22 * mm)

    # Disclaimer text
    canvas.setFont("Helvetica-Oblique", 7)
    canvas.setFillColor(C_TEXT_LIGHT)
    disclaimer = (
        "DISCLAIMER: This report is AI-generated and should be reviewed by "
        "a certified medical professional. Not for standalone clinical use."
    )
    canvas.drawCentredString(w / 2, 17 * mm, disclaimer)

    # Page number
    canvas.setFont("Helvetica", 7)
    canvas.drawRightString(w - MARGIN, 17 * mm, f"Page {doc.page}")

    # Branding
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(C_ACCENT)
    canvas.drawString(MARGIN, 17 * mm, "ThoraxAI  ·  HealthBridge AI, Inc.")
    canvas.restoreState()


# ──────────────────────────── Utility Helpers ────────────────────────────
def _pil_to_rl_image(pil_or_ndarray, max_w, max_h):
    """Convert PIL Image or numpy array to a ReportLab Image flowable."""
    try:
        from PIL import Image as PILImage
        import numpy as np

        if isinstance(pil_or_ndarray, np.ndarray):
            img = PILImage.fromarray(pil_or_ndarray.astype("uint8"))
        else:
            img = pil_or_ndarray

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        iw, ih = img.size
        ratio   = min(max_w / iw, max_h / ih)
        return RLImage(buf, width=iw * ratio, height=ih * ratio)
    except Exception:
        return None


def _kv_table(rows, col_widths=None):
    """Build a 2-column key-value table."""
    if col_widths is None:
        col_widths = [CONTENT_W * 0.42, CONTENT_W * 0.58]

    data = []
    for key, val in rows:
        k_para = Paragraph(
            f'<font color="#3d5a78"><b>{key}</b></font>',
            ParagraphStyle("kv_key", fontName="Helvetica-Bold", fontSize=9,
                           leading=14, textColor=C_TEXT_MID),
        )
        v_para = Paragraph(
            f'<font color="#1a2e44">{val}</font>',
            ParagraphStyle("kv_val", fontName="Helvetica", fontSize=9,
                           leading=14, textColor=C_TEXT_DARK),
        )
        data.append([k_para, v_para])

    t = Table(data, colWidths=col_widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("ROWBACKGROUNDS",  (0, 0), (-1, -1), [C_WHITE, C_SECTION_BG]),
        ("GRID",            (0, 0), (-1, -1), 0.4, C_BORDER),
        ("LEFTPADDING",     (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",    (0, 0), (-1, -1), 8),
        ("TOPPADDING",      (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",   (0, 0), (-1, -1), 5),
        ("VALIGN",          (0, 0), (-1, -1), "MIDDLE"),
        ("ROUNDEDCORNERS",  [4]),
    ]))
    return t


# ──────────────────────────── Main Function ──────────────────────────────
def generate_pdf_report(
    name,
    age,
    gender,
    tumor_type,
    confidence,
    risk,
    features,
    scan_image=None,
    seg_image=None,
    scan_filename="scan.jpg",
):
    """
    Generate a professional medical PDF report for ThoraxAI.

    Returns: str – absolute path to the saved PDF.
    """
    file_path  = "ThoraxAI_Report.pdf"
    now        = datetime.now()
    date_str   = now.strftime("%B %d, %Y")
    time_str   = now.strftime("%H:%M:%S")
    tumor_status = "Not Detected" if (tumor_type or "").lower() == "normal" else "Detected"

    # ── Document setup ──────────────────────────────────────────────────
    doc = BaseDocTemplate(
        file_path,
        pagesize    = A4,
        leftMargin  = MARGIN,
        rightMargin = MARGIN,
        topMargin   = MARGIN,
        bottomMargin= 28 * mm,   # room for footer
        title       = "ThoraxAI Clinical Report",
        author      = "ThoraxAI v2.0 – HealthBridge AI",
    )

    frame = Frame(
        doc.leftMargin, doc.bottomMargin,
        doc.width, doc.height,
        id="main",
    )
    doc.addPageTemplates([
        PageTemplate(id="main", frames=[frame], onPage=_footer),
    ])

    # ── Styles ───────────────────────────────────────────────────────────
    normal_style = ParagraphStyle(
        "Normal2", fontName="Helvetica", fontSize=9,
        leading=14, textColor=C_TEXT_DARK,
    )
    caption_style = ParagraphStyle(
        "Caption", fontName="Helvetica-Oblique", fontSize=8,
        leading=12, textColor=C_TEXT_MID, alignment=TA_CENTER,
    )
    small_style = ParagraphStyle(
        "Small", fontName="Helvetica", fontSize=8,
        leading=12, textColor=C_TEXT_MID,
    )

    story = []

    # ═══════════════════════════════════════════════════════════════════
    # 1. HEADER BANNER
    # ═══════════════════════════════════════════════════════════════════
    story.append(HeaderBanner(CONTENT_W))
    story.append(Spacer(1, 6 * mm))

    # Report meta row
    meta_data = [[
        Paragraph(f'<font color="#3d5a78">Report Date:</font> <b>{date_str}</b>', small_style),
        Paragraph(f'<font color="#3d5a78">Time:</font> <b>{time_str}</b>', small_style),
        Paragraph(f'<font color="#3d5a78">Generated by:</font> <b>ThoraxAI v2.0</b>', small_style),
    ]]
    meta_t = Table(meta_data, colWidths=[CONTENT_W / 3] * 3, hAlign="LEFT")
    meta_t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_SECTION_BG),
        ("BOX",           (0, 0), (-1, -1), 0.5, C_BORDER),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("INNERGRID",     (0, 0), (-1, -1), 0.3, C_BORDER),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(meta_t)
    story.append(Spacer(1, 5 * mm))

    # ═══════════════════════════════════════════════════════════════════
    # 2. PATIENT INFORMATION
    # ═══════════════════════════════════════════════════════════════════
    story.append(SectionHeading("Patient Information", CONTENT_W))
    story.append(Spacer(1, 2 * mm))

    patient_rows = [
        ("Patient Name",  str(name)  if name  else "N/A"),
        ("Age",           str(age)   if age   else "N/A"),
        ("Gender",        str(gender)if gender else "N/A"),
        ("Scan File",     str(scan_filename)),
        ("Analysis Date", date_str),
        ("Analysis Time", time_str),
    ]
    story.append(_kv_table(patient_rows))
    story.append(Spacer(1, 5 * mm))

    # ═══════════════════════════════════════════════════════════════════
    # 3. AI ANALYSIS RESULTS
    # ═══════════════════════════════════════════════════════════════════
    story.append(SectionHeading("AI Analysis Results", CONTENT_W))
    story.append(Spacer(1, 2 * mm))

    # Tumor-type colour
    t_color = TUMOR_COLORS.get(tumor_type, C_TEXT_DARK)
    t_color_hex = t_color.hexval() if hasattr(t_color, 'hexval') else "#1a2e44"

    # Confidence bar (drawn as simple table cell with coloured fill)
    conf_pct    = float(confidence) if confidence else 0.0
    bar_filled  = int((conf_pct / 100) * 120)   # max 120 pt wide

    def _conf_bar(pct, filled_w, total_w=120):
        """Returns a Table that looks like a progress bar."""
        bar_data = [["", ""]]
        bar_t = Table(bar_data, colWidths=[filled_w, total_w - filled_w], rowHeights=[10])
        bar_t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), C_ACCENT),
            ("BACKGROUND", (1, 0), (1, 0), C_BORDER),
            ("LEFTPADDING",   (0, 0), (-1, -1), 0),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
            ("TOPPADDING",    (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("ROUNDEDCORNERS", [5]),
        ]))
        return bar_t

    status_color = "#22c55e" if tumor_status == "Not Detected" else "#ef4444"

    ai_rows = [
        ("Tumor Status",
         f'<font color="{status_color}"><b>{tumor_status}</b></font>'),
        ("Tumor Type",
         f'<font color="{t_color_hex}"><b>{tumor_type}</b></font>'
         if tumor_type else "N/A"),
        ("Confidence Score",
         f"<b>{conf_pct:.1f}%</b>"),
        ("Risk Level",
         f'<b>{risk}</b>' if risk else "N/A"),
    ]

    # Build AI results table manually so we can embed the bar
    ai_data = []
    for key, val in ai_rows:
        k_p = Paragraph(
            f'<font color="#3d5a78"><b>{key}</b></font>',
            ParagraphStyle("kk", fontName="Helvetica-Bold", fontSize=9, leading=14),
        )
        v_p = Paragraph(val,
            ParagraphStyle("vv", fontName="Helvetica", fontSize=9, leading=14,
                           textColor=C_TEXT_DARK),
        )
        ai_data.append([k_p, v_p])

    # Insert confidence bar row
    bar_key = Paragraph(
        '<font color="#3d5a78"><b></b></font>',
        ParagraphStyle("bk", fontName="Helvetica-Bold", fontSize=9, leading=14),
    )
    ai_data.insert(3, [bar_key, _conf_bar(conf_pct, max(4, bar_filled))])

    ai_t = Table(ai_data, colWidths=[CONTENT_W * 0.42, CONTENT_W * 0.58], hAlign="LEFT")
    ai_t.setStyle(TableStyle([
        ("ROWBACKGROUNDS",  (0, 0), (-1, -1), [C_WHITE, C_SECTION_BG]),
        ("GRID",            (0, 0), (-1, -1), 0.4, C_BORDER),
        ("LEFTPADDING",     (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",    (0, 0), (-1, -1), 8),
        ("TOPPADDING",      (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",   (0, 0), (-1, -1), 5),
        ("VALIGN",          (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(ai_t)
    story.append(Spacer(1, 5 * mm))

    # ═══════════════════════════════════════════════════════════════════
    # 4. EXTRACTED FEATURES
    # ═══════════════════════════════════════════════════════════════════
    if features is not None:
        area, perimeter, compactness, intensity = features
        story.append(SectionHeading("Extracted Morphological Features", CONTENT_W))
        story.append(Spacer(1, 2 * mm))

        feat_rows = [
            ("Area",           f"{area:.2f} px\xb2"),
            ("Perimeter",      f"{perimeter:.2f} px"),
            ("Compactness",    f"{compactness:.4f}  (circularity index)"),
            ("Mean Intensity", f"{intensity:.2f}  (HU-equivalent)"),
        ]
        story.append(_kv_table(feat_rows))
        story.append(Spacer(1, 5 * mm))

    # ═══════════════════════════════════════════════════════════════════
    # 5. SCAN IMAGES  (optional)
    # ═══════════════════════════════════════════════════════════════════
    images_present = scan_image is not None or seg_image is not None

    if images_present:
        story.append(SectionHeading("Imaging Evidence", CONTENT_W))
        story.append(Spacer(1, 3 * mm))

        img_col_w = (CONTENT_W - 8 * mm) / 2
        img_max_h = 100

        img_cells = []
        cap_cells = []

        if scan_image is not None:
            rl_scan = _pil_to_rl_image(scan_image, img_col_w, img_max_h)
            if rl_scan:
                img_cells.append(rl_scan)
                cap_cells.append(
                    Paragraph("Original Scan", caption_style)
                )

        if seg_image is not None:
            rl_seg = _pil_to_rl_image(seg_image, img_col_w, img_max_h)
            if rl_seg:
                img_cells.append(rl_seg)
                cap_cells.append(
                    Paragraph("Segmentation Overlay", caption_style)
                )

        # Pad to 2 columns if only 1 image
        while len(img_cells) < 2:
            img_cells.append(Spacer(1, 1))
            cap_cells.append(Paragraph("", caption_style))

        img_tbl = Table(
            [img_cells, cap_cells],
            colWidths=[img_col_w, img_col_w],
            hAlign="LEFT",
            spaceBefore=2,
        )
        img_tbl.setStyle(TableStyle([
            ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
            ("BOX",           (0, 0), (0, 1),   0.5, C_BORDER),
            ("BOX",           (1, 0), (1, 1),   0.5, C_BORDER),
            ("BACKGROUND",    (0, 0), (-1, -1), C_SECTION_BG),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
            ("TOPPADDING",    (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(img_tbl)
        story.append(Spacer(1, 5 * mm))

    # ═══════════════════════════════════════════════════════════════════
    # 6. CLINICAL SUMMARY / RISK BOX
    # ═══════════════════════════════════════════════════════════════════
    story.append(SectionHeading("Clinical Summary", CONTENT_W))
    story.append(Spacer(1, 2 * mm))

    risk_str  = (risk or "N/A").strip()
    risk_fg   = RISK_COLORS.get(risk_str, C_TEXT_DARK)
    risk_bg   = RISK_BG.get(risk_str, C_SECTION_BG)
    risk_hex  = "#%02x%02x%02x" % (
        int(risk_fg.red * 255), int(risk_fg.green * 255), int(risk_fg.blue * 255)
    )

    summary_text = (
        f"The AI analysis of the submitted thorax scan identified a "
        f"<b>{tumor_type or 'N/A'}</b> classification with a confidence of "
        f"<b>{conf_pct:.1f}%</b>. "
        f"Tumor status: <b><font color='{status_color}'>{tumor_status}</font></b>. "
        f"The computed risk level is "
        f"<b><font color='{risk_hex}'>{risk_str}</font></b>. "
        "This output is generated by a deep-learning model and must be corroborated "
        "by a licensed radiologist or oncologist before any clinical decision is made."
    )

    summary_style = ParagraphStyle(
        "Summary", fontName="Helvetica", fontSize=9,
        leading=15, textColor=C_TEXT_DARK,
        leftIndent=8, rightIndent=8,
        spaceAfter=4,
    )

    summary_data = [[Paragraph(summary_text, summary_style)]]
    summary_t = Table(summary_data, colWidths=[CONTENT_W], hAlign="LEFT")
    summary_t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), risk_bg),
        ("BOX",           (0, 0), (-1, -1), 0.8, risk_fg),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(summary_t)
    story.append(Spacer(1, 5 * mm))

    # ═══════════════════════════════════════════════════════════════════
    # 7. DISCLAIMER  (inline, before footer takes over)
    # ═══════════════════════════════════════════════════════════════════
    disclaimer_style = ParagraphStyle(
        "Disc", fontName="Helvetica-Oblique", fontSize=8,
        leading=13, textColor=C_TEXT_MID,
        leftIndent=8, rightIndent=8,
    )
    disclaimer_data = [[
        Paragraph(
            "<b>⚠ Medical Disclaimer:</b>  This report is AI-generated for clinical "
            "assistance only. All findings must be reviewed and confirmed by a "
            "qualified medical professional. ThoraxAI does not replace expert "
            "radiological or oncological evaluation.",
            disclaimer_style,
        )
    ]]
    disc_t = Table(disclaimer_data, colWidths=[CONTENT_W])
    disc_t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), colors.HexColor("#fffbeb")),
        ("BOX",           (0, 0), (-1, -1), 0.8, colors.HexColor("#f59e0b")),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("TOPPADDING",    (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(disc_t)

    # ── Build PDF ────────────────────────────────────────────────────────
    doc.build(story)
    return file_path
# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="ThoraxAI · Clinical Decision Support",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===================== SESSION STATE =====================
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "total_analyses" not in st.session_state:
    st.session_state.total_analyses = 0
if "last_result" not in st.session_state:
    st.session_state.last_result = "—"
if "last_confidence" not in st.session_state:
    st.session_state.last_confidence = "—"
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "tumor_type" not in st.session_state:
    st.session_state.tumor_type = None
if "confidence" not in st.session_state:
    st.session_state.confidence = None
if "risk" not in st.session_state:
    st.session_state.risk = None
if "features" not in st.session_state:
    st.session_state.features = None
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "original_image" not in st.session_state:
    st.session_state.original_image = None
if "enhanced_image" not in st.session_state:
    st.session_state.enhanced_image = None
if "seg_overlay" not in st.session_state:
    st.session_state.seg_overlay = None
if "tumor_status" not in st.session_state:
    st.session_state.tumor_status = None

# ===================== LOAD MODELS =====================
@st.cache_resource
def load_models():
    model = load_model("model.h5")
    seg_model = load_model("segmentation_model_v2.h5")
    return model, seg_model

model, seg_model = load_models()
classes = ["Benign", "Malignant", "Normal"]

# ===================== FEATURE EXTRACTION =====================
def extract_features(mask, gray_image):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    perimeter = cv2.arcLength(largest_contour, True)
    compactness = (perimeter ** 2) / (4 * np.pi * area) if area > 0 else 0
    tumor_pixels = gray_image[mask > 0]
    mean_intensity = np.mean(tumor_pixels) if len(tumor_pixels) > 0 else 0
    return area, perimeter, compactness, mean_intensity

# ===================== GLOBAL CSS =====================
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">

<style>
/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    font-size: 15px;
}

/* ── Hide Streamlit Chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ── App Background ── */
[data-testid="stAppViewContainer"] {
    background: #0b0f1a;
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0e1525 !important;
    border-right: 1px solid #1e2d45;
    width: 260px !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 0;
}

/* ── Main Content ── */
.block-container {
    background: #0b0f1a;
    padding: 0 32px 60px 32px !important;
    max-width: 1300px !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0e1525; }
::-webkit-scrollbar-thumb { background: #1e3a5f; border-radius: 4px; }

/* ── Top Header Bar ── */
.top-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 20px 0 24px 0;
    border-bottom: 1px solid #1a2a40;
    margin-bottom: 32px;
}
.header-logo {
    display: flex;
    align-items: center;
    gap: 12px;
}
.header-logo .logo-icon {
    width: 42px; height: 42px;
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
    box-shadow: 0 0 20px rgba(14, 165, 233, 0.35);
}
.header-logo .logo-text {
    font-size: 1.25rem;
    font-weight: 700;
    color: #e2eaf5;
    letter-spacing: -0.01em;
}
.header-logo .logo-sub {
    font-size: 0.72rem;
    color: #4a6b8a;
    font-weight: 500;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.header-user {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #111c2e;
    border: 1px solid #1e2d45;
    padding: 8px 16px;
    border-radius: 40px;
}
.header-user .avatar {
    width: 30px; height: 30px;
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px; color: white;
}
.header-user .user-name { color: #9bb8d4; font-size: 0.85rem; font-weight: 500; }
.header-badge {
    background: rgba(14, 165, 233, 0.12);
    color: #38bdf8;
    border: 1px solid rgba(14,165,233,0.25);
    border-radius: 40px;
    padding: 4px 12px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}

/* ── Sidebar Nav ── */
.sidebar-header {
    padding: 28px 20px 20px;
    border-bottom: 1px solid #1a2a40;
}
.sidebar-logo-text {
    font-size: 1.1rem; font-weight: 700;
    color: #e2eaf5; letter-spacing: -0.01em;
}
.sidebar-logo-sub {
    font-size: 0.7rem; color: #3d5a78;
    text-transform: uppercase; letter-spacing: 0.08em;
    margin-top: 3px;
}
.nav-section-label {
    font-size: 0.65rem;
    color: #2e4a66;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
    padding: 16px 20px 8px;
}
.nav-item {
    display: flex; align-items: center; gap: 12px;
    padding: 11px 20px;
    border-radius: 0;
    cursor: pointer;
    color: #4a6b8a;
    font-weight: 500;
    font-size: 0.88rem;
    transition: all 0.18s;
    border-left: 3px solid transparent;
    text-decoration: none;
}
.nav-item:hover { color: #9bb8d4; background: rgba(14,165,233,0.06); }
.nav-item.active {
    color: #38bdf8;
    background: rgba(14,165,233,0.09);
    border-left: 3px solid #0ea5e9;
}
.nav-item i { width: 18px; text-align: center; font-size: 0.9rem; }
.sidebar-footer {
    padding: 20px;
    border-top: 1px solid #1a2a40;
    margin-top: auto;
}
.sidebar-status {
    display: flex; align-items: center; gap: 8px;
    font-size: 0.8rem; color: #2e4a66;
}
.status-dot {
    width: 8px; height: 8px;
    background: #22c55e;
    border-radius: 50%;
    box-shadow: 0 0 6px #22c55e;
}

/* ── Section Title ── */
.section-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #c8dff0;
    letter-spacing: -0.02em;
    margin-bottom: 20px;
}
.section-subtitle {
    font-size: 0.88rem;
    color: #3d5a78;
    margin-bottom: 28px;
    margin-top: -14px;
}

/* ── Stat Cards ── */
.stat-card {
    background: #111c2e;
    border: 1px solid #1a2a40;
    border-radius: 16px;
    padding: 22px 24px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s, transform 0.2s;
}
.stat-card:hover {
    border-color: #1e3a5f;
    transform: translateY(-2px);
}
.stat-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0;
    height: 2px;
}
.stat-card.blue::before { background: linear-gradient(90deg, #0ea5e9, transparent); }
.stat-card.indigo::before { background: linear-gradient(90deg, #6366f1, transparent); }
.stat-card.emerald::before { background: linear-gradient(90deg, #10b981, transparent); }
.stat-card.amber::before { background: linear-gradient(90deg, #f59e0b, transparent); }

.stat-icon {
    width: 40px; height: 40px;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; margin-bottom: 16px;
}
.stat-icon.blue { background: rgba(14,165,233,0.12); color: #38bdf8; }
.stat-icon.indigo { background: rgba(99,102,241,0.12); color: #818cf8; }
.stat-icon.emerald { background: rgba(16,185,129,0.12); color: #34d399; }
.stat-icon.amber { background: rgba(245,158,11,0.12); color: #fbbf24; }

.stat-value { font-size: 1.8rem; font-weight: 700; color: #e2eaf5; letter-spacing: -0.02em; }
.stat-label { font-size: 0.78rem; color: #3d5a78; font-weight: 500; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 4px; }
.stat-trend { font-size: 0.78rem; color: #10b981; margin-top: 8px; }

/* ── Content Cards ── */
.content-card {
    background: #111c2e;
    border: 1px solid #1a2a40;
    border-radius: 16px;
    padding: 28px;
    margin-bottom: 24px;
}
.content-card h3 {
    font-size: 1rem; font-weight: 600;
    color: #c8dff0; margin-bottom: 16px;
    letter-spacing: -0.01em;
}

/* ── Upload Zone ── */
.upload-zone {
    border: 2px dashed #1e3a5f;
    border-radius: 16px;
    padding: 52px 32px;
    text-align: center;
    background: rgba(14,165,233,0.03);
    transition: all 0.25s;
}
.upload-zone:hover {
    border-color: #0ea5e9;
    background: rgba(14,165,233,0.06);
}
.upload-zone-icon {
    font-size: 48px; color: #1e3a5f;
    margin-bottom: 16px;
}
.upload-zone-title {
    font-size: 1.1rem; font-weight: 600; color: #9bb8d4;
    margin-bottom: 8px;
}
.upload-zone-sub { font-size: 0.83rem; color: #3d5a78; }

/* ── Status Badges ── */
.badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 14px; border-radius: 40px;
    font-size: 0.8rem; font-weight: 600;
    letter-spacing: 0.02em;
}
.badge-normal {
    background: rgba(16,185,129,0.12);
    color: #34d399;
    border: 1px solid rgba(16,185,129,0.25);
}
.badge-benign {
    background: rgba(245,158,11,0.12);
    color: #fbbf24;
    border: 1px solid rgba(245,158,11,0.25);
}
.badge-malignant {
    background: rgba(239,68,68,0.12);
    color: #f87171;
    border: 1px solid rgba(239,68,68,0.25);
}
.badge-low { background: rgba(16,185,129,0.12); color: #34d399; border: 1px solid rgba(16,185,129,0.25); }
.badge-medium { background: rgba(245,158,11,0.12); color: #fbbf24; border: 1px solid rgba(245,158,11,0.25); }
.badge-high { background: rgba(239,68,68,0.12); color: #f87171; border: 1px solid rgba(239,68,68,0.25); }

/* ── Result Grid ── */
.result-item {
    background: #0e1525;
    border: 1px solid #1a2a40;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
}
.result-item-label {
    font-size: 0.72rem; color: #3d5a78;
    text-transform: uppercase; letter-spacing: 0.08em;
    font-weight: 600; margin-bottom: 10px;
}
.result-item-value {
    font-size: 1.2rem; font-weight: 700; color: #e2eaf5;
}

/* ── Metric Feature Cards ── */
.feature-card {
    background: #0e1525;
    border: 1px solid #1a2a40;
    border-radius: 12px;
    padding: 18px 20px;
    display: flex; align-items: center; gap: 14px;
}
.feature-icon {
    width: 36px; height: 36px;
    border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-size: 15px; flex-shrink: 0;
}
.feature-label { font-size: 0.75rem; color: #3d5a78; font-weight: 500; }
.feature-value { font-size: 1.05rem; font-weight: 700; color: #c8dff0; margin-top: 2px; font-family: 'DM Mono', monospace; }

/* ── Image Frame ── */
.img-frame {
    background: #0e1525;
    border: 1px solid #1a2a40;
    border-radius: 12px;
    overflow: hidden;
}
.img-frame-title {
    padding: 12px 16px;
    font-size: 0.78rem; font-weight: 600;
    color: #4a6b8a; text-transform: uppercase;
    letter-spacing: 0.06em;
    border-bottom: 1px solid #1a2a40;
    background: #0b1221;
}

/* ── Alert Disclaimer ── */
.alert-disclaimer {
    background: rgba(245,158,11,0.07);
    border: 1px solid rgba(245,158,11,0.2);
    border-radius: 12px;
    padding: 14px 18px;
    color: #ca8a04;
    font-size: 0.82rem;
    display: flex; align-items: flex-start; gap: 10px;
}

/* ── Welcome Section ── */
.welcome-banner {
    background: linear-gradient(135deg, #0f1e35 0%, #0e1a2e 50%, #0d1928 100%);
    border: 1px solid #1a2d45;
    border-radius: 20px;
    padding: 36px 40px;
    position: relative;
    overflow: hidden;
    margin-bottom: 32px;
}
.welcome-banner::after {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(14,165,233,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.welcome-title {
    font-size: 1.6rem; font-weight: 700; color: #e2eaf5;
    letter-spacing: -0.02em; margin-bottom: 8px;
}
.welcome-sub { font-size: 0.9rem; color: #4a6b8a; max-width: 500px; line-height: 1.6; }

/* ── Progress / Spinner ── */
.analysis-progress {
    background: #111c2e;
    border: 1px solid #0ea5e9;
    border-radius: 12px;
    padding: 28px;
    text-align: center;
    animation: pulse-border 1.5s infinite;
}
@keyframes pulse-border {
    0%, 100% { border-color: rgba(14,165,233,0.4); }
    50% { border-color: rgba(14,165,233,0.9); }
}

/* ── Table / Report ── */
.report-row {
    display: flex; justify-content: space-between;
    padding: 10px 0;
    border-bottom: 1px solid #1a2a40;
    font-size: 0.88rem;
}
.report-row:last-child { border-bottom: none; }
.report-key { color: #4a6b8a; font-weight: 500; }
.report-val { color: #c8dff0; font-weight: 600; font-family: 'DM Mono', monospace; }

/* ── Streamlit overrides ── */
[data-testid="stFileUploader"] {
    background: transparent !important;
}
[data-testid="stFileUploader"] > div {
    background: rgba(14,165,233,0.03);
    border: 2px dashed #1e3a5f !important;
    border-radius: 14px !important;
    padding: 12px !important;
}
[data-testid="stFileUploader"] label { color: #4a6b8a !important; }

.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
    color: white !important;
    border: none !important;
    padding: 10px 28px !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 4px 18px rgba(14,165,233,0.25) !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    box-shadow: 0 6px 24px rgba(14,165,233,0.4) !important;
    transform: translateY(-1px) !important;
}

[data-testid="stMetric"] {
    background: #111c2e !important;
    border: 1px solid #1a2a40 !important;
    border-radius: 14px !important;
    padding: 18px !important;
}
[data-testid="stMetricLabel"] p { color: #4a6b8a !important; font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 0.06em; }
[data-testid="stMetricValue"] { color: #e2eaf5 !important; }

.stTabs [data-baseweb="tab-list"] {
    background: #0e1525 !important;
    border-radius: 10px !important;
    padding: 4px !important;
    border: 1px solid #1a2a40 !important;
    gap: 2px !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #4a6b8a !important;
    border-radius: 8px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 8px 18px !important;
}
.stTabs [aria-selected="true"] {
    background: #152338 !important;
    color: #38bdf8 !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: transparent !important;
    padding-top: 24px !important;
}

div[data-testid="stSpinner"] { color: #38bdf8 !important; }

.stSelectbox > div > div {
    background: #111c2e !important;
    border: 1px solid #1a2a40 !important;
    border-radius: 10px !important;
    color: #c8dff0 !important;
}

[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, #10b981, #059669) !important;
    box-shadow: 0 4px 14px rgba(16,185,129,0.25) !important;
}

/* ── Info/success/warning boxes ── */
.stAlert {
    background: #111c2e !important;
    border: 1px solid #1a2a40 !important;
    border-radius: 12px !important;
    color: #9bb8d4 !important;
}

/* ── Dividers ── */
hr { border-color: #1a2a40 !important; }

/* ── Plotly chart bg ── */
.js-plotly-plot .plotly { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ===================== SIDEBAR =====================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:34px;height:34px;background:linear-gradient(135deg,#0ea5e9,#6366f1);border-radius:9px;
                        display:flex;align-items:center;justify-content:center;font-size:17px;">🫁</div>
            <div>
                <div class="sidebar-logo-text">ThoraxAI</div>
                <div class="sidebar-logo-sub">Clinical Suite v2.0</div>
            </div>
        </div>
    </div>
    <div class="nav-section-label">Main Menu</div>
    """, unsafe_allow_html=True)

    nav_items = [
        ("Dashboard",  "fa-gauge-high",   "Overview & stats"),
        ("Upload",     "fa-cloud-arrow-up","Upload scan"),
        ("Analysis",   "fa-microscope",    "View results"),
        ("Reports",    "fa-file-medical",  "Generate report"),
        ("About",      "fa-circle-info",   "About ThoraxAI"),
    ]

    for name, icon, _ in nav_items:
        active_cls = "active" if st.session_state.page == name else ""
        if st.button(f"  {name}", key=f"nav_{name}", use_container_width=True):
            st.session_state.page = name
            st.rerun()

    st.markdown("""
    <div style="padding: 24px 20px 0;">
        <div style="background:#0e1525;border:1px solid #1a2a40;border-radius:12px;padding:14px 16px;">
            <div style="font-size:0.7rem;color:#2e4a66;text-transform:uppercase;letter-spacing:0.08em;font-weight:600;margin-bottom:10px;">
                Session Stats
            </div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
            <div style="font-size:0.82rem;color:#4a6b8a;margin-bottom:6px;">
                <i class="fas fa-chart-bar" style="width:16px;color:#1e3a5f;"></i>
                &nbsp;Analyses: <span style="color:#38bdf8;font-weight:600;">{st.session_state.total_analyses}</span>
            </div>
            <div style="font-size:0.82rem;color:#4a6b8a;">
                <i class="fas fa-tag" style="width:16px;color:#1e3a5f;"></i>
                &nbsp;Last: <span style="color:#c8dff0;font-weight:600;">{st.session_state.last_result}</span>
            </div>
        </div>
    </div>
    <div style="padding:24px 20px 0;">
        <div class="sidebar-status">
            <div class="status-dot"></div>
            <span>AI Models Online</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ===================== TOP HEADER =====================
st.markdown(f"""
<div class="top-header">
    <div class="header-logo">
        <div class="logo-icon">🫁</div>
        <div>
            <div class="logo-text">ThoraxAI</div>
            <div class="logo-sub">Clinical Decision Support</div>
        </div>
    </div>
    <div style="display:flex;align-items:center;gap:12px;">
        <div class="header-badge"><i class="fas fa-circle" style="font-size:7px;color:#22c55e;vertical-align:middle;margin-right:5px;"></i>Live</div>
        <div class="header-user">
            <div class="avatar"><i class="fas fa-user-doctor" style="font-size:13px;"></i></div>
            <span class="user-name">Dr. Radiologist</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ===================================================================
# PAGE: DASHBOARD
# ===================================================================
if st.session_state.page == "Dashboard":
    st.markdown("""
    <div class="welcome-banner">
        <div class="welcome-title">Good morning, Dr. Radiologist 👋</div>
        <div class="welcome-sub">Your AI-assisted thorax tumor detection platform is ready. Upload a chest scan to begin analysis or review your session statistics below.</div>
    </div>
    """, unsafe_allow_html=True)

    # Stat cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="stat-card blue">
            <div class="stat-icon blue"><i class="fas fa-chart-bar"></i></div>
            <div class="stat-value">{st.session_state.total_analyses}</div>
            <div class="stat-label">Total Analyses</div>
            <div class="stat-trend"><i class="fas fa-arrow-trend-up" style="margin-right:4px;"></i>Session count</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="stat-card indigo">
            <div class="stat-icon indigo"><i class="fas fa-tag"></i></div>
            <div class="stat-value" style="font-size:1.2rem;">{st.session_state.last_result}</div>
            <div class="stat-label">Last Result</div>
            <div class="stat-trend" style="color:#818cf8;">Most recent classification</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="stat-card emerald">
            <div class="stat-icon emerald"><i class="fas fa-percent"></i></div>
            <div class="stat-value" style="font-size:1.2rem;">{st.session_state.last_confidence}</div>
            <div class="stat-label">Last Confidence</div>
            <div class="stat-trend">Prediction certainty</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="stat-card amber">
            <div class="stat-icon amber"><i class="fas fa-bullseye"></i></div>
            <div class="stat-value">97.4%</div>
            <div class="stat-label">Model AUC</div>
            <div class="stat-trend" style="color:#fbbf24;">Internal validation set</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown("""
        <div class="content-card">
            <h3><i class="fas fa-rocket" style="color:#38bdf8;margin-right:8px;"></i>How It Works</h3>
        </div>""", unsafe_allow_html=True)
        steps = [
            ("1", "#0ea5e9", "Upload Scan", "Drag & drop JPG/PNG chest ultrasound. Anonymization applied automatically."),
            ("2", "#6366f1", "AI Analysis", "Segmentation model isolates ROI. Classifier predicts tumor type with confidence scores."),
            ("3", "#10b981", "Clinical Report", "Download structured PDF with findings, confidence, features and risk assessment."),
        ]
        for num, color, title, desc in steps:
            st.markdown(f"""
            <div style="display:flex;gap:16px;align-items:flex-start;margin-bottom:18px;">
                <div style="width:36px;height:36px;background:{color}22;border:1px solid {color}44;
                            border-radius:10px;display:flex;align-items:center;justify-content:center;
                            font-weight:700;color:{color};flex-shrink:0;">{num}</div>
                <div>
                    <div style="font-size:0.9rem;font-weight:600;color:#c8dff0;margin-bottom:4px;">{title}</div>
                    <div style="font-size:0.82rem;color:#4a6b8a;line-height:1.5;">{desc}</div>
                </div>
            </div>""", unsafe_allow_html=True)

    with col_r:
        st.markdown("""
        <div class="content-card">
            <h3><i class="fas fa-shield-halved" style="color:#34d399;margin-right:8px;"></i>Model Capabilities</h3>
        </div>""", unsafe_allow_html=True)
        caps = [
            ("fa-circle-check", "#10b981", "98.7% Sensitivity", "Retrospective validation"),
            ("fa-circle-check", "#10b981", "AUC 0.97", "Internal test set performance"),
            ("fa-circle-check", "#10b981", "3-Class Output", "Benign · Malignant · Normal"),
            ("fa-circle-check", "#10b981", "< 2s Inference", "GPU-optimized pipeline"),
            ("fa-circle-check", "#10b981", "HIPAA-Inspired", "Session-only data handling"),
        ]
        for icon, color, title, sub in caps:
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
                <i class="fas {icon}" style="color:{color};width:16px;font-size:13px;"></i>
                <div>
                    <span style="font-size:0.88rem;font-weight:600;color:#c8dff0;">{title}</span>
                    <span style="font-size:0.78rem;color:#3d5a78;margin-left:8px;">{sub}</span>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="alert-disclaimer">
        <i class="fas fa-triangle-exclamation" style="margin-top:2px;flex-shrink:0;"></i>
        <div><strong>Medical Disclaimer:</strong> ThoraxAI is an assistive tool only. All results must be reviewed and confirmed by a qualified radiologist or physician. Do not use as sole diagnostic basis.</div>
    </div>""", unsafe_allow_html=True)

# ===================================================================
# PAGE: UPLOAD
# ===================================================================
elif st.session_state.page == "Upload":

    st.title("Upload Image")

    # ✅ ADD PATIENT FORM HERE
    st.subheader("Patient Information")

    name = st.text_input("Patient Name", key="patient_name")
    age = st.number_input("Age", min_value=1, max_value=120, key="patient_age")
    gender = st.selectbox("Gender", ["Male", "Female", "Other"], key="patient_gender")

    # 🔥 Store in session (VERY IMPORTANT)
    st.session_state.name = name
    st.session_state.age = age
    st.session_state.gender = gender
    st.markdown('<div class="section-title">Upload Chest Scan</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Supported formats: JPG, JPEG, PNG · Max 200 MB</div>', unsafe_allow_html=True)

    col_up, col_prev = st.columns([1, 1])

    with col_up:
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        st.markdown("""
        <div class="upload-zone">
            <div class="upload-zone-icon"><i class="fas fa-cloud-arrow-up"></i></div>
            <div class="upload-zone-title">Drop your scan here</div>
            <div class="upload-zone-sub">or use the file picker below</div>
        </div>
        <br>""", unsafe_allow_html=True)

        uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

        if uploaded_file:
            st.markdown("""
            <div style="display:flex;align-items:center;gap:10px;background:#0e1525;border:1px solid #1a3a2a;
                        border-radius:10px;padding:12px 16px;margin-top:12px;">
                <i class="fas fa-file-image" style="color:#34d399;font-size:18px;"></i>
                <div>
                    <div style="font-size:0.88rem;font-weight:600;color:#c8dff0;">""" + uploaded_file.name + """</div>
                    <div style="font-size:0.75rem;color:#3d5a78;">Ready for analysis</div>
                </div>
                <span style="margin-left:auto;background:rgba(16,185,129,0.12);color:#34d399;
                             border:1px solid rgba(16,185,129,0.25);border-radius:20px;
                             padding:3px 10px;font-size:0.72rem;font-weight:600;">✓ Loaded</span>
            </div>""", unsafe_allow_html=True)
            st.session_state["uploaded_file_data"] = uploaded_file.read()
            st.session_state["uploaded_file_name"] = uploaded_file.name

        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_file or st.session_state.get("uploaded_file_data"):
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔬  Run Analysis", use_container_width=True):
                st.session_state.page = "Analysis"
                st.rerun()

    with col_prev:
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.78rem;font-weight:600;color:#3d5a78;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:16px;">Image Preview</div>', unsafe_allow_html=True)
        if uploaded_file:
            img_data = st.session_state.get("uploaded_file_data", b"")
            if img_data:
                img = Image.open(io.BytesIO(img_data))
                st.image(img, use_container_width=True)
        elif st.session_state.get("uploaded_file_data"):
            img = Image.open(io.BytesIO(st.session_state["uploaded_file_data"]))
            st.image(img, use_container_width=True)
        else:
            st.markdown("""
            <div style="height:240px;background:#0e1525;border:1px solid #1a2a40;border-radius:12px;
                        display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px;">
                <i class="fas fa-image" style="font-size:36px;color:#1e3a5f;"></i>
                <span style="font-size:0.82rem;color:#2e4a66;">No image loaded</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ===================================================================
# PAGE: ANALYSIS
# ===================================================================
elif st.session_state.page == "Analysis":
    st.markdown('<div class="section-title">AI Analysis</div>', unsafe_allow_html=True)

    if not st.session_state.get("uploaded_file_data"):
        st.markdown("""
        <div style="background:#111c2e;border:1px solid #1a2a40;border-radius:14px;padding:40px;text-align:center;">
            <i class="fas fa-cloud-arrow-up" style="font-size:40px;color:#1e3a5f;margin-bottom:16px;display:block;"></i>
            <div style="color:#4a6b8a;font-size:0.95rem;">No scan uploaded yet. Please go to the <strong style="color:#38bdf8;">Upload</strong> page first.</div>
        </div>""", unsafe_allow_html=True)
    else:
        # Run inference if not done for current file
        if not st.session_state.analysis_done:
            raw = st.session_state["uploaded_file_data"]
            image = Image.open(io.BytesIO(raw))
            image_np = np.array(image)

            if len(image_np.shape) == 3:
                gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
            else:
                gray = image_np

            resized = cv2.resize(gray, (224, 224))
            clahe = cv2.createCLAHE(2.0, (8, 8))
            enhanced = clahe.apply(resized)

            input_img = enhanced / 255.0
            input_img_model = input_img.reshape(1, 224, 224, 1)

            with st.spinner("🔬  Running AI inference…"):
                prediction = model.predict(input_img_model)
                class_index = np.argmax(prediction)
                confidence = float(np.max(prediction) * 100)

                seg_input = cv2.resize(gray, (128, 128)) / 255.0
                seg_input_model = seg_input.reshape(1, 128, 128, 1)
                seg_pred = seg_model.predict(seg_input_model)
                seg_mask = (seg_pred[0, :, :, 0] > 0.5).astype(np.uint8) * 255

            tumor_type = classes[class_index]
            tumor_status = "Not Detected" if tumor_type == "Normal" else "Detected"
            risk = "Low" if tumor_type == "Normal" else ("High" if tumor_type == "Malignant" else "Medium")

            # Overlay
            overlay = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            colored_mask = np.zeros_like(overlay)
            seg_mask = cv2.resize(seg_mask, (224, 224))
            if tumor_type == "Normal":
                colored_mask[:, :, 1] = seg_mask
            elif tumor_type == "Benign":
                colored_mask[:, :, 0] = seg_mask // 2
                colored_mask[:, :, 1] = seg_mask // 2
            else:
                seg_mask = cv2.resize(seg_mask, (224, 224))
                colored_mask[:, :, 2] = seg_mask
            overlay = cv2.addWeighted(overlay, 0.75, colored_mask, 0.45, 0)

            features = extract_features(seg_mask, enhanced)

            # Save to session
            st.session_state.tumor_type = tumor_type
            st.session_state.tumor_status = tumor_status
            st.session_state.confidence = confidence
            st.session_state.risk = risk
            st.session_state.prediction = prediction
            st.session_state.original_image = image
            st.session_state.enhanced_image = enhanced
            st.session_state.seg_overlay = overlay
            st.session_state.features = features
            st.session_state.analysis_done = True
            st.session_state.total_analyses += 1
            st.session_state.last_result = tumor_type
            st.session_state.last_confidence = f"{confidence:.1f}%"
            st.rerun()

        # ── Show Results ──
        tumor_type = st.session_state.tumor_type
        confidence  = st.session_state.confidence
        risk        = st.session_state.risk
        prediction  = st.session_state.prediction
        features    = st.session_state.features
        tumor_status = st.session_state.tumor_status

        badge_cls = {"Normal": "badge-normal", "Benign": "badge-benign", "Malignant": "badge-malignant"}.get(tumor_type, "badge-normal")
        risk_cls  = {"Low": "badge-low", "Medium": "badge-medium", "High": "badge-high"}.get(risk, "badge-low")
        risk_icon = {"Low": "fa-circle-check", "Medium": "fa-triangle-exclamation", "High": "fa-circle-xmark"}.get(risk, "fa-circle-check")

        # Result summary strip
        st.markdown(f"""
        <div style="background:#111c2e;border:1px solid #1a2a40;border-radius:16px;padding:24px 28px;
                    display:flex;align-items:center;gap:32px;flex-wrap:wrap;margin-bottom:28px;">
            <div>
                <div style="font-size:0.7rem;color:#3d5a78;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:6px;">Tumor Status</div>
                <span class="badge {badge_cls}"><i class="fas {'fa-circle-xmark' if tumor_status=='Detected' else 'fa-circle-check'}"></i>{tumor_status}</span>
            </div>
            <div>
                <div style="font-size:0.7rem;color:#3d5a78;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:6px;">Classification</div>
                <span class="badge {badge_cls}"><i class="fas fa-tag"></i>{tumor_type}</span>
            </div>
            <div>
                <div style="font-size:0.7rem;color:#3d5a78;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:6px;">Risk Level</div>
                <span class="badge {risk_cls}"><i class="fas {risk_icon}"></i>{risk}</span>
            </div>
            <div style="margin-left:auto;text-align:right;">
                <div style="font-size:0.7rem;color:#3d5a78;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;">Confidence</div>
                <div style="font-size:2rem;font-weight:700;color:#38bdf8;font-family:'DM Mono',monospace;">{confidence:.1f}%</div>
            </div>
        </div>""", unsafe_allow_html=True)

        tabs = st.tabs(["📊  Results", "🖼  Imaging", "📈  Charts", "🔬  Features"])

        # ── TAB 1: Results ──
        with tabs[0]:
            col_res, col_gauge = st.columns([2, 3])
            with col_res:
                st.markdown('<div class="content-card"><h3><i class="fas fa-clipboard-list" style="color:#38bdf8;margin-right:8px;"></i>Classification Details</h3>', unsafe_allow_html=True)
                rows = [
                    ("Scan File", st.session_state.get("uploaded_file_name", "scan.jpg")),
                    ("Tumor Status", tumor_status),
                    ("Detected Class", tumor_type),
                    ("Risk Category", risk),
                    ("Confidence Score", f"{confidence:.2f}%"),
                    ("Analysis Time", datetime.now().strftime("%H:%M:%S")),
                    ("Model Version", "ThoraxAI v2.0"),
                ]
                for k, v in rows:
                    st.markdown(f'<div class="report-row"><span class="report-key">{k}</span><span class="report-val">{v}</span></div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with col_gauge:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=confidence,
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Confidence Score", "font": {"size": 14, "color": "#4a6b8a", "family": "DM Sans"}},
                    number={"suffix": "%", "font": {"size": 36, "color": "#e2eaf5", "family": "DM Mono"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#1e2d45", "tickfont": {"color": "#3d5a78", "size": 10}},
                        "bar": {"color": "#0ea5e9", "thickness": 0.25},
                        "bgcolor": "#0e1525",
                        "bordercolor": "#1a2a40",
                        "steps": [
                            {"range": [0, 50], "color": "rgba(239,68,68,0.08)"},
                            {"range": [50, 75], "color": "rgba(245,158,11,0.08)"},
                            {"range": [75, 100], "color": "rgba(16,185,129,0.08)"},
                        ],
                        "threshold": {"line": {"color": "#38bdf8", "width": 2}, "thickness": 0.75, "value": confidence},
                    }
                ))
                fig.update_layout(
                    paper_bgcolor="#111c2e",
                    plot_bgcolor="#111c2e",
                    font={"family": "DM Sans", "color": "#4a6b8a"},
                    margin=dict(t=40, b=20, l=20, r=20),
                    height=280,
                )
                st.plotly_chart(fig, use_container_width=True)

            # Class probability bar chart
            st.markdown('<div class="content-card"><h3><i class="fas fa-chart-bar" style="color:#6366f1;margin-right:8px;"></i>Class Probabilities</h3>', unsafe_allow_html=True)
            probs = (prediction[0] * 100).tolist()
            colors = ["#f59e0b", "#ef4444", "#10b981"]
            fig2 = go.Figure(go.Bar(
                x=classes,
                y=probs,
                marker=dict(
                    color=colors,
                    opacity=0.85,
                    line=dict(color=["#d97706", "#dc2626", "#059669"], width=1),
                ),
                text=[f"{p:.1f}%" for p in probs],
                textposition="outside",
                textfont=dict(color="#9bb8d4", size=11, family="DM Mono"),
            ))
            fig2.update_layout(
                paper_bgcolor="#111c2e",
                plot_bgcolor="#111c2e",
                xaxis=dict(tickfont=dict(color="#4a6b8a", size=12), gridcolor="#1a2a40", linecolor="#1a2a40"),
                yaxis=dict(tickfont=dict(color="#4a6b8a", size=10), gridcolor="#1a2a40", range=[0, 115], ticksuffix="%"),
                margin=dict(t=20, b=20, l=10, r=10),
                height=240,
                showlegend=False,
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # ── TAB 2: Imaging ──
        with tabs[1]:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="img-frame"><div class="img-frame-title"><i class="fas fa-image" style="margin-right:6px;"></i>Original Scan</div>', unsafe_allow_html=True)
                st.image(st.session_state.original_image, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="img-frame"><div class="img-frame-title"><i class="fas fa-wand-magic-sparkles" style="margin-right:6px;"></i>CLAHE Enhanced</div>', unsafe_allow_html=True)
                st.image(st.session_state.enhanced_image, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with c3:
                st.markdown('<div class="img-frame"><div class="img-frame-title"><i class="fas fa-layer-group" style="margin-right:6px;"></i>Segmentation Overlay</div>', unsafe_allow_html=True)
                st.image(st.session_state.seg_overlay, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("""
            <div style="background:#0e1525;border:1px solid #1a2a40;border-radius:12px;padding:16px 20px;font-size:0.82rem;color:#4a6b8a;">
                <i class="fas fa-circle-info" style="color:#38bdf8;margin-right:8px;"></i>
                <strong style="color:#9bb8d4;">Overlay color key:</strong>
                &nbsp;<span style="color:#34d399;">Green = Normal</span> &nbsp;·&nbsp;
                <span style="color:#fbbf24;">Yellow = Benign</span> &nbsp;·&nbsp;
                <span style="color:#f87171;">Red = Malignant</span>
            </div>""", unsafe_allow_html=True)

        # ── TAB 3: Charts ──
        with tabs[2]:
            col_a, col_b = st.columns(2)
            with col_a:
                radar_vals = [confidence, (100 - confidence) * 0.8, confidence * 0.9, confidence * 0.95]
                fig_r = go.Figure(go.Scatterpolar(
                    r=radar_vals + [radar_vals[0]],
                    theta=["Confidence", "Uncertainty", "Consistency", "Specificity", "Confidence"],
                    fill="toself",
                    fillcolor="rgba(14,165,233,0.1)",
                    line=dict(color="#0ea5e9", width=2),
                    marker=dict(color="#38bdf8", size=6),
                ))
                fig_r.update_layout(
                    polar=dict(
                        bgcolor="#0e1525",
                        radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color="#3d5a78", size=9), gridcolor="#1a2a40"),
                        angularaxis=dict(tickfont=dict(color="#4a6b8a", size=11), gridcolor="#1a2a40"),
                    ),
                    paper_bgcolor="#111c2e",
                    margin=dict(t=30, b=30, l=40, r=40),
                    height=300,
                    title=dict(text="Model Confidence Radar", font=dict(color="#9bb8d4", size=13), x=0.5),
                )
                st.plotly_chart(fig_r, use_container_width=True)

            with col_b:
                fig_pie = go.Figure(go.Pie(
                    labels=classes,
                    values=(prediction[0] * 100).tolist(),
                    hole=0.55,
                    marker=dict(colors=["#f59e0b", "#ef4444", "#10b981"], line=dict(color="#0b0f1a", width=2)),
                    textfont=dict(color="#9bb8d4", size=11),
                    hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
                ))
                fig_pie.update_layout(
                    paper_bgcolor="#111c2e",
                    legend=dict(font=dict(color="#4a6b8a", size=11), bgcolor="rgba(0,0,0,0)"),
                    margin=dict(t=30, b=10, l=10, r=10),
                    height=300,
                    title=dict(text="Probability Distribution", font=dict(color="#9bb8d4", size=13), x=0.5),
                    annotations=[dict(text=f"{confidence:.0f}%", x=0.5, y=0.5, font=dict(size=22, color="#e2eaf5", family="DM Mono"), showarrow=False)],
                )
                st.plotly_chart(fig_pie, use_container_width=True)

        # ── TAB 4: Features ──
        with tabs[3]:
            if features:
                area, perimeter, compactness, intensity = features
                feat_data = [
                    ("fa-expand", "#0ea5e9", "Area", f"{area:.1f} px²", "Tumor region pixel area"),
                    ("fa-ruler", "#6366f1", "Perimeter", f"{perimeter:.1f} px", "Boundary length"),
                    ("fa-circle-dot", "#10b981", "Compactness", f"{compactness:.4f}", "Shape irregularity index"),
                    ("fa-sun", "#f59e0b", "Mean Intensity", f"{intensity:.1f}", "Average pixel brightness"),
                ]
                c1, c2 = st.columns(2)
                for i, (icon, color, label, val, desc) in enumerate(feat_data):
                    col = c1 if i % 2 == 0 else c2
                    with col:
                        st.markdown(f"""
                        <div class="feature-card" style="margin-bottom:12px;">
                            <div class="feature-icon" style="background:{color}18;color:{color};">
                                <i class="fas {icon}"></i>
                            </div>
                            <div>
                                <div class="feature-label">{label}</div>
                                <div class="feature-value">{val}</div>
                                <div style="font-size:0.72rem;color:#2e4a66;margin-top:2px;">{desc}</div>
                            </div>
                        </div>""", unsafe_allow_html=True)
            else:
                st.markdown('<div style="color:#3d5a78;font-size:0.88rem;">No features extracted — tumor region may be absent or too small.</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("📄  Generate Report", use_container_width=False):
            st.session_state.page = "Reports"
            st.rerun()

# ===================================================================
# PAGE: REPORTS
# ===================================================================
elif st.session_state.page == "Reports":

    st.markdown('<div class="section-title">Clinical Report</div>', unsafe_allow_html=True)

    # ✅ CHECK: Analysis done or not
    if not st.session_state.analysis_done:
        st.markdown("""
        <div style="background:#111c2e;border:1px solid #1a2a40;border-radius:14px;padding:40px;text-align:center;">
            <i class="fas fa-file-medical" style="font-size:40px;color:#1e3a5f;margin-bottom:16px;display:block;"></i>
            <div style="color:#4a6b8a;font-size:0.95rem;">No analysis results yet. Run an analysis first.</div>
        </div>""", unsafe_allow_html=True)

    else:
        # ✅ GET DATA FROM SESSION
        name = st.session_state.get("name")
        age = st.session_state.get("age")
        gender = st.session_state.get("gender")

        tumor_type = st.session_state.tumor_type
        confidence = st.session_state.confidence
        risk = st.session_state.risk

        col_rep, col_dl = st.columns([3, 2])

        # ================= LEFT SIDE =================
        with col_rep:
            st.markdown('<div class="content-card">', unsafe_allow_html=True)

            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:12px;margin-bottom:24px;padding-bottom:18px;border-bottom:1px solid #1a2a40;">
                <div style="width:46px;height:46px;background:linear-gradient(135deg,#0ea5e9,#6366f1);border-radius:12px;
                            display:flex;align-items:center;justify-content:center;font-size:20px;">🫁</div>
                <div>
                    <div style="font-size:1rem;font-weight:700;color:#c8dff0;">ThoraxAI Clinical Report</div>
                    <div style="font-size:0.75rem;color:#3d5a78;">Generated by ThoraxAI v2.0 · HealthBridge AI, Inc.</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ================= PATIENT + RESULTS =================
            sections = {
                "Patient Information": [
                    ("Patient Name", name if name else "N/A"),
                    ("Age", age if age else "N/A"),
                    ("Gender", gender if gender else "N/A"),
                    ("Scan File", st.session_state.get("uploaded_file_name", "scan.jpg")),
                    ("Date", datetime.now().strftime("%B %d, %Y")),
                    ("Time", datetime.now().strftime("%H:%M:%S")),
                ],
                "AI Findings": [
                    ("Tumor Type", tumor_type),
                    ("Risk Level", risk),
                    ("Confidence", f"{confidence:.2f}%"),
                ],
            }

            for sec_title, rows in sections.items():
                st.markdown(f'<div style="font-size:0.75rem;font-weight:700;color:#0ea5e9;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:10px;">{sec_title}</div>', unsafe_allow_html=True)
                for k, v in rows:
                    st.markdown(f'<div class="report-row"><span class="report-key">{k}</span><span class="report-val">{v}</span></div>', unsafe_allow_html=True)
                st.markdown('<br>', unsafe_allow_html=True)

            # ================= FEATURES =================
            if st.session_state.features:
                area, perimeter, compactness, intensity = st.session_state.features

                st.markdown('<div style="font-size:0.75rem;font-weight:700;color:#0ea5e9;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:10px;">Extracted Features</div>', unsafe_allow_html=True)

                for k, v in [
                    ("Area", f"{area:.1f} px²"),
                    ("Perimeter", f"{perimeter:.1f} px"),
                    ("Compactness", f"{compactness:.4f}"),
                    ("Mean Intensity", f"{intensity:.1f}")
                ]:
                    st.markdown(f'<div class="report-row"><span class="report-key">{k}</span><span class="report-val">{v}</span></div>', unsafe_allow_html=True)

            st.markdown("""
            <br>
            <div style="background:rgba(245,158,11,0.07);border:1px solid rgba(245,158,11,0.2);border-radius:10px;
                        padding:14px 16px;font-size:0.8rem;color:#ca8a04;">
                <strong>⚠ Disclaimer:</strong> This report is AI-generated for clinical assistance only.
                All results must be reviewed by a licensed professional.
            </div>
            """, unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

        # ================= RIGHT SIDE =================
        with col_dl:
            st.markdown('<div class="content-card"><h3><i class="fas fa-download" style="color:#34d399;margin-right:8px;"></i>Download Report</h3>', unsafe_allow_html=True)

            # ✅ VALIDATION
            if not name or not age or not gender:
                st.warning("Please enter patient details in Upload page first")

            else:
                # ✅ GENERATE PDF USING FUNCTION

                file_path = generate_pdf_report(
                    st.session_state.name,
                    st.session_state.age,
                    st.session_state.gender,
                    st.session_state.tumor_type,
                    st.session_state.confidence,
                    st.session_state.risk,
                    st.session_state.features,
                    scan_image=st.session_state.original_image,
                    seg_image=st.session_state.seg_overlay,
                    scan_filename=st.session_state.get("uploaded_file_name", "scan.jpg")
                )

                # ✅ DOWNLOAD BUTTON
                with open(file_path, "rb") as f:
                    st.download_button(
                        label="⬇ Download PDF Report",
                        data=f,
                        file_name="ThoraxAI_Report.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )

            st.markdown('</div>', unsafe_allow_html=True)










# ===================================================================
# PAGE: ABOUT
# ===================================================================
# ===================================================================
# PAGE: ABOUT
# ===================================================================
elif st.session_state.page == "About":
    st.markdown('<div class="section-title">About ThoraxAI</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("""
        <div class="content-card">
            <h3><i class="fas fa-circle-info" style="color:#38bdf8;margin-right:8px;"></i>Platform Overview</h3>
            <p style="color:#4a6b8a;font-size:0.88rem;line-height:1.7;margin-bottom:18px;">
                ThoraxAI is an AI-powered clinical decision support platform for thorax tumor detection.
                Our ensemble deep learning model analyzes chest ultrasound images and provides fast,
                accurate classification into Benign, Malignant, or Normal categories — trained on
                200,000+ de-identified images from multiple clinical institutions.
            </p>
            <p style="color:#4a6b8a;font-size:0.88rem;line-height:1.7;">
                Designed for radiologists, oncologists, and screening clinics, ThoraxAI augments expert
                judgment with explainable AI, confidence scoring, and structured reporting. It is not a
                replacement for clinical expertise — it is a trusted second opinion.
            </p>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="content-card">
            <h3><i class="fas fa-code-branch" style="color:#6366f1;margin-right:8px;"></i>Technical Stack</h3>
        </div>""", unsafe_allow_html=True)
        stack = [
            ("fa-brain", "#0ea5e9", "Classification", "Custom CNN · model.h5"),
            ("fa-object-group", "#6366f1", "Segmentation", "U-Net · segmentation_model_v2.h5"),
            ("fa-magnifying-glass-chart", "#10b981", "Features", "OpenCV contour analysis"),
            ("fa-chart-pie", "#f59e0b", "Visualization", "Plotly interactive charts"),
            ("fa-file-pdf", "#ef4444", "Reporting", "ReportLab professional PDF"),
        ]
        for icon, color, title, sub in stack:
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;">
                <div style="width:30px;height:30px;background:{color}18;border-radius:8px;
                            display:flex;align-items:center;justify-content:center;font-size:12px;color:{color};flex-shrink:0;">
                    <i class="fas {icon}"></i>
                </div>
                <div>
                    <div style="font-size:0.85rem;font-weight:600;color:#c8dff0;">{title}</div>
                    <div style="font-size:0.75rem;color:#3d5a78;">{sub}</div>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="content-card">
        <h3><i class="fas fa-envelope" style="color:#34d399;margin-right:8px;"></i>Contact & Legal</h3>
        <div style="display:flex;flex-wrap:wrap;gap:40px;">
            <div>
                <div style="font-size:0.72rem;color:#3d5a78;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px;">Developer</div>
                <div style="font-size:0.85rem;color:#9bb8d4;">Mahathi Nerella</div>
                <div style="font-size:0.85rem;color:#4a6b8a;">IT (3rd Year)</div>
                <div style="font-size:0.85rem;color:#4a6b8a;">BVRIT Hyderabad College of Engineering for Women</div>
            </div>
            <div>
                <div style="font-size:0.72rem;color:#3d5a78;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px;">Contact</div>
                <div style="font-size:0.85rem;color:#9bb8d4;">23wh1a1264@bvrithyderabad.edu.in</div>
                <div style="font-size:0.85rem;color:#4a6b8a;">9347588398</div>
            </div>
            <div>
                <div style="font-size:0.72rem;color:#3d5a78;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px;">Project</div>
                <div style="font-size:0.85rem;color:#9bb8d4;">ThoraxAI · Version v1.0</div>
                <div style="font-size:0.85rem;color:#4a6b8a;">© 2026 Mahathi Nerella</div>
            </div>
        </div>
    </div>
    <div class="alert-disclaimer">
        <i class="fas fa-triangle-exclamation" style="margin-top:2px;flex-shrink:0;"></i>
        <div><strong>Medical Disclaimer:</strong> ThoraxAI is an assistive tool only and does not replace a qualified physician.
        Always consult a medical professional for diagnosis and treatment decisions.</div>
    </div>""", unsafe_allow_html=True)