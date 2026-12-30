"""
ImageVerify - Streamlit app for three-class image authenticity detection
(Authentic / Photo-edited / AI-generated) with CAM heatmaps,
a live JPEG-compression test and a downloadable PDF report.

Model: ViT-Base/16 fine-tuned on NATIVE-RESOLUTION 256x384 crops (no resizing).
The app uses multi-crop (several 256x384 tiles across an image, probabilities averaged).
The displayed benchmark values were measured with a single centre crop; multi-crop has not
been separately benchmarked.
Put vit_fyp_best.pth in the same folder as this file.
"""
import hashlib
import io
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Constants (change things here, not all over the file) ──────────────────────
PROJECT_TITLE = "Detecting Inauthentic Images: Photo-Edited and AI-Generated with Compression Robustness Evaluation"
MODEL_NAME = "ViT-Base/16"
LABELS = ["Authentic", "Photo-edited", "AI-generated"]   # same order as training (0, 1, 2)

# Native-resolution input: the model sees a TH x TW crop of the ORIGINAL pixels.
# There is NO resize anywhere in this app - resizing destroys the editing traces.
TH, TW = 256, 384
PATCH = 16
GRID_H, GRID_W = TH // PATCH, TW // PATCH                 # 16 x 24 patch grid for CAM
MAX_ROWS, MAX_COLS = 3, 3                                 # multi-crop: at most 3 x 3 = 9 tiles
MODE_MULTI = "Multi-crop (several tiles)"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

MODEL_FILES = ["vit_fyp_best.pth"]
MODEL_URL = "https://github.com/Blobby311/fyp/releases/download/v1.0/vit_fyp_best.pth"
MODEL_BYTES = 343285365   # expected file size, used to catch a partial download
CAM_METHOD = "GradCAM"   # alternatives include "LayerCAM" and "GradCAMPlusPlus"
CAM_LAYER = -2           # ViT transformer block: -1 is last, -2 is previous
CAM_SHOW_ABOVE = 0.15   
QF_LEVELS = [100, 90, 75, 50]
QF_NAMES = {100: "None", 90: "Light", 75: "Medium", 50: "Heavy (WhatsApp-like)"}

# Single-centre-crop results of the original model on the held-out test set (2,788 images).
# JPEG compression is applied to the full image before cropping.
BENCHMARK = {
    100: {"acc": 0.798063, "f1": 0.794188, "auc": 0.931100, "f1_bin": 0.945890},
    90:  {"acc": 0.793400, "f1": 0.790045, "auc": 0.926381, "f1_bin": 0.947368},
    75:  {"acc": 0.795194, "f1": 0.793043, "auc": 0.924478, "f1_bin": 0.954715},
    50:  {"acc": 0.782281, "f1": 0.780615, "auc": 0.918576, "f1_bin": 0.954887},
}

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ImageVerify — Inauthentic Image Detector",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 1.6rem;
        font-weight: 600;
        margin-bottom: 0.2rem;
        letter-spacing: -0.02em;
    }
    .sub-title {
        color: #888;
        font-size: 0.88rem;
        margin-bottom: 1.5rem;
    }
    .badge-authentic {
        background-color: #e6f4ea;
        color: #1a6e30;
        padding: 4px 14px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.82rem;
        display: inline-block;
        letter-spacing: 0.02em;
        text-transform: uppercase;
    }
    .badge-edited {
        background-color: #fef9e7;
        color: #7d5a00;
        padding: 4px 14px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.82rem;
        display: inline-block;
        letter-spacing: 0.02em;
        text-transform: uppercase;
    }
    .badge-ai {
        background-color: #fdecea;
        color: #8b1a1a;
        padding: 4px 14px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.82rem;
        display: inline-block;
        letter-spacing: 0.02em;
        text-transform: uppercase;
    }
    [data-testid="stMetric"] {
        background-color: #f8f9fa;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        border: 1px solid #e9ecef;
        color: #212529;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #212529 !important;
    }
    .section-header {
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .footer {
        text-align: center;
        color: #aaa;
        font-size: 0.78rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #eee;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stToolbar"] {visibility: hidden;}
    [data-testid="stHeader"] {background: transparent;}
</style>
""", unsafe_allow_html=True)


# ── Model loading ──────────────────────────────────────────────────────────────
def build_model():
    """ViT-Base/16 with a 3-class head (default ViTConfig = ViT-Base/16, 224 position embeddings)."""
    from transformers import ViTConfig, ViTForImageClassification
    return ViTForImageClassification(ViTConfig(num_labels=3))


def _download_weights(dest: Path):
    """Fetch the weights from the GitHub Release (used on hosted deployments)."""
    import os
    import urllib.request
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    if os.path.getsize(tmp) != MODEL_BYTES:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Weights download was incomplete. Please reload the page.")
    tmp.replace(dest)


@st.cache_resource(show_spinner="Loading model (first start downloads about 330 MB)...")
def load_model():
    """Load the trained 3-class weights. Downloads them if the file is not next to app.py."""
    folder = Path(__file__).parent
    weights = next((folder / f for f in MODEL_FILES if (folder / f).exists()), None)
    if weights is None:
        weights = folder / MODEL_FILES[0]
        try:
            _download_weights(weights)
        except Exception:
            return None

    model = build_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", mmap=True, weights_only=True))
    model.eval()
    return model


# ── Preprocessing: native-resolution crop (matches training exactly, NO resize) ─
def to_landscape_padded(image: Image.Image) -> np.ndarray:
    """Original pixels as an array: portrait images rotated to landscape, images smaller than one window zero-padded."""
    img = np.array(image.convert("RGB"))
    if img.shape[0] > img.shape[1]:                      # portrait -> landscape
        img = np.rot90(img)
    h, w = img.shape[:2]
    ph, pw = max(0, TH - h), max(0, TW - w)
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)))
    return np.ascontiguousarray(img)


def center_coords(h: int, w: int):
    return [((h - TH) // 2, (w - TW) // 2)]


def _n_tiles(size: int, window: int, max_n: int) -> int:
    """Avoid near-duplicate windows when one tile already covers most of an axis."""
    if size <= window * 1.25:
        return 1
    return int(min(max_n, np.ceil(size / window)))


def tile_coords(h: int, w: int, max_rows: int = MAX_ROWS, max_cols: int = MAX_COLS):
    """Top-left corners of evenly spaced TH x TW windows covering the image (at most max_rows x max_cols)."""
    n_y = _n_tiles(h, TH, max_rows)
    n_x = _n_tiles(w, TW, max_cols)
    ys = np.linspace(0, h - TH, n_y).round().astype(int) if n_y > 1 else [(h - TH) // 2]
    xs = np.linspace(0, w - TW, n_x).round().astype(int) if n_x > 1 else [(w - TW) // 2]
    return [(int(y), int(x)) for y in ys for x in xs]


def cut_tiles(arr: np.ndarray, coords):
    return [np.ascontiguousarray(arr[y:y + TH, x:x + TW]) for y, x in coords]


def native_crop(image: Image.Image) -> np.ndarray:
    """Single centre crop from the original pixels - NO resizing (this is what the benchmarks use)."""
    arr = to_landscape_padded(image)
    y, x = center_coords(*arr.shape[:2])[0]
    return np.ascontiguousarray(arr[y:y + TH, x:x + TW])


def tile_coverage(orig_hw, coords) -> float:
    """Fraction of the (rotated) original image area covered by the tiles."""
    mask = np.zeros(orig_hw, dtype=bool)
    for y, x in coords:
        mask[y:y + TH, x:x + TW] = True
    return float(mask.mean())


_TRANSFORM = A.Compose([
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
])


def preprocess(crop: np.ndarray) -> torch.Tensor:
    return _TRANSFORM(image=crop)["image"].unsqueeze(0)


@torch.no_grad()
def predict_crops(model, crops, chunk=1) -> np.ndarray:
    """Softmax probabilities for each crop, processing a small batch at a time."""
    out = []
    for start in range(0, len(crops), chunk):
        x = torch.cat([preprocess(c) for c in crops[start:start + chunk]], dim=0)
        out.append(torch.softmax(model(x, interpolate_pos_encoding=True).logits, dim=1).numpy())
    return np.concatenate(out, axis=0)


def predict_image(model, image: Image.Image, multi: bool, coords=None, grid: int = MAX_ROWS):
    """Returns (per-tile probabilities, coords, landscape array). Uses the same tiles for a given image size."""
    arr = to_landscape_padded(image)
    if coords is None:
        h, w = arr.shape[:2]
        coords = tile_coords(h, w, grid, grid) if multi else center_coords(h, w)
    return predict_crops(model, cut_tiles(arr, coords)), coords, arr


# ── CAM for the HuggingFace ViT ───────────────────────────────────────────────
class _LogitsOnly(torch.nn.Module):
    """pytorch-grad-cam wants a tensor out, but the HF model returns an object.
    Also turns on position-embedding interpolation for the 256x384 input."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x, interpolate_pos_encoding=True).logits


def _reshape_transform(tensor, height=GRID_H, width=GRID_W):
    # drop the CLS token, turn the 384 patch tokens back into a 16 x 24 grid
    x = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return x.permute(0, 3, 1, 2)


@st.cache_resource(show_spinner=False)
def load_cam(method: str = CAM_METHOD, layer: int = CAM_LAYER):
    import pytorch_grad_cam as pgc

    model = load_model()
    target_layer = model.vit.encoder.layer[layer].layernorm_before
    return getattr(pgc, method)(
        model=_LogitsOnly(model).eval(),
        target_layers=[target_layer],
        reshape_transform=_reshape_transform,
    )


def tile_cams(crops, idx, chunk=1):
    """Return one TH x TW CAM per tile for class idx."""
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    cam = load_cam()
    out = []
    for start in range(0, len(crops), chunk):
        x = torch.cat([preprocess(crop) for crop in crops[start:start + chunk]], dim=0)
        out.append(cam(input_tensor=x, targets=[ClassifierOutputTarget(idx)] * len(x)))
    return np.concatenate(out)


def _edge_window(floor=0.15):
    """Fade tile CAM weights toward borders while retaining a nonzero floor."""
    wy = np.hanning(TH + 2)[1:-1]
    wx = np.hanning(TW + 2)[1:-1]
    return (floor + (1 - floor) * np.outer(wy, wx)).astype(np.float32)


def stitch_cam(cams, coords, weights, shape_hw, blur_sigma=6, border=24, floor=0.2):
    """Cross-fade overlapping CAMs. Tiles that support the predicted class less are faded,
    so the strongest evidence stays visible; then smooth seams and fade the outer border."""
    window = _edge_window()
    rel = np.asarray(weights, np.float32) ** 6          # emphasise the tiles that agree with the verdict
    rel = rel / (rel.max() + 1e-8)                      # best tile = 1, weaker tiles fade
    acc = np.zeros(shape_hw, np.float32)
    wsum = np.zeros(shape_hw, np.float32)
    for gray, (y, x), r in zip(cams, coords, rel):
        acc[y:y + TH, x:x + TW] += gray * window * r
        wsum[y:y + TH, x:x + TW] += window
    out = np.divide(acc, wsum, out=np.zeros_like(acc), where=wsum > 1e-8)
    if blur_sigma:
        out = cv2.GaussianBlur(out, (0, 0), blur_sigma)
    h, w_ = shape_hw
    ry = np.clip(np.minimum(np.arange(h), np.arange(h)[::-1]) / border, 0, 1)
    rx = np.clip(np.minimum(np.arange(w_), np.arange(w_)[::-1]) / border, 0, 1)
    out = out * (floor + (1 - floor) * np.outer(ry, rx))
    return out / (out.max() + 1e-8)


# ── JPEG helpers ───────────────────────────────────────────────────────────────
def estimate_jpeg_quality(raw: bytes) -> int:
    """Rough QF estimate from the JPEG quantisation table (standard libjpeg tables only)."""
    try:
        img = Image.open(io.BytesIO(raw))
        tables = getattr(img, "quantization", None)
        if not tables:
            return 100                      # PNG etc.: no JPEG history found
        luma = list(tables[0])
        avg_q = sum(luma) / len(luma)       # ~1 at QF100, ~12 at QF90, ~29 at QF75, ~58 at QF50
        if avg_q <= 6:
            return 100
        elif avg_q <= 20:
            return 90
        elif avg_q <= 43:
            return 75
        return 50
    except Exception:
        return 100


def compress_image(pil_img: Image.Image, quality: int) -> Image.Image:
    """Re-encode as JPEG at the given quality (same method as the evaluation notebook)."""
    if quality == 100:
        return pil_img
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    _, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return Image.fromarray(cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))


def rot_back(a: np.ndarray) -> np.ndarray:
    """Undo the portrait-to-landscape rotation so the display is upright."""
    return np.ascontiguousarray(np.rot90(a, k=-1))


def overlay_cam(rgb: np.ndarray, gray: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """Blend the CAM with opacity proportional to its value.

    Values below CAM_SHOW_ABOVE (relative to the map maximum) are hidden so that only the strongest
    regions are coloured. This changes the display only, not the model or the CAM computation."""
    g = np.clip(gray, 0, 1)
    g = np.clip((g - CAM_SHOW_ABOVE) / (1 - CAM_SHOW_ABOVE), 0, 1)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * g), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    a = (strength * g)[..., None]
    out = (1 - a) * rgb.astype(np.float32) + a * heat.astype(np.float32)
    return np.uint8(np.clip(out, 0, 255))


# ── Full analysis of one image (cached, so button clicks don't re-run the model) ─
@st.cache_data(show_spinner=False, max_entries=1)
def analyse(raw: bytes, multi: bool = False, grid: int = MAX_ROWS):
    model = load_model()
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    rotated = image.size[1] > image.size[0]

    # 1) classification: one centre crop, or several tiles whose probabilities are averaged
    start = time.time()
    tile_probs, coords, arr = predict_image(model, image, multi, grid=grid)
    elapsed = time.time() - start
    probs = tile_probs.mean(axis=0)
    idx = int(np.argmax(probs))
    scores = {l: round(float(p) * 100, 1) for l, p in zip(LABELS, probs)}

    # geometry of what was analysed (landscape view)
    orig_h, orig_w = (image.size[1], image.size[0]) if image.size[1] <= image.size[0] else (image.size[0], image.size[1])
    coverage = tile_coverage((orig_h, orig_w), coords)
    tile_labels = [LABELS[int(i)] for i in tile_probs.argmax(axis=1)]
    tiles = pd.DataFrame({
        "Tile": list(range(1, len(coords) + 1)),
        "Position (x, y)": [f"({x}, {y})" for y, x in coords],
        "Prediction": tile_labels,
        "Confidence (%)": [round(float(p.max()) * 100, 1) for p in tile_probs],
        "Authentic (%)": [round(float(p[0]) * 100, 1) for p in tile_probs],
        "Photo-edited (%)": [round(float(p[1]) * 100, 1) for p in tile_probs],
        "AI-generated (%)": [round(float(p[2]) * 100, 1) for p in tile_probs],
    })

    # 2) Per-tile CAMs stitched across the analysed area
    crops = cut_tiles(arr, coords)
    cams = tile_cams(crops, idx)
    weights = tile_probs[:, idx] + 1e-6
    cam_full = stitch_cam(cams, coords, weights, arr.shape[:2])
    full_rgb = overlay_cam(arr[:orig_h, :orig_w], cam_full[:orig_h, :orig_w])
    heatmap_full = rot_back(full_rgb) if rotated else full_rgb

    # Keep the best tile and its CAM together for the PDF report
    best = int(np.argmax(tile_probs[:, idx]))
    crop = crops[best]
    heatmap = overlay_cam(crop, cams[best])
    crop_disp = rot_back(crop) if rotated else crop
    heatmap_disp = rot_back(heatmap) if rotated else heatmap

    # 3) same image re-compressed at each quality factor (same tiles, same aggregation)
    rows = []
    for qf in QF_LEVELS:
        p, _, _ = predict_image(model, compress_image(image, qf), multi, coords=coords)
        pm = p.mean(axis=0)
        i = int(np.argmax(pm))
        rows.append({"QF": qf, "Prediction": LABELS[i], "Confidence (%)": round(float(pm[i]) * 100, 1)})

    return {"label": LABELS[idx], "scores": scores, "heatmap": heatmap_disp, "heatmap_full": heatmap_full,
            "crop": crop_disp, "tiles": tiles, "n_tiles": len(coords),
            "coverage": coverage, "best_tile": best + 1, "elapsed": elapsed, "compression": rows}


# ── Reliability notes (display only; they never change the verdict or the scores) ──
def tile_votes_text(tiles: pd.DataFrame) -> str:
    counts = tiles["Prediction"].value_counts()
    return ", ".join(f"{c} {counts[c]}" for c in LABELS if c in counts)


def reliability_notes(label: str, scores: dict, tiles: pd.DataFrame) -> list:
    """Plain-language cautions shown in the app and in the PDF report."""
    notes = []
    ranked = sorted(scores.values(), reverse=True)
    if scores[label] < 60:
        notes.append("Low confidence: the top score is below 60%.")
    if len(ranked) > 1 and ranked[0] - ranked[1] < 10:
        notes.append("Inconclusive: the top two classes are within 10 percentage points of each other.")
    n = len(tiles)
    if n > 1:
        agree = int((tiles["Prediction"] == label).sum())
        if agree < 2 / 3 * n:
            notes.append(f"Tiles disagree: only {agree} of {n} tiles voted for {label} "
                         f"({tile_votes_text(tiles)}).")
    return notes


# ── PDF report ─────────────────────────────────────────────────────────────────
def generate_pdf(filename, label, scores, qf, crop_image, heatmap, compression_rows, orig_size,
                 mode_label=MODE_MULTI, n_tiles=1, coverage=None, region_caption=None,
                 tile_votes=None, notes=None, full_image=None, full_heatmap=None, file_hash=None):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    def rl_image(pil_img, width_cm):
        if pil_img.width > 900:   # keep the PDF small; display size is unchanged
            pil_img = pil_img.resize((900, round(pil_img.height * 900 / pil_img.width)), Image.LANCZOS)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        buf.seek(0)
        w = width_cm * cm
        return RLImage(buf, width=w, height=w * pil_img.height / pil_img.width)

    def styled_table(data, col_widths, header_color):
        t = Table(data, colWidths=col_widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8f9fa")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dee2e6")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        return t

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=2 * cm, leftMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm)
    styles = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#666666"))
    story = []

    title_style = ParagraphStyle("title", fontSize=18, leading=24, fontName="Helvetica-Bold",
                                 spaceAfter=6, textColor=colors.HexColor("#1D9E75"))
    story.append(Paragraph("ImageVerify — Detection Report", title_style))
    story.append(Paragraph(PROJECT_TITLE, styles["Normal"]))
    story.append(Spacer(1, 0.5 * cm))

    verdict_color = {"Authentic": "#155724", "Photo-edited": "#856404", "AI-generated": "#721c24"}
    verdict_style = ParagraphStyle("verdict", fontSize=14, leading=18, fontName="Helvetica-Bold",
                                   textColor=colors.HexColor(verdict_color.get(label, "#333333")))
    story.append(Paragraph(f"Verdict: {label}", verdict_style))
    if notes:
        caution_style = ParagraphStyle("caution", parent=styles["Normal"], fontSize=9, leading=12,
                                       textColor=colors.HexColor("#856404"))
        for note in notes:
            story.append(Paragraph(f"Caution - {note}", caution_style))
    story.append(Spacer(1, 0.4 * cm))

    # uploaded image + heatmap over the whole analysed area, then the most informative tile
    if full_image is not None and full_heatmap is not None:
        full_pics = Table(
            [[rl_image(full_image, 7.5), rl_image(Image.fromarray(full_heatmap), 7.5)],
             [Paragraph("Uploaded image", small),
              Paragraph(f"{CAM_METHOD} heatmap over the analysed tiles (predicted class)", small)]],
            colWidths=[8.5 * cm, 8.5 * cm],
        )
        full_pics.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(full_pics)
        story.append(Spacer(1, 0.3 * cm))
        tile_w = 5.5
    else:
        tile_w = 7.5
    pics = Table(
        [[rl_image(crop_image, tile_w), rl_image(Image.fromarray(heatmap), tile_w)],
         [Paragraph(region_caption or f"Analysed region ({TW}x{TH} centre crop, native resolution)", small),
          Paragraph(f"{CAM_METHOD} heatmap of this tile (predicted class)", small)]],
        colWidths=[8.5 * cm, 8.5 * cm],
    )
    pics.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(pics)
    story.append(Spacer(1, 0.5 * cm))

    details = [
        ["Field", "Value"],
        ["Filename", filename],
        ["Report date and time", datetime.now().strftime("%Y-%m-%d %H:%M")],
        ["File SHA-256", Paragraph(file_hash, ParagraphStyle("hash", fontSize=7.5, leading=9.5, fontName="Courier")) if file_hash else "n/a"],
        ["Original size", f"{orig_size[0]} x {orig_size[1]} px"],
        ["Analysis mode", mode_label],
        ["Tiles analysed", f"{n_tiles}" + (f" ({coverage * 100:.0f}% of the image area)" if coverage is not None else "")],
        ["Tile votes", tile_votes or "n/a (single tile)"],
        ["Classification", label],
        ["Confidence", f"{scores[label]:.1f}%"],
        ["Compression (estimated QF)", str(qf)],
        ["Model used", MODEL_NAME],
        ["Heatmap method", CAM_METHOD],
    ]
    story.append(styled_table(details, [6 * cm, 10 * cm], "#1D9E75"))
    story.append(Spacer(1, 0.5 * cm))

    score_rows = [["Class", "Score"]] + [[k, f"{v:.1f}%"] for k, v in scores.items()]
    story.append(KeepTogether([Paragraph("Confidence Scores", styles["Heading2"]),
                               styled_table(score_rows, [8 * cm, 8 * cm], "#343a40")]))
    story.append(Spacer(1, 0.5 * cm))

    if compression_rows:
        story.append(Paragraph("Compression Analysis (this image re-compressed)", styles["Heading2"]))
        comp = [["Quality factor", "Prediction", "Confidence"]]
        comp += [[f"QF={r['QF']} ({QF_NAMES[r['QF']]})", r["Prediction"], f"{r['Confidence (%)']:.1f}%"]
                 for r in compression_rows]
        story.append(styled_table(comp, [6 * cm, 5 * cm, 5 * cm], "#343a40"))
        story.append(Spacer(1, 0.5 * cm))

    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=9, leading=12)
    story.append(Paragraph("How to read this report", styles["Heading2"]))
    story.append(Paragraph(
        "<b>In plain words:</b> this is an automatic estimate of whether the image looks real, edited, or made "
        "by AI. It is a guide, not proof. The percentages are the system's own confidence, not a guarantee. "
        "On images similar to those it learned from, it is right about 8 times out of 10. On images from newer "
        "AI tools, such as those seen on social media today, it can do no better than a guess, so a person "
        "should check any important result before relying on it.", body))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        "<b>Technical note:</b> on the held-out test set the model reached Macro F1 0.79 and AUC-ROC 0.93. "
        "On the external So-Fake-OOD benchmark of newer generators its accuracy was 32.7% (chance level for "
        "three classes is 33.3%), or 41.9% when image scale was matched. The model was trained on CASIA v2.0, "
        "IMD2020 and GenImage.", body))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        f"The model analyses {TW}x{TH} windows of the original pixels (no resizing). This report uses several "
        "tiles whose probabilities are averaged; multi-crop has not been separately benchmarked. Regions "
        "outside the analysed windows are not examined. The heatmap "
        f"is a coarse ({GRID_H}x{GRID_W}) {CAM_METHOD} overlay showing where the model looked; it is not proof of where "
        "an image was altered. The file hash lets anyone confirm later that the same file was analysed. "
        "Interpret results alongside domain expertise.",
        small,
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.read()


# ── Benchmark chart (correct left-to-right order: QF=100 -> QF=50) ─────────────
def benchmark_figure():
    x = range(len(QF_LEVELS))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for key, name, colour in [("f1", "3-class Macro F1", "#1D9E75"),
                              ("f1_bin", "Authentic vs AI-generated F1", "#3B6FB6")]:
        ys = [BENCHMARK[q][key] * 100 for q in QF_LEVELS]
        ax.plot(x, ys, marker="o", linewidth=2.5, color=colour, markersize=8,
                markerfacecolor="white", markeredgewidth=2, label=name)
        for i, y in enumerate(ys):
            ax.annotate(f"{y:.1f}", (i, y), textcoords="offset points", xytext=(0, 10),
                        ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"QF={q}\n({QF_NAMES[q].split(' ')[0]})" for q in QF_LEVELS])
    ax.set_ylabel("F1 (%)")
    ax.set_ylim(70, 100)
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ImageVerify")
    st.markdown(f"*{PROJECT_TITLE}*")
    st.divider()

    st.markdown("### Settings")
    st.markdown("**Detection model**")
    st.markdown(MODEL_NAME)
    st.caption(f"ImageNet-21k pretrained · Fine-tuned for 3-class detection · {TW}×{TH} native-resolution input")

    st.markdown("**Analysis mode**")
    st.markdown("Multi-crop (several tiles)")
    multi = True
    grid = MAX_ROWS   # fixed: at most 3 x 3 = 9 tiles, chosen automatically from the image size
    st.caption(f"Tiles are chosen automatically from the image size, up to {grid * grid}. "
               "A large photo is still only partly covered, and time grows with the number of tiles.")

    st.markdown("**Explainability method**")
    st.markdown(CAM_METHOD)
    st.caption("via pytorch-grad-cam with reshape_transform")

    st.divider()
    st.markdown("### Compression test")
    st.caption(
        "Upload a JPEG or PNG image. The app estimates its existing compression from the JPEG "
        "tables and re-tests it at QF = 100, 90, 75 and 50."
    )

    st.divider()
    st.markdown("### About")
    st.caption(
        "This system classifies images as **authentic**, **photo-edited**, or **AI-generated**, "
        "with CAM heatmap explanations and PDF report export."
    )
    st.caption("FYP 2025/2026 — University of Technology Sarawak")

# Stop early with a clear message if the weights file is missing
if load_model() is None:
    st.error(
        "Model weights not found. Put `vit_fyp_best.pth` "
        "in the same folder as app.py and restart the app."
    )
    st.stop()


# ── Main UI ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">Image Authenticity Detection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Upload an image to classify it as authentic, photo-edited, '
    'or AI-generated synthetic</div>',
    unsafe_allow_html=True,
)

tab_detect, tab_compression, tab_about = st.tabs(["Detect", "Compression Analysis", "About"])
result = None   # filled in by the Detect tab, reused by the Compression tab


# ── Tab 1: Detection ───────────────────────────────────────────────────────────
with tab_detect:
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        help="Upload an image to analyse. It is analysed at native resolution - no resizing.",
    )

    if uploaded_file is not None:
        raw = uploaded_file.getvalue()
        original_image = Image.open(io.BytesIO(raw)).convert("RGB")
        ow, oh = original_image.size

        qf = estimate_jpeg_quality(raw)
        qf_labels = {
            100: "No JPEG compression detected",
            90: "Lightly compressed",
            75: "Moderately compressed",
            50: "Heavily compressed (WhatsApp-like)",
        }
        st.info(f"Estimated compression: **QF={qf}** — {qf_labels[qf]}")

        with st.spinner("Analysing image (classification, CAM, compression test)..."):
            result = analyse(raw, multi, grid)
        label, scores = result["label"], result["scores"]

        st.info(f"Multi-crop: {result['n_tiles']} tile(s) covering about {result['coverage'] * 100:.0f}% of the image. "
                "The verdict averages the tile probabilities; this mode has not been separately benchmarked.")

        st.divider()
        note = " The model saw this portrait image rotated to landscape; it is shown upright here." if oh > ow else ""
        col_original, col_heatmap, _spacer = st.columns([3, 3, 2])   # narrower columns = smaller images
        with col_original:
            st.markdown('<div class="section-header">Original image</div>', unsafe_allow_html=True)
            st.image(original_image, width="stretch")
        with col_heatmap:
            st.markdown(f'<div class="section-header">{CAM_METHOD} heatmap</div>', unsafe_allow_html=True)
            st.image(result["heatmap_full"], width="stretch",
                     caption="Warm colours = regions that contributed most to the predicted class. Only the "
                             "strongest regions are shown. This explains the model's decision; it is not proof of "
                             f"where an image was altered.{note}")

        with st.expander("Per-tile results"):
            st.dataframe(result["tiles"].set_index("Tile"), width="stretch")

        st.divider()

        badge_class = {"Authentic": "badge-authentic", "Photo-edited": "badge-edited", "AI-generated": "badge-ai"}
        st.markdown(f'**Verdict:** <span class="{badge_class[label]}">{label}</span>', unsafe_allow_html=True)
        notes = reliability_notes(label, scores, result["tiles"])
        for note in notes:
            st.warning(note)
        st.write("")

        st.markdown('<div class="section-header">Confidence scores</div>', unsafe_allow_html=True)
        for cls, score in scores.items():
            st.markdown(f"**{cls}**")
            st.progress(score / 100, text=f"{score:.1f}%")

        st.divider()

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Confidence", f"{scores[label]:.1f}%")
        col_m2.metric("Compression QF (est.)", str(qf))
        col_m3.metric("Inference time", f"{result['elapsed']:.2f}s")
        col_m4.metric("Model", MODEL_NAME)

        st.caption(
            "Trained on CASIA v2.0, IMD2020 and GenImage. Results may be less reliable on very different "
            "image content or newer AI generators."
        )

        st.divider()

        st.markdown('<div class="section-header">Download report</div>', unsafe_allow_html=True)
        try:
            pdf_bytes = generate_pdf(
                filename=uploaded_file.name,
                label=label,
                scores=scores,
                qf=qf,
                crop_image=Image.fromarray(result["crop"]),
                heatmap=result["heatmap"],
                full_image=original_image,
                file_hash=hashlib.sha256(raw).hexdigest(),
                full_heatmap=result["heatmap_full"],
                compression_rows=result["compression"],
                orig_size=(ow, oh),
                mode_label=MODE_MULTI,
                n_tiles=result["n_tiles"],
                coverage=result["coverage"],
                tile_votes=tile_votes_text(result["tiles"]) if result["n_tiles"] > 1 else None,
                notes=notes,
                region_caption=(f"Most informative tile (tile {result['best_tile']} of {result['n_tiles']}, "
                                f"{TW}x{TH}, native resolution)"),
            )
            st.download_button(
                label="Download PDF report",
                data=pdf_bytes,
                file_name=f"imageverify_report_{uploaded_file.name.split('.')[0]}.pdf",
                mime="application/pdf",
                type="primary",
            )
        except ImportError:
            st.warning("ReportLab not installed. Run: `pip install reportlab`")
    else:
        st.info("Upload an image above to begin detection.")


# ── Tab 2: Compression Analysis ────────────────────────────────────────────────
with tab_compression:
    st.markdown("### Compression robustness analysis")

    st.markdown("#### 1. Benchmark on the held-out test set")
    st.caption("Single-centre-crop results of the original model on 2,788 test images, re-compressed "
               "at each JPEG quality factor. These benchmark values do not measure the app's multi-crop inference.")
    fig = benchmark_figure()
    chart_col, _ = st.columns([3, 2])          # chart takes about 60% of the page width
    with chart_col:
        st.pyplot(fig)
    plt.close(fig)

    base = BENCHMARK[100]["f1"]
    bench = pd.DataFrame({
        "Macro F1 (%)": [BENCHMARK[q]["f1"] * 100 for q in QF_LEVELS],
        "Accuracy (%)": [BENCHMARK[q]["acc"] * 100 for q in QF_LEVELS],
        "AUC (3-class)": [BENCHMARK[q]["auc"] for q in QF_LEVELS],
        "Authentic vs AI-generated F1 (%)": [BENCHMARK[q]["f1_bin"] * 100 for q in QF_LEVELS],
        "Macro F1 degradation vs QF=100 (%)": [(base - BENCHMARK[q]["f1"]) / base * 100 for q in QF_LEVELS],
    }, index=[f"QF={q} ({QF_NAMES[q].split(' ')[0]})" for q in QF_LEVELS])
    st.dataframe(bench.style.format({
        "Macro F1 (%)": "{:.2f}", "Accuracy (%)": "{:.2f}", "AUC (3-class)": "{:.4f}",
        "Authentic vs AI-generated F1 (%)": "{:.2f}", "Macro F1 degradation vs QF=100 (%)": "{:.2f}",
    }), width="stretch")
    st.caption("Macro F1 stays within about 1.7% of its uncompressed value even at QF=50. The "
               "Authentic-vs-AI-generated F1 (which excludes Photo-Edited images) does not decrease. "
               "The chart's y-axis starts at 70%.")

    st.divider()
    st.markdown("#### 2. Your uploaded image at each quality factor")
    if result is None:
        st.info("Upload an image in the Detect tab first.")
    else:
        comp_df = pd.DataFrame(result["compression"])
        comp_df["QF"] = [f"QF={q} ({QF_NAMES[q].split(' ')[0]})" for q in comp_df["QF"]]
        st.dataframe(comp_df.set_index("QF"), width="stretch")
        if any(r["Prediction"] != result["label"] for r in result["compression"]):
            st.warning("The prediction changes under compression for this image.")
        else:
            st.success("The prediction stays the same at all four quality factors.")


# ── Tab 3: About ───────────────────────────────────────────────────────────────
with tab_about:
    st.markdown("### About this system")
    st.markdown(f"""
    **Project title:** {PROJECT_TITLE}

    **What this system does:**
    - Classifies images into 3 categories: **Authentic**, **Photo-edited**, or **AI-generated synthetic**
    - Analyses images at **native resolution** ({TW}×{TH} windows, no resizing) so editing traces are preserved
    - **Multi-crop** analysis: several tiles across images, probabilities averaged (not separately benchmarked)
    - Tests detection robustness under **JPEG compression** at QF = 100, 90, 75 and 50
    - Generates **{CAM_METHOD} heatmaps** to visually explain model decisions
    - Exports **downloadable PDF reports** via ReportLab

    **Related systems compared (Table 2.3 of the report):**

    | System | Authentic | Photo-edited | AI-generated | CAM | Compression testing |
    |---|---|---|---|---|---|
    | PLADA | ✅ | ❌ | ✅ | ❌ | ✅ |
    | VERITAS | ✅ | ❌ | ✅ | ✅ | ❌ |
    | FakeShield | ✅ | ✅ | ✅ | ❌ | ✅* |
    | So-Fake-R1 | ✅ | ✅ | ✅ | ❌ | ❌ |
    | Buyuk et al. | ✅ | ✅ | ❌ | ❌ | ✅ |
    | **This system** | ✅ | ✅ | ✅ | ✅ | ✅ |

    *FakeShield tests JPEG QF 70 and 80 only.

    **Tech stack:** Python · PyTorch · HuggingFace Transformers · Albumentations · OpenCV · pytorch-grad-cam · Streamlit · ReportLab · NumPy · Pandas · Matplotlib

    **FYP 2025/2026 — University of Technology Sarawak**
    """)


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="footer">ImageVerify · FYP 2025/2026 · University of Technology Sarawak · Built with Streamlit</div>',
    unsafe_allow_html=True,
)