import os
import io
import math
import hashlib
import inspect
import uuid
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from PIL import Image, ImageDraw, ImageOps
from mobile_sam import SamPredictor, sam_model_registry
from streamlit_image_coordinates import streamlit_image_coordinates


# =========================================================
# KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Mangrove Mapping | MobileSAM",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_TYPE = "vit_t"
MODEL_NAME = "MobileSAM (TinyViT)"
CHECKPOINT_NAME = "mobile_sam.pt"

CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/"
    "ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt"
)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
CHECKPOINT_PATH = MODEL_DIR / CHECKPOINT_NAME

MAX_PREVIEW_WIDTH = 900     # lebar gambar untuk klik prompt/kalibrasi
MAX_RESULT_WIDTH = 1400     # lebar gambar untuk menampilkan hasil

GREEN = (35, 190, 105)
AMBER = (255, 170, 0)

UNIT_TO_METER = {
    "meter (m)": 1.0,
    "kilometer (km)": 1000.0,
    "feet (ft)": 0.3048,
    "mil (mi)": 1609.344,
}

M_CLICK = "Klik skala bar di gambar (termudah)"
M_TYPE = "Skala bar peta (ketik piksel)"
M_ZOOM = "Zoom level peta"
M_MANUAL = "GSD langsung"


def stretch(fn):
    """Kompatibel dengan Streamlit lama (use_container_width) dan baru (width='stretch')."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {"use_container_width": True}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {"width": "stretch"}


BTN = stretch(st.button)
IMG = stretch(st.image)


# =========================================================
# TAMPILAN (kontras tinggi, tema terang dipaksa)
# =========================================================

st.markdown(
    """
    <style>
    :root { color-scheme: light; }

    /* ---------- Latar ---------- */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: #f5f8f6 !important;
        color: #1c2b24 !important;
    }
    [data-testid="stHeader"] {
        background-color: rgba(245, 248, 246, 0.95) !important;
    }
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background-color: #e6efe9 !important;
    }

    /* ---------- Teks umum ---------- */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp p, .stApp li, .stApp label, .stApp legend,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stWidgetLabel"],
    .stApp [data-testid="stWidgetLabel"] *,
    .stApp [data-testid="stMetricLabel"] *,
    .stApp [data-testid="stMetricValue"] *,
    .stApp [data-testid="stRadio"] *,
    .stApp [data-testid="stCheckbox"] *,
    .stApp [data-testid="stSlider"] * {
        color: #1c2b24 !important;
    }
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] * {
        color: #4a5c53 !important;
    }
    .stApp code {
        background: #dfeae3 !important;
        color: #164b38 !important;
    }
    .stApp hr { border-color: #cfdcd4 !important; }

    /* ---------- Kartu & judul kustom ---------- */
    .stApp .main-title {
        font-size: 30px; font-weight: 750;
        color: #164b38 !important; margin-bottom: 2px;
    }
    .stApp .subtitle {
        color: #4a5c53 !important; font-size: 14px; margin-bottom: 22px;
    }
    .stApp .section-title {
        color: #164b38 !important; font-size: 19px; font-weight: 700;
        margin-top: 10px; margin-bottom: 8px;
    }
    .stApp .metric-card {
        background: #ffffff; border: 1px solid #d5e2da;
        border-radius: 13px; padding: 17px; min-height: 100px;
    }
    .stApp .metric-label {
        color: #4a5c53 !important; font-size: 13px; margin-bottom: 7px;
    }
    .stApp .metric-value {
        color: #164b38 !important; font-size: 25px; font-weight: 750;
    }
    .stApp .info-card {
        background: #e1efe7; border-left: 4px solid #2f7d5b;
        border-radius: 8px; padding: 12px 15px;
        font-size: 13px; margin-bottom: 15px;
    }
    .stApp .info-card, .stApp .info-card * { color: #1f4a38 !important; }

    /* ---------- Tombol biasa (latar putih, teks hijau tua) ---------- */
    .stApp [data-testid^="stBaseButton"]:not([data-testid="stBaseButton-primary"]):not([kind="primary"]),
    .stApp [data-testid="stDownloadButton"] > button {
        background: #ffffff !important;
        border: 1px solid #8fb09e !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
        min-height: 42px;
    }
    .stApp [data-testid^="stBaseButton"]:not([data-testid="stBaseButton-primary"]):not([kind="primary"]) *,
    .stApp [data-testid="stDownloadButton"] > button * {
        color: #164b38 !important;
    }
    .stApp [data-testid^="stBaseButton"]:not([data-testid="stBaseButton-primary"]):not([kind="primary"]):hover:not(:disabled),
    .stApp [data-testid="stDownloadButton"] > button:hover:not(:disabled) {
        background: #e1efe7 !important;
        border-color: #2f7d5b !important;
    }
    .stApp [data-testid^="stBaseButton"]:disabled { opacity: 0.45 !important; }

    /* ---------- Tombol utama (latar hijau, teks PUTIH) ---------- */
    .stApp [data-testid="stBaseButton-primary"],
    .stApp button[kind="primary"] {
        background: #1f6b4a !important;
        border: 1px solid #1f6b4a !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
        min-height: 42px;
    }
    .stApp [data-testid="stBaseButton-primary"],
    .stApp [data-testid="stBaseButton-primary"] *,
    .stApp button[kind="primary"],
    .stApp button[kind="primary"] * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .stApp [data-testid="stBaseButton-primary"]:hover:not(:disabled),
    .stApp button[kind="primary"]:hover:not(:disabled) {
        background: #164b38 !important;
        border-color: #164b38 !important;
    }

    /* ---------- Input ---------- */
    .stApp input, .stApp textarea {
        color: #1c2b24 !important;
        -webkit-text-fill-color: #1c2b24 !important;
        background: #ffffff !important;
    }
    .stApp [data-baseweb="input"],
    .stApp [data-baseweb="base-input"],
    .stApp [data-baseweb="select"] > div {
        background: #ffffff !important;
        border-color: #a9c3b4 !important;
    }
    .stApp [data-baseweb="select"] * { color: #1c2b24 !important; }
    [data-baseweb="popover"], [data-baseweb="popover"] ul,
    [data-baseweb="menu"] { background: #ffffff !important; }
    [data-baseweb="popover"] *, [data-baseweb="menu"] * {
        color: #1c2b24 !important;
    }

    /* ---------- Uploader ---------- */
    .stApp [data-testid="stFileUploaderDropzone"] {
        background: #ffffff !important;
        border: 1.5px dashed #7fa591 !important;
        border-radius: 12px;
    }
    .stApp [data-testid="stFileUploaderDropzone"] *,
    .stApp [data-testid="stFileUploaderFile"] * { color: #1c2b24 !important; }
    .stApp [data-testid="stFileUploaderDropzone"] button {
        background: #ffffff !important;
        border: 1px solid #8fb09e !important;
    }

    /* ---------- Alert, expander, tabel ---------- */
    .stApp [data-testid="stAlert"],
    .stApp [data-testid="stAlert"] > div {
        background: #eaf0ec !important;
        border-radius: 10px;
    }
    .stApp [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]),
    .stApp [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) > div {
        background: #d9f0e2 !important;
    }
    .stApp [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]),
    .stApp [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) > div {
        background: #dcebf7 !important;
    }
    .stApp [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
    .stApp [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) > div {
        background: #fff1c9 !important;
    }
    .stApp [data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
    .stApp [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) > div {
        background: #fde0e0 !important;
    }
    .stApp [data-testid="stAlert"] * { color: #1c2b24 !important; }
    .stApp [data-testid="stExpander"] {
        background: #ffffff; border: 1px solid #d5e2da; border-radius: 10px;
    }
    .stApp [data-testid="stExpander"] summary *,
    .stApp [data-testid="stExpander"] * { color: #1c2b24 !important; }
    .stApp table { background: #ffffff !important; }
    .stApp th, .stApp td {
        color: #1c2b24 !important;
        border-color: #d5e2da !important;
    }
    .stApp th { background: #e1efe7 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# FUNGSI CHECKPOINT
# =========================================================

def download_checkpoint():
    """Mengunduh bobot MobileSAM. Memakai nama file sementara unik agar
    beberapa proses/rerun yang berjalan bersamaan tidak saling menimpa."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if CHECKPOINT_PATH.exists():
        if CHECKPOINT_PATH.stat().st_size > 1_000_000:
            return
        CHECKPOINT_PATH.unlink(missing_ok=True)

    temporary_path = MODEL_DIR / f"{CHECKPOINT_NAME}.{uuid.uuid4().hex}.part"

    try:
        request = urllib.request.Request(
            CHECKPOINT_URL,
            headers={"User-Agent": "Mozilla/5.0"},
        )

        downloaded = 0

        with urllib.request.urlopen(request, timeout=180) as response:
            total_size = response.headers.get("Content-Length")
            total_size = int(total_size) if total_size else None

            with open(temporary_path, "wb") as file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    file.write(chunk)
                    downloaded += len(chunk)

        if downloaded < 1_000_000:
            raise RuntimeError(
                "File model yang terunduh terlalu kecil. "
                "Periksa kembali sumber checkpoint."
            )

        if total_size and downloaded != total_size:
            raise RuntimeError(
                "Unduhan model tidak lengkap. Coba muat ulang halaman."
            )

        os.replace(temporary_path, CHECKPOINT_PATH)

    except Exception:
        temporary_path.unlink(missing_ok=True)

        # Proses lain mungkin sudah berhasil mengunduh lebih dulu.
        if CHECKPOINT_PATH.exists() and CHECKPOINT_PATH.stat().st_size > 1_000_000:
            return
        raise


@st.cache_resource(show_spinner=False)
def ensure_checkpoint():
    """Dijalankan sekali per proses server; sesi lain menunggu hingga selesai."""
    download_checkpoint()
    return str(CHECKPOINT_PATH)


@st.cache_resource(show_spinner=False, max_entries=1)
def load_sam_model(checkpoint_path, model_type):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = sam_model_registry[model_type](checkpoint=checkpoint_path)
    model.to(device=device)
    model.eval()

    return model, device


# =========================================================
# MEMBACA CITRA
# =========================================================

def _stretch_band(band, nodata=None):
    """Normalisasi persentil 2-98 ke 0-255."""
    valid = np.isfinite(band)
    if nodata is not None:
        valid &= band != nodata

    if not np.any(valid):
        return np.zeros(band.shape, dtype=np.uint8)

    values = band[valid]
    if values.size > 2_000_000:
        values = values[:: max(1, values.size // 2_000_000)]

    low, high = np.percentile(values, [2, 98])
    if high <= low:
        high = low + 1

    scaled = np.clip((band - low) / (high - low), 0, 1)
    scaled[~valid] = 0
    return (scaled * 255).astype(np.uint8)


def _read_geotiff(file_bytes, band_order):
    import rasterio
    from rasterio.io import MemoryFile

    with MemoryFile(file_bytes) as memory_file:
        with memory_file.open() as dataset:
            count = dataset.count
            nodata = dataset.nodata
            dtype = dataset.dtypes[0]

            if count >= 3:
                if max(band_order) > count:
                    raise RuntimeError(
                        f"GeoTIFF hanya punya {count} band, "
                        f"tetapi band {max(band_order)} diminta."
                    )
                bands = dataset.read(list(band_order))
            elif count == 2:
                first, second = dataset.read(1), dataset.read(2)
                bands = np.stack([first, second, first], axis=0)
            else:
                first = dataset.read(1)
                bands = np.stack([first, first, first], axis=0)

            transform = dataset.transform
            crs = dataset.crs
            bounds = dataset.bounds

    # --- GSD dalam METER ---
    gsd_x = gsd_y = None
    pixel_x, pixel_y = abs(transform.a), abs(transform.e)

    if crs is not None and pixel_x > 0 and pixel_y > 0:
        if crs.is_geographic:
            # Ukuran piksel dalam derajat -> meter
            lat = (bounds.top + bounds.bottom) / 2
            gsd_x = pixel_x * 111_320 * math.cos(math.radians(lat))
            gsd_y = pixel_y * 110_574
        else:
            factor = 1.0
            try:
                factor = float(crs.linear_units_factor[1])
            except Exception:
                pass
            gsd_x, gsd_y = pixel_x * factor, pixel_y * factor

    # --- Konversi ke RGB 8-bit ---
    if dtype == "uint8":
        rgb = np.moveaxis(bands, 0, -1).astype(np.uint8)
    else:
        bands = bands.astype(np.float32)
        rgb = np.stack(
            [_stretch_band(bands[i], nodata) for i in range(3)],
            axis=-1,
        )

    geo = {
        "transform": tuple(transform)[:6],
        "crs_wkt": crs.to_wkt() if crs is not None else None,
    }

    gsd = None
    if gsd_x and gsd_y:
        gsd = math.sqrt(gsd_x * gsd_y)

    return Image.fromarray(rgb), gsd, (str(crs) if crs else None), geo


@st.cache_data(show_spinner="Membaca citra...", max_entries=2)
def load_image(_file_bytes, file_hash, filename, band_order):
    """
    Membaca PNG/JPG/JPEG dan GeoTIFF.
    Mengembalikan (citra RGB, GSD meter/piksel jika ada, nama CRS, info georeferensi).
    """
    name = filename.lower()

    if name.endswith((".tif", ".tiff")):
        try:
            return _read_geotiff(_file_bytes, band_order)
        except ImportError:
            raise RuntimeError(
                "Untuk membaca GeoTIFF, tambahkan rasterio ke requirements.txt."
            )
        except RuntimeError:
            raise
        except Exception as error:
            raise RuntimeError(f"Gagal membaca GeoTIFF: {error}")

    image = Image.open(io.BytesIO(_file_bytes))
    image = ImageOps.exif_transpose(image).convert("RGB")
    return image, None, None, None


def create_preview(image, max_width=MAX_PREVIEW_WIDTH):
    width, height = image.size
    if width <= max_width:
        return image.copy()

    new_height = int(height * max_width / width)
    return image.resize((max_width, new_height), Image.Resampling.LANCZOS)


# =========================================================
# KLIK PADA GAMBAR
# =========================================================

def parse_click(click, image_size, preview_size):
    """
    Mengubah koordinat klik (pada gambar yang tampil di browser)
    menjadi koordinat piksel citra asli.
    Memakai lebar/tinggi tampilan sebenarnya dari komponen,
    sehingga tetap akurat walau gambar diperkecil oleh layar.
    """
    image_w, image_h = image_size
    shown_w = click.get("width") or preview_size[0]
    shown_h = click.get("height") or preview_size[1]

    x = int(click["x"] * image_w / shown_w)
    y = int(click["y"] * image_h / shown_h)

    x = min(max(x, 0), image_w - 1)
    y = min(max(y, 0), image_h - 1)

    click_id = click.get("unix_time") or (click["x"], click["y"])
    return x, y, click_id


def annotate_preview(image, prompt_points, prompt_labels, calib_points=None):
    """Menggambar titik prompt (bulat) dan titik kalibrasi (kotak biru)."""

    preview = image.copy().convert("RGB")
    draw = ImageDraw.Draw(preview)
    radius = max(5, int(preview.width / 120))

    if calib_points:
        points = [tuple(p) for p in calib_points]
        blue = (30, 100, 230)

        if len(points) == 2:
            draw.line(points, fill=blue, width=3)

        for x, y in points:
            draw.rectangle(
                (x - radius, y - radius, x + radius, y + radius),
                fill=blue,
                outline="white",
                width=2,
            )

    for (x, y), label in zip(prompt_points, prompt_labels):
        color = (30, 200, 90) if label == 1 else (235, 65, 65)
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=color,
            outline="white",
            width=2,
        )

    return preview


def to_preview_coords(points, scale_x, scale_y):
    return [(int(x / scale_x), int(y / scale_y)) for x, y in points]


# =========================================================
# SEGMENTASI
# =========================================================

def get_predictor(model, image, image_hash):
    """Embedding citra dihitung sekali saja per citra (hemat waktu)."""

    if (
        st.session_state.predictor is None
        or st.session_state.predictor_hash != image_hash
    ):
        predictor = SamPredictor(model)
        predictor.set_image(np.array(image.convert("RGB")))
        st.session_state.predictor = predictor
        st.session_state.predictor_hash = image_hash

    return st.session_state.predictor


def run_prediction(predictor, points, labels):
    masks, scores, _ = predictor.predict(
        point_coords=np.array(points, dtype=np.float32),
        point_labels=np.array(labels, dtype=np.int32),
        multimask_output=True,
    )
    return masks.astype(bool), [float(s) for s in scores]


def create_overlay(image, layers, alpha=0.45):
    """layers: daftar (mask, warna RGB)."""

    array = np.array(image.convert("RGB")).astype(np.float32)

    for mask, color in layers:
        m = np.asarray(mask).astype(bool)
        array[m] = array[m] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha

    return Image.fromarray(array.astype(np.uint8))


# =========================================================
# EVALUASI IoU DAN DICE
# =========================================================

def calculate_iou_dice(prediction, ground_truth):
    prediction = np.asarray(prediction).astype(bool)
    ground_truth = np.asarray(ground_truth).astype(bool)

    if prediction.shape != ground_truth.shape:
        raise ValueError("Ukuran mask prediksi dan ground truth harus sama.")

    intersection = np.logical_and(prediction, ground_truth).sum()
    union = np.logical_or(prediction, ground_truth).sum()
    total = prediction.sum() + ground_truth.sum()

    iou = intersection / union if union > 0 else 1.0
    dice = (2 * intersection) / total if total > 0 else 1.0

    return float(iou), float(dice)


def read_ground_truth(uploaded_mask, target_shape=None, auto_resize=False):
    """Membaca ground truth sebagai mask biner (mendukung PNG/JPG/GeoTIFF)."""

    name = uploaded_mask.name.lower()
    data = uploaded_mask.getvalue()
    array = None

    if name.endswith((".tif", ".tiff")):
        try:
            from rasterio.io import MemoryFile

            with MemoryFile(data) as memory_file:
                with memory_file.open() as dataset:
                    array = dataset.read(1)
        except ImportError:
            array = None

    if array is None:
        array = np.asarray(Image.open(io.BytesIO(data)).convert("L"))

    # Mask berlabel 0/1 -> ambang 0; mask 0/255 (atau JPG ber-noise) -> ambang 127
    threshold = 0 if array.max() <= 1 else 127
    binary = array > threshold

    if auto_resize and target_shape is not None and binary.shape != target_shape:
        resized = Image.fromarray(binary.astype(np.uint8) * 255).resize(
            (target_shape[1], target_shape[0]),
            Image.Resampling.NEAREST,
        )
        binary = np.asarray(resized) > 127

    return binary


# =========================================================
# FUNGSI EKSPOR
# =========================================================

def image_to_bytes(image, image_format="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def mask_to_bytes(mask):
    mask_image = Image.fromarray(np.asarray(mask).astype(np.uint8) * 255)
    return image_to_bytes(mask_image)


def mask_to_geotiff_bytes(mask, geo):
    """Mask biner (1 = mangrove) dengan georeferensi yang sama seperti citra asal."""

    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine

    height, width = mask.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint8",
        "transform": Affine(*geo["transform"]),
        "compress": "lzw",
    }
    if geo.get("crs_wkt"):
        profile["crs"] = geo["crs_wkt"]

    with MemoryFile() as memory_file:
        with memory_file.open(**profile) as dataset:
            dataset.write(np.asarray(mask).astype(np.uint8), 1)
        return memory_file.read()


def create_csv_report(row):
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8-sig")


# =========================================================
# SESSION STATE
# =========================================================

DEFAULT_STATE = {
    "points": [],
    "labels": [],
    "candidates": None,
    "scores": None,
    "selected_candidate": 0,
    "saved_mask": None,
    "saved_count": 0,
    "image_hash": None,
    "image_name": None,
    "last_click_id": None,
    "calib_points": [],
    "last_calib_id": None,
    "predictor": None,
    "predictor_hash": None,
    "export": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_segmentation():
    """Menghapus prompt dan kandidat aktif. (last_click_id sengaja tidak dihapus,
    agar klik lama tidak ditambahkan ulang setelah rerun.)"""
    st.session_state.points = []
    st.session_state.labels = []
    st.session_state.candidates = None
    st.session_state.scores = None
    st.session_state.selected_candidate = 0


def reset_all():
    reset_segmentation()
    st.session_state.saved_mask = None
    st.session_state.saved_count = 0
    st.session_state.calib_points = []
    st.session_state.predictor = None
    st.session_state.predictor_hash = None
    st.session_state.export = None


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="main-title">🌿 Mangrove Mapping Dashboard</div>
    <div class="subtitle">
        Pemetaan tutupan mangrove menggunakan
        Segment Anything Model berbasis prompt.
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# MEMUAT MODEL
# =========================================================

if not CHECKPOINT_PATH.exists():
    with st.spinner("Menyiapkan model MobileSAM untuk pertama kali..."):
        try:
            ensure_checkpoint()
        except Exception as error:
            st.error(f"Gagal mengunduh model: {error}")
            st.info(
                "Pastikan aplikasi memiliki akses internet "
                "dan URL checkpoint dapat diakses."
            )
            st.stop()

try:
    with st.spinner("Memuat model MobileSAM..."):
        sam_model, DEVICE = load_sam_model(str(CHECKPOINT_PATH), MODEL_TYPE)
except Exception as error:
    st.error(f"Model gagal dimuat: {error}")
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 🌱 Pengaturan")

    st.info(
        f"{MODEL_NAME}\n\nPerangkat: {'GPU' if DEVICE == 'cuda' else 'CPU'}"
    )

    overlay_alpha = st.slider(
        "Transparansi overlay",
        min_value=0.1,
        max_value=0.9,
        value=0.45,
        step=0.05,
    )

    st.markdown("---")
    st.markdown("**Panduan penggunaan**")
    st.markdown(
        """
        1. Unggah citra mangrove.
        2. Tetapkan GSD (resolusi spasial).
        3. Klik titik positif (+) pada mangrove dan negatif (−) pada non-mangrove.
        4. Jalankan segmentasi, pilih kandidat mask terbaik.
        5. Simpan segmen, ulangi untuk area mangrove lain.
        6. Periksa luas, evaluasi, lalu unduh hasil.
        """
    )

    st.markdown("---")
    st.caption(
        "IoU dan Dice dihitung dengan membandingkan "
        "mask prediksi terhadap ground truth."
    )


# =========================================================
# 1. UPLOAD CITRA
# =========================================================

st.markdown(
    '<div class="section-title">1. Unggah Citra</div>',
    unsafe_allow_html=True,
)

uploaded_image = st.file_uploader(
    "Pilih citra mangrove",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
    help="Format yang didukung: PNG, JPG, JPEG, dan GeoTIFF.",
)

if uploaded_image is None:
    st.markdown(
        """
        <div class="info-card">
            Silakan unggah citra terlebih dahulu untuk
            memulai proses segmentasi mangrove.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

file_bytes = uploaded_image.getvalue()
current_hash = hashlib.md5(file_bytes).hexdigest()
is_geotiff = uploaded_image.name.lower().endswith((".tif", ".tiff"))

if st.session_state.image_hash != current_hash:
    reset_all()
    st.session_state.image_hash = current_hash
    st.session_state.image_name = uploaded_image.name

band_order = (1, 2, 3)
if is_geotiff:
    with st.sidebar:
        st.markdown("---")
        st.markdown("**Band GeoTIFF → RGB**")
        st.caption(
            "Untuk Sentinel-2 (B2,B3,B4,...) urutan RGB biasanya band 3, 2, 1."
        )
        band_r = st.number_input("Band merah (R)", 1, 50, 1, key="band_r")
        band_g = st.number_input("Band hijau (G)", 1, 50, 2, key="band_g")
        band_b = st.number_input("Band biru (B)", 1, 50, 3, key="band_b")
        band_order = (int(band_r), int(band_g), int(band_b))

try:
    original_image, metadata_gsd, crs_name, geo_info = load_image(
        file_bytes,
        current_hash,
        uploaded_image.name,
        band_order,
    )
except Exception as error:
    st.error(str(error))
    st.stop()

image_width, image_height = original_image.size
preview_image = create_preview(original_image)
preview_width, preview_height = preview_image.size
scale_x = image_width / preview_width
scale_y = image_height / preview_height

info_col1, info_col2, info_col3 = st.columns(3)
with info_col1:
    st.metric("Lebar Citra", f"{image_width:,} px")
with info_col2:
    st.metric("Tinggi Citra", f"{image_height:,} px")
with info_col3:
    st.metric("Jenis File", "GeoTIFF" if is_geotiff else "PNG / JPG")

if crs_name:
    st.caption(f"Sistem koordinat: {crs_name}")

if max(image_width, image_height) > 2048:
    st.warning(
        "Citra berukuran besar. SAM memproses citra pada sisi terpanjang "
        "1024 piksel, sehingga detail kecil bisa hilang pada citra yang "
        "sangat besar. Pertimbangkan memotong (crop) citra per area."
    )


# =========================================================
# 2. GSD / RESOLUSI SPASIAL
# =========================================================

st.markdown(
    '<div class="section-title">2. Pengaturan Resolusi Spasial (GSD)</div>',
    unsafe_allow_html=True,
)

gsd = None
gsd_method_label = ""

if metadata_gsd is not None:
    gsd_method_label = "Metadata GeoTIFF"
    st.success(
        f"GSD terdeteksi dari metadata GeoTIFF: {metadata_gsd:.4f} meter/piksel"
    )
    gsd = st.number_input(
        "GSD (meter/piksel)",
        min_value=0.0001,
        value=float(metadata_gsd),
        step=0.1,
        format="%.4f",
        help="Nilai awal diambil dari metadata. Ubah hanya jika Anda yakin.",
    )

else:
    if is_geotiff:
        st.warning(
            "GeoTIFF ini tidak memiliki CRS/georeferensi yang valid, "
            "jadi GSD harus ditentukan manual."
        )

    st.markdown(
        """
        <div class="info-card">
            GSD = jarak di permukaan bumi (meter) yang diwakili oleh satu piksel.
            Untuk citra PNG/JPG hasil tangkapan layar peta, pilih cara
            penentuan GSD di bawah. Cara termudah: lihat skala bar pada
            gambar, ketik angkanya, lalu <b>klik kedua ujung garis skala bar</b>
            langsung di gambar. Tidak perlu aplikasi lain.
        </div>
        """,
        unsafe_allow_html=True,
    )

    method = st.radio(
        "Cara menentukan GSD",
        [M_CLICK, M_TYPE, M_ZOOM, M_MANUAL],
        horizontal=True,
        key="gsd_method",
    )
    gsd_method_label = method

    if method == M_CLICK:
        real_col1, real_col2 = st.columns([2, 1])
        with real_col1:
            real_length = st.number_input(
                "Angka yang tertulis di skala bar pada gambar",
                min_value=0.001,
                value=50.0,
                step=10.0,
                help="Contoh: skala bar bertuliskan 50 m, isi 50.",
            )
        with real_col2:
            unit_name = st.selectbox("Satuan", list(UNIT_TO_METER.keys()))
        real_length_m = real_length * UNIT_TO_METER[unit_name]

        st.markdown(
            "Cari skala bar pada gambar (biasanya di pojok kiri/kanan bawah), "
            "lalu klik **ujung kiri** dan **ujung kanan** garisnya "
            "(ditandai kotak biru)."
        )

        calib_preview = create_preview(original_image, 1400)
        calib_w, calib_h = calib_preview.size
        calib_sx = image_width / calib_w
        calib_sy = image_height / calib_h

        calib_points = st.session_state.calib_points
        calib_image = annotate_preview(
            calib_preview,
            [],
            [],
            to_preview_coords(calib_points, calib_sx, calib_sy),
        )

        calib_click = streamlit_image_coordinates(
            calib_image,
            key=f"calib_{current_hash}",
        )

        if calib_click is not None:
            cx, cy, cid = parse_click(
                calib_click,
                (image_width, image_height),
                (calib_w, calib_h),
            )
            if cid != st.session_state.last_calib_id:
                st.session_state.last_calib_id = cid
                if len(calib_points) >= 2:
                    st.session_state.calib_points = []
                st.session_state.calib_points.append([cx, cy])
                st.rerun()

        if len(calib_points) == 2:
            pixel_length = math.dist(calib_points[0], calib_points[1])
            gsd = real_length_m / pixel_length if pixel_length > 0 else None
            st.caption(f"Panjang skala bar pada gambar: {pixel_length:.1f} piksel")
        else:
            st.caption(
                f"Titik kalibrasi: {len(calib_points)}/2. "
                "Klik lagi setelah 2 titik untuk mengulang."
            )

        if st.button(
            "↩️ Ulangi Kalibrasi",
            disabled=len(calib_points) == 0,
            **BTN,
        ):
            st.session_state.calib_points = []
            st.rerun()

        st.caption(
            "Tips: klik tepat di ujung garis skala bar. Skala bar yang lebih "
            "panjang memberi GSD yang lebih teliti."
        )

    elif method == M_TYPE:
        real_col1, real_col2, real_col3 = st.columns(3)
        with real_col1:
            real_length = st.number_input(
                "Angka pada skala bar",
                min_value=0.001,
                value=50.0,
                step=10.0,
                help="Contoh: skala bar menunjukkan 50 m, isi 50.",
            )
        with real_col2:
            unit_name = st.selectbox("Satuan", list(UNIT_TO_METER.keys()))
        with real_col3:
            pixel_length = st.number_input(
                "Panjang garis skala bar pada citra (piksel)",
                min_value=1.0,
                value=100.0,
                step=1.0,
            )

        gsd = real_length * UNIT_TO_METER[unit_name] / pixel_length

        with st.expander("📍 Dari mana nilai ini didapat?"):
            st.markdown(
                """
                **Angka dan satuan skala bar**
                Lihat pojok kiri bawah (atau kanan bawah) peta pada screenshot.
                Di sana ada garis pendek dengan teks, misalnya **50 m**
                (Google Maps/Earth, QGIS, ArcGIS, dan peta web lain punya
                skala bar serupa).

                **Panjang garis skala bar dalam piksel**
                Ukur garis itu pada file yang Anda unggah ke aplikasi ini,
                dengan ukuran aslinya (jangan di-resize atau di-crop-resize):
                1. Buka gambar di Paint (Windows), GIMP, ImageJ, atau Photopea.
                2. Arahkan kursor ke ujung kiri garis dan catat koordinat X
                   (di Paint tampil di bilah status bawah).
                3. Lakukan hal yang sama di ujung kanan garis.
                4. Panjang piksel = X kanan − X kiri.

                Gunakan skala bar yang paling panjang agar kesalahan ukur
                1–2 piksel tidak terlalu berpengaruh.
                """
            )

    elif method == M_ZOOM:
        zoom_col1, zoom_col2, zoom_col3 = st.columns(3)
        with zoom_col1:
            zoom_level = st.number_input(
                "Zoom level peta", min_value=0, max_value=23, value=17, step=1
            )
        with zoom_col2:
            latitude = st.number_input(
                "Lintang lokasi (derajat)",
                min_value=-85.0,
                max_value=85.0,
                value=-4.0,
                step=0.1,
                format="%.4f",
                help="Selatan bernilai negatif.",
            )
        with zoom_col3:
            dpr = st.number_input(
                "Faktor skala layar (DPR)",
                min_value=1.0,
                max_value=4.0,
                value=1.0,
                step=0.5,
                help="Layar retina/HiDPI biasanya 2.0. Screenshot dari layar "
                "2× memiliki piksel dua kali lebih rapat.",
            )

        gsd = (
            156543.03392
            * math.cos(math.radians(latitude))
            / (2 ** zoom_level)
            / dpr
        )

        with st.expander("📍 Dari mana nilai ini didapat?"):
            st.markdown(
                """
                - **Zoom level dan lintang:** pada Google Maps, lihat URL
                  di browser, bagian `@lintang,bujur,17z` (angka sebelum `z`
                  adalah zoom). Pada OpenStreetMap, lihat `#map=17/lintang/bujur`.
                  Lintang lokasi mangrove juga bisa dibaca dari URL itu
                  (selatan bernilai negatif).
                - **Faktor skala layar (DPR):** 1.0 untuk layar biasa,
                  2.0 untuk laptop/HP retina. Jika ragu, gunakan cara skala bar.
                """
            )

        st.caption(
            "Rumus Web Mercator (ubin 256 px): GSD = 156543,03 × cos(lintang) "
            "÷ 2^zoom ÷ DPR. Berlaku jika screenshot tidak di-resize/crop-resize. "
            "Peta berbasis ubin 512 px (Mapbox/MapLibre) memakai zoom yang "
            "bergeser 1 level. Hasilnya hanya perkiraan."
        )

    else:
        gsd = st.number_input(
            "GSD (meter/piksel)",
            min_value=0.0001,
            value=10.0,
            step=0.5,
            format="%.4f",
            help="Mis. Sentinel-2 band 10 m → 10.",
        )

        with st.expander("📍 Dari mana nilai ini didapat?"):
            st.markdown(
                """
                - **Citra satelit:** lihat spesifikasi produknya
                  (Sentinel-2 band RGB = 10 m, Landsat 8/9 = 30 m).
                - **Citra drone:** lihat laporan pemrosesan
                  (Pix4D, Agisoft, atau WebODM menampilkan nilai *GSD*).
                - **Data dari QGIS:** Layer Properties → Information →
                  *Pixel Size*, lalu pastikan satuannya meter.
                """
            )

if gsd is not None:
    footprint_w = image_width * gsd
    footprint_h = image_height * gsd
    st.success(
        f"GSD terpakai: **{gsd:.4f} meter/piksel** · "
        f"cakupan citra ≈ {footprint_w:,.0f} × {footprint_h:,.0f} m "
        f"({footprint_w * footprint_h / 10_000:,.2f} ha)"
    )
    st.caption(
        "Cek kewajaran: cakupan di atas harus sesuai dengan ukuran area "
        "yang Anda ketahui di lapangan/peta."
    )
    if gsd < 0.01 or gsd > 500:
        st.warning("Nilai GSD tampak tidak wajar. Periksa kembali input Anda.")
else:
    st.warning(
        "GSD belum ditetapkan. Segmentasi tetap bisa dijalankan, "
        "tetapi estimasi luas baru muncul setelah GSD diisi."
    )


# =========================================================
# 3. PROMPT SEGMENTASI
# =========================================================

st.markdown(
    '<div class="section-title">3. Segmentasi Berbasis Prompt</div>',
    unsafe_allow_html=True,
)

prompt_col1, prompt_col2 = st.columns([2, 1])

with prompt_col1:
    prompt_type = st.radio(
        "Pilih jenis prompt sebelum mengeklik citra:",
        ["Positif (+)", "Negatif (-)"],
        horizontal=True,
        key="prompt_type",
    )

with prompt_col2:
    st.markdown(
        """
        <div class="info-card">
            <b>Positif (+)</b>: titik pada mangrove.<br>
            <b>Negatif (-)</b>: titik pada objek bukan mangrove.
        </div>
        """,
        unsafe_allow_html=True,
    )

prompt_image = annotate_preview(
    preview_image,
    to_preview_coords(st.session_state.points, scale_x, scale_y),
    st.session_state.labels,
)

clicked_position = streamlit_image_coordinates(
    prompt_image,
    key=f"image_click_{current_hash}",
)

if clicked_position is not None:
    px, py, pid = parse_click(
        clicked_position,
        (image_width, image_height),
        (preview_width, preview_height),
    )

    if pid != st.session_state.last_click_id:
        st.session_state.last_click_id = pid
        st.session_state.points.append([px, py])
        st.session_state.labels.append(1 if prompt_type == "Positif (+)" else 0)
        st.rerun()

positive_count = st.session_state.labels.count(1)
negative_count = st.session_state.labels.count(0)

count_col1, count_col2 = st.columns(2)
with count_col1:
    st.metric("Prompt Positif", positive_count)
with count_col2:
    st.metric("Prompt Negatif", negative_count)

if st.session_state.points:
    with st.expander(f"Daftar prompt ({len(st.session_state.points)})"):
        prompt_table = pd.DataFrame(
            [
                {
                    "No.": i,
                    "Jenis Prompt": "Positif" if lab == 1 else "Negatif",
                    "X (piksel)": pt[0],
                    "Y (piksel)": pt[1],
                }
                for i, (pt, lab) in enumerate(
                    zip(st.session_state.points, st.session_state.labels),
                    start=1,
                )
            ]
        ).set_index("No.")
        st.table(prompt_table)

button_col1, button_col2 = st.columns(2)

with button_col1:
    if st.button(
        "↩️ Hapus Prompt Terakhir",
        disabled=len(st.session_state.points) == 0,
        **BTN,
    ):
        st.session_state.points.pop()
        st.session_state.labels.pop()
        st.session_state.candidates = None
        st.session_state.scores = None
        st.rerun()

with button_col2:
    if st.button(
        "🗑️ Reset Semua Prompt",
        disabled=len(st.session_state.points) == 0,
        **BTN,
    ):
        reset_segmentation()
        st.rerun()

st.markdown("---")

if st.button("🌿 Jalankan Segmentasi Mangrove", type="primary", **BTN):
    if len(st.session_state.points) == 0:
        st.warning("Tambahkan minimal satu titik prompt terlebih dahulu.")

    elif 1 not in st.session_state.labels:
        st.warning("Tambahkan minimal satu prompt positif pada area mangrove.")

    else:
        try:
            with st.spinner("MobileSAM sedang melakukan segmentasi..."):
                predictor = get_predictor(sam_model, original_image, current_hash)
                masks, scores = run_prediction(
                    predictor,
                    st.session_state.points,
                    st.session_state.labels,
                )

            st.session_state.candidates = masks
            st.session_state.scores = scores
            st.session_state.selected_candidate = int(np.argmax(scores))
            st.success("Segmentasi berhasil dilakukan.")

        except Exception as error:
            st.error(f"Segmentasi gagal: {error}")


# =========================================================
# 4. KANDIDAT MASK & HASIL AKHIR
# =========================================================

current_mask = None

if st.session_state.candidates is not None:
    st.markdown(
        '<div class="section-title">4. Pilih Kandidat Mask</div>',
        unsafe_allow_html=True,
    )

    candidate_scores = st.session_state.scores

    st.radio(
        "SAM menghasilkan beberapa kandidat. Pilih yang paling pas:",
        options=list(range(len(candidate_scores))),
        format_func=lambda i: f"Kandidat {i + 1} · skor {candidate_scores[i]:.3f}",
        horizontal=True,
        key="selected_candidate",
    )

    current_mask = st.session_state.candidates[st.session_state.selected_candidate]

    st.caption(
        "Skor tinggi tidak selalu berarti paling benar. "
        "Bandingkan dengan overlay di bawah."
    )

saved_mask = st.session_state.saved_mask

if current_mask is None and saved_mask is None:
    result_mask = None
elif saved_mask is None:
    result_mask = current_mask
elif current_mask is None:
    result_mask = saved_mask
else:
    result_mask = np.logical_or(saved_mask, current_mask)

if result_mask is not None:
    st.markdown(
        '<div class="section-title">5. Hasil Segmentasi</div>',
        unsafe_allow_html=True,
    )

    layers = []
    if saved_mask is not None:
        layers.append((saved_mask, GREEN))
    if current_mask is not None:
        layers.append((current_mask, AMBER))

    display_overlay = create_preview(
        create_overlay(original_image, layers, overlay_alpha),
        MAX_RESULT_WIDTH,
    )

    result_col1, result_col2 = st.columns(2)
    with result_col1:
        st.markdown("**Citra Asli**")
        st.image(create_preview(original_image, MAX_RESULT_WIDTH), **IMG)
    with result_col2:
        st.markdown("**Hasil Segmentasi**")
        st.image(display_overlay, **IMG)

    st.caption(
        "Hijau = segmen yang sudah disimpan · Kuning = segmen aktif "
        "(belum disimpan). Luas dihitung dari gabungan keduanya."
    )

    save_col1, save_col2 = st.columns(2)

    with save_col1:
        if st.button(
            "➕ Simpan Segmen Aktif ke Hasil Akhir",
            disabled=current_mask is None,
            **BTN,
        ):
            if saved_mask is None:
                st.session_state.saved_mask = current_mask.copy()
            else:
                st.session_state.saved_mask = np.logical_or(saved_mask, current_mask)
            st.session_state.saved_count += 1
            st.session_state.export = None
            reset_segmentation()
            st.rerun()

    with save_col2:
        if st.button(
            "🧹 Hapus Semua Segmen Tersimpan",
            disabled=saved_mask is None,
            **BTN,
        ):
            st.session_state.saved_mask = None
            st.session_state.saved_count = 0
            st.session_state.export = None
            st.rerun()

    if st.session_state.saved_count:
        st.caption(f"Segmen tersimpan: {st.session_state.saved_count}")

    # -----------------------------------------------------
    # ESTIMASI LUAS
    # -----------------------------------------------------

    pixel_count = int(np.asarray(result_mask).sum())
    coverage_percent = pixel_count / (image_width * image_height) * 100

    st.markdown(
        '<div class="section-title">6. Estimasi Luas Mangrove</div>',
        unsafe_allow_html=True,
    )

    area_m2 = area_ha = None

    if gsd is not None:
        area_m2 = pixel_count * (gsd ** 2)
        area_ha = area_m2 / 10_000

        metric1, metric2, metric3, metric4 = st.columns(4)
        cards = [
            (metric1, "Jumlah Piksel Mangrove", f"{pixel_count:,}"),
            (metric2, "Estimasi Luas (m²)", f"{area_m2:,.2f}"),
            (metric3, "Estimasi Luas (ha)", f"{area_ha:,.4f}"),
            (metric4, "Porsi dari Citra", f"{coverage_percent:.2f}%"),
        ]
        for column, label, value in cards:
            with column:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.caption(
            "Rumus: Luas = jumlah piksel mangrove × GSD². Perhitungan "
            "mengasumsikan ukuran piksel seragam dan GSD dalam meter. "
            "Pada screenshot peta Web Mercator, piksel di lintang tinggi "
            "tidak sepenuhnya seragam terhadap jarak nyata."
        )
    else:
        st.warning("Isi GSD pada langkah 2 untuk menghitung luas.")

    if current_mask is not None and st.session_state.scores is not None:
        st.markdown(
            "**Predicted score MobileSAM (kandidat aktif):** "
            f"`{st.session_state.scores[st.session_state.selected_candidate]:.4f}`"
        )
        st.warning(
            "Predicted score dari model bukan nilai akurasi evaluasi. "
            "IoU dan Dice harus dihitung terhadap ground truth."
        )

    # -----------------------------------------------------
    # EVALUASI GROUND TRUTH
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">7. Evaluasi IoU dan Dice</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Unggah mask ground truth (putih/nilai > 0 = mangrove) yang "
        "sejajar secara spasial dengan citra."
    )

    auto_resize_gt = st.checkbox(
        "Ubah ukuran ground truth otomatis jika dimensinya berbeda",
        value=False,
        help="Memakai nearest-neighbor. Hanya benar jika ground truth "
        "mencakup area yang persis sama dengan citra.",
    )

    ground_truth_file = st.file_uploader(
        "Upload Ground Truth Mask",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key=f"ground_truth_{current_hash}",
    )

    iou_value = None
    dice_value = None

    if ground_truth_file is not None:
        try:
            ground_truth = read_ground_truth(
                ground_truth_file,
                target_shape=result_mask.shape,
                auto_resize=auto_resize_gt,
            )

            if ground_truth.shape != result_mask.shape:
                st.error(
                    "Ukuran ground truth tidak sama dengan hasil prediksi "
                    f"({ground_truth.shape[1]}×{ground_truth.shape[0]} vs "
                    f"{result_mask.shape[1]}×{result_mask.shape[0]}). "
                    "Samakan dimensi atau centang opsi ubah ukuran otomatis."
                )
            else:
                iou_value, dice_value = calculate_iou_dice(result_mask, ground_truth)

                eval_col1, eval_col2 = st.columns(2)
                with eval_col1:
                    st.metric("Intersection over Union (IoU)", f"{iou_value:.4f}")
                with eval_col2:
                    st.metric("Dice Coefficient", f"{dice_value:.4f}")

                st.markdown("**Perbandingan Mask**")
                compare_col1, compare_col2 = st.columns(2)

                with compare_col1:
                    st.caption("Ground Truth")
                    st.image(
                        create_preview(
                            Image.fromarray(ground_truth.astype(np.uint8) * 255),
                            MAX_RESULT_WIDTH,
                        ),
                        **IMG,
                    )
                with compare_col2:
                    st.caption("Prediksi MobileSAM")
                    st.image(
                        create_preview(
                            Image.fromarray(result_mask.astype(np.uint8) * 255),
                            MAX_RESULT_WIDTH,
                        ),
                        **IMG,
                    )

        except Exception as error:
            st.error(f"Gagal membaca ground truth: {error}")

    # -----------------------------------------------------
    # EKSPOR HASIL
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">8. Unduh Hasil</div>',
        unsafe_allow_html=True,
    )

    signature = (
        f"{current_hash}-{pixel_count}-"
        f"{round(gsd, 6) if gsd else 'na'}-{iou_value}"
    )

    if st.button("📦 Siapkan File Unduhan", **BTN):
        with st.spinner("Menyiapkan file..."):
            export_overlay = create_overlay(
                original_image,
                [(result_mask, GREEN)],
                overlay_alpha,
            )

            geotiff_bytes = None
            if geo_info is not None:
                try:
                    geotiff_bytes = mask_to_geotiff_bytes(result_mask, geo_info)
                except Exception:
                    geotiff_bytes = None

            report_row = {
                "Nama Citra": uploaded_image.name,
                "Model": MODEL_NAME,
                "Cara Penentuan GSD": gsd_method_label,
                "GSD (meter/piksel)": gsd,
                "Jumlah Piksel Mangrove": pixel_count,
                "Porsi dari Citra (%)": round(coverage_percent, 4),
                "Luas (m2)": area_m2,
                "Luas (hektare)": area_ha,
                "Jumlah Segmen Tersimpan": st.session_state.saved_count,
                "IoU": iou_value,
                "Dice": dice_value,
            }

            st.session_state.export = {
                "sig": signature,
                "mask": mask_to_bytes(result_mask),
                "overlay": image_to_bytes(export_overlay),
                "csv": create_csv_report(report_row),
                "geotiff": geotiff_bytes,
            }

    export = st.session_state.export

    if export is not None and export["sig"] == signature:
        columns = st.columns(4 if export["geotiff"] else 3)

        with columns[0]:
            st.download_button(
                "⬇️ Unduh Mask (PNG)",
                data=export["mask"],
                file_name="mask_segmentasi_mangrove.png",
                mime="image/png",
                **BTN,
            )
        with columns[1]:
            st.download_button(
                "⬇️ Unduh Overlay",
                data=export["overlay"],
                file_name="overlay_mangrove.png",
                mime="image/png",
                **BTN,
            )
        with columns[2]:
            st.download_button(
                "⬇️ Unduh Laporan CSV",
                data=export["csv"],
                file_name="laporan_segmentasi_mangrove.csv",
                mime="text/csv",
                **BTN,
            )
        if export["geotiff"]:
            with columns[3]:
                st.download_button(
                    "⬇️ Mask GeoTIFF (GIS)",
                    data=export["geotiff"],
                    file_name="mask_mangrove_georef.tif",
                    mime="image/tiff",
                    **BTN,
                )
    elif export is not None:
        st.info("Hasil berubah sejak file terakhir disiapkan. Klik “Siapkan File Unduhan” lagi.")


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#4a5c53; font-size:12px;">
        Mangrove Mapping Dashboard · MobileSAM · Segmentasi Berbasis Prompt
    </div>
    """,
    unsafe_allow_html=True,
)
