
import hashlib
import io
import os
import threading
import time
import urllib.request
import warnings
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps
from mobile_sam import SamPredictor, sam_model_registry
from streamlit_image_coordinates import streamlit_image_coordinates

try:
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.io import MemoryFile
    from rasterio.warp import transform as warp_transform
except ImportError:
    rasterio = None


# ============================================================
# KONFIGURASI MOBILE SAM
# ============================================================

MODEL_TYPE = "vit_t"
MODEL_LABEL = "MobileSAM (TinyViT)"

CKPT_NAME = "mobile_sam.pt"
CKPT_URL = (
    "https://github.com/ChaoningZhang/MobileSAM/"
    "raw/master/weights/mobile_sam.pt"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(APP_DIR, "models")
CKPT_PATH = os.path.join(CKPT_DIR, CKPT_NAME)

MAX_PIXELS = 10_000_000
CANVAS_MAX_WIDTH = 1400

MASK_COLOR = (255, 196, 0)
POS_COLOR = (22, 200, 80)
NEG_COLOR = (230, 45, 45)

MODE_POS = "🟢 Positif (mangrove)"
MODE_NEG = "🔴 Negatif (bukan mangrove)"

Image.MAX_IMAGE_PIXELS = MAX_PIXELS * 2


# ============================================================
# TEMA DAN TAMPILAN
# ============================================================

def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --forest:#0F3D2E;
            --mangrove:#1F6F4A;
            --leaf:#3E9B6A;
            --cream:#F6F1E3;
            --ink:#17271F;
            --line:#DCE5DE;
        }

        html, body, .stApp, .stApp p, .stApp label,
        .stApp li, .stApp h1, .stApp h2, .stApp h3,
        .stApp button, .stApp input {
            font-family:'Plus Jakarta Sans','Segoe UI',sans-serif;
        }

        .stApp {
            background:#FBFAF5;
            color:var(--ink);
        }

        .block-container {
            padding-top:2.2rem;
            padding-bottom:3rem;
            max-width:1280px;
        }

        section[data-testid="stSidebar"] {
            background:var(--cream);
            border-right:1px solid #E6DFC8;
        }

        .hero {
            background:linear-gradient(120deg,#0F3D2E 0%,#1F6F4A 70%,#3E9B6A 100%);
            border-radius:18px;
            padding:26px 30px;
            margin-bottom:18px;
        }

        .hero h1 {
            color:white !important;
            font-size:2rem;
            font-weight:800;
            margin:0;
        }

        .hero .sub {
            color:#F6F1E3;
            font-weight:600;
            margin:5px 0 8px;
        }

        .hero .desc {
            color:#D5E8DD;
            font-size:.9rem;
            margin:0;
            max-width:760px;
        }

        .cards {
            display:grid;
            grid-template-columns:repeat(4,minmax(0,1fr));
            gap:14px;
            margin-bottom:18px;
        }

        .card {
            background:white;
            border:1px solid var(--line);
            border-radius:14px;
            padding:14px 16px;
            border-top:4px solid var(--mangrove);
            box-shadow:0 2px 8px rgba(15,61,46,.06);
        }

        .card .ico {font-size:1.15rem;}
        .card .lbl {
            color:#5C6F64;
            font-size:.78rem;
            font-weight:600;
            margin-top:4px;
        }

        .card .val {
            color:var(--forest);
            font-size:1.5rem;
            font-weight:800;
            line-height:1.35;
            overflow-wrap:anywhere;
        }

        .card .hint {
            color:#7C8B82;
            font-size:.72rem;
        }

        .legend {
            display:flex;
            flex-wrap:wrap;
            gap:16px;
            font-size:.82rem;
            margin:4px 0 8px;
        }

        .legend i {
            display:inline-block;
            width:12px;
            height:12px;
            border-radius:3px;
            margin-right:6px;
            vertical-align:-1px;
        }

        .area-box {
            background:var(--cream);
            border-left:5px solid var(--mangrove);
            border-radius:10px;
            padding:12px 16px;
            margin-bottom:10px;
        }

        .area-box b {
            color:var(--forest);
            font-size:1.35rem;
        }

        div[data-testid="stFileUploaderDropzone"] {
            background:#F1F7F2;
            border:2px dashed var(--leaf);
        }

        .stButton button[kind="primary"] {
            background:var(--mangrove);
            border-color:var(--mangrove);
            color:white;
            font-weight:700;
        }

        @media(max-width:900px) {
            .cards {grid-template-columns:repeat(2,minmax(0,1fr));}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    st.markdown(
        """
        <div class="hero">
            <h1>🌿 Mangrove Monitoring Dashboard</h1>
            <div class="sub">
                Segmentasi Tutupan Mangrove Menggunakan MobileSAM
            </div>
            <p class="desc">
                Unggah citra satelit atau foto udara, tandai titik mangrove
                dan bukan mangrove, kemudian hitung estimasi luas tutupan
                berdasarkan hasil segmentasi.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(icon, label, value, hint):
    return (
        f'<div class="card">'
        f'<div class="ico">{icon}</div>'
        f'<div class="lbl">{label}</div>'
        f'<div class="val">{value}</div>'
        f'<div class="hint">{hint}</div>'
        f'</div>'
    )


def render_cards(slot, pixels, gsd, n_pos, n_neg):
    area = (
        "–"
        if pixels is None or gsd is None
        else f"{pixels * gsd**2 / 10000:,.4f}"
    )

    slot.markdown(
        '<div class="cards">'
        + card("🗺️", "Luas mangrove", area, "hektare (ha)")
        + card(
            "🛰️",
            "Piksel mangrove",
            "–" if pixels is None else f"{pixels:,}",
            "piksel pada mask",
        )
        + card(
            "📐",
            "GSD citra",
            "–" if gsd is None else f"{gsd:.4f}",
            "meter per piksel",
        )
        + card(
            "📍",
            "Prompt positif / negatif",
            f"{n_pos} / {n_neg}",
            "jumlah titik",
        )
        + "</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# CHECKPOINT MOBILE SAM
# ============================================================

@st.cache_resource
def get_locks():
    return {
        "download": threading.Lock(),
        "inference": threading.Lock(),
    }


def download_checkpoint():
    os.makedirs(CKPT_DIR, exist_ok=True)

    part_path = CKPT_PATH + ".part"

    try:
        with urllib.request.urlopen(CKPT_URL, timeout=120) as response:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0

            progress = st.progress(0, text="Mengunduh MobileSAM...")

            with open(part_path, "wb") as file:
                while True:
                    block = response.read(1024 * 1024)

                    if not block:
                        break

                    file.write(block)
                    downloaded += len(block)

                    if total > 0:
                        percent = min(downloaded / total, 1.0)
                        progress.progress(
                            percent,
                            text=(
                                f"Mengunduh MobileSAM: "
                                f"{downloaded / 1_000_000:.1f} MB"
                            ),
                        )
                    else:
                        progress.progress(
                            0,
                            text=f"Terunduh {downloaded / 1_000_000:.1f} MB",
                        )

            progress.empty()

        if (
            not os.path.exists(part_path)
            or os.path.getsize(part_path) < 1_000_000
        ):
            raise RuntimeError(
                "Checkpoint MobileSAM tidak lengkap atau terlalu kecil."
            )

        os.replace(part_path, CKPT_PATH)

    except Exception:
        if os.path.exists(part_path):
            os.remove(part_path)
        raise


def ensure_checkpoint():
    os.makedirs(CKPT_DIR, exist_ok=True)

    with get_locks()["download"]:
        if os.path.exists(CKPT_PATH):
            if os.path.getsize(CKPT_PATH) < 1_000_000:
                os.remove(CKPT_PATH)

        if not os.path.exists(CKPT_PATH):
            with st.spinner("Mengunduh checkpoint MobileSAM..."):
                download_checkpoint()


# ============================================================
# MEMUAT MODEL DAN SEGMENTASI
# ============================================================

@st.cache_resource(show_spinner=False, max_entries=1)
def load_sam_model(ckpt_path, model_type):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sam = sam_model_registry[model_type](checkpoint=ckpt_path)
    sam.to(device=device)
    sam.eval()

    return sam, device


def run_segmentation(rgb, image_id, points, labels):
    sam, device = load_sam_model(CKPT_PATH, MODEL_TYPE)

    with get_locks()["inference"], torch.inference_mode():

        if st.session_state.get("embedded_id") != image_id:
            st.session_state.pop("predictor", None)

            predictor = SamPredictor(sam)
            predictor.set_image(rgb)

            st.session_state.predictor = predictor
            st.session_state.embedded_id = image_id

        masks, scores, _ = st.session_state.predictor.predict(
            point_coords=np.array(points, dtype=np.float32),
            point_labels=np.array(labels, dtype=np.int32),
            multimask_output=False,
        )

    return masks[0].astype(bool), float(scores[0]), device


# ============================================================
# PEMBACAAN CITRA
# ============================================================

def check_size(width, height):
    if width * height > MAX_PIXELS:
        raise ValueError(
            f"Ukuran citra {width} × {height} melebihi batas "
            f"{MAX_PIXELS / 1_000_000:.0f} megapiksel. "
            "Potong citra terlebih dahulu."
        )


def metres_per_degree(lat):
    phi = np.radians(lat)

    m_lon = (
        111412.84 * np.cos(phi)
        - 93.5 * np.cos(3 * phi)
    )

    m_lat = (
        111132.92
        - 559.82 * np.cos(2 * phi)
        + 1.175 * np.cos(4 * phi)
    )

    return m_lon, m_lat


def gsd_from_georef(crs, transform, width, height):
    determinant = abs(
        transform.a * transform.e
        - transform.b * transform.d
    )

    cx, cy = transform * (width / 2, height / 2)

    if crs.is_geographic:
        m_lon, m_lat = metres_per_degree(cy)
        gsd = np.sqrt(determinant * m_lon * m_lat)

        return float(gsd), (
            "GSD diperkirakan dari CRS geografis. "
            "Untuk hasil lebih teliti, gunakan proyeksi UTM."
        )

    if crs.is_projected:
        unit_m = crs.linear_units_factor[1]
        gsd = np.sqrt(determinant) * unit_m

        if crs.to_epsg() == 3857:
            lat = warp_transform(
                crs, "EPSG:4326", [cx], [cy]
            )[1][0]

            gsd *= np.cos(np.radians(lat))

            return float(gsd), (
                "GSD Web Mercator dikoreksi terhadap lintang. "
                "Disarankan menggunakan proyeksi UTM."
            )

        return float(gsd), (
            "GSD dibaca dari ukuran piksel raster."
        )

    return None, "CRS tidak dikenali. Isi GSD secara manual."


@st.cache_data(show_spinner=False, max_entries=1)
def tiff_band_info(data):
    with MemoryFile(data) as mem, mem.open() as ds:
        interp = list(ds.colorinterp)

        wanted = (
            ColorInterp.red,
            ColorInterp.green,
            ColorInterp.blue,
        )

        known = all(c in interp for c in wanted)

        if known:
            default = tuple(interp.index(c) + 1 for c in wanted)
        else:
            default = (1, 2, 3)

        return ds.count, default, known


@st.cache_data(show_spinner="Membaca citra...", max_entries=1)
def read_image(data, is_tiff, bands):
    if not is_tiff:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)

        check_size(*img.size)

        rgb = np.array(img.convert("RGB"))

        return {
            "rgb": rgb,
            "crs": None,
            "transform": None,
            "gsd": None,
            "note": None,
            "nodata": None,
            "stretched": False,
        }

    if rasterio is None:
        raise RuntimeError(
            "Rasterio belum terpasang. GeoTIFF tidak dapat dibaca."
        )

    with MemoryFile(data) as mem, mem.open() as ds:
        check_size(ds.width, ds.height)

        array = ds.read(list(bands))
        valid = ds.dataset_mask() > 0

        stretched = array.dtype != np.uint8

        if stretched:
            output = np.zeros(array.shape, dtype=np.uint8)

            for i in range(3):
                band = array[i].astype(np.float32)
                usable = band[valid & np.isfinite(band)]

                if usable.size:
                    low, high = np.percentile(
                        usable, (2, 98)
                    )

                    scaled = (
                        (np.nan_to_num(band) - low)
                        / max(high - low, 1e-6)
                        * 255
                    )

                    output[i] = np.clip(
                        scaled, 0, 255
                    ).astype(np.uint8)

            array = output

        rgb = np.ascontiguousarray(
            np.moveaxis(array, 0, -1)
        )

        rgb[~valid] = 0

        crs = ds.crs
        transform = ds.transform
        gsd = None
        note = None

        if crs and not transform.is_identity:
            gsd, note = gsd_from_georef(
                crs, transform, ds.width, ds.height
            )
        else:
            note = (
                "GeoTIFF tidak memiliki CRS/geotransform lengkap."
            )

        return {
            "rgb": rgb,
            "crs": crs.to_string() if crs else None,
            "transform": (
                tuple(transform)[:6]
                if crs and not transform.is_identity
                else None
            ),
            "gsd": gsd,
            "note": note,
            "nodata": None if valid.all() else ~valid,
            "stretched": stretched,
        }


# ============================================================
# VISUALISASI DAN EKSPOR
# ============================================================

def make_canvas(rgb, points, labels):
    img = Image.fromarray(rgb)

    scale = min(1.0, CANVAS_MAX_WIDTH / img.width)

    if scale < 1:
        img = img.resize(
            (
                CANVAS_MAX_WIDTH,
                max(1, round(img.height * scale)),
            ),
            Image.Resampling.LANCZOS,
        )
    else:
        img = img.copy()

    draw = ImageDraw.Draw(img)

    radius = max(6, img.width // 110)
    width = max(2, radius // 4)

    for (x, y), label in zip(points, labels):
        cx, cy = x * scale, y * scale

        color = POS_COLOR if label else NEG_COLOR

        draw.ellipse(
            [
                cx - radius,
                cy - radius,
                cx + radius,
                cy + radius,
            ],
            fill=color,
            outline="white",
            width=width,
        )

        draw.line(
            [
                cx - radius / 2,
                cy,
                cx + radius / 2,
                cy,
            ],
            fill="white",
            width=width,
        )

        if label:
            draw.line(
                [
                    cx,
                    cy - radius / 2,
                    cx,
                    cy + radius / 2,
                ],
                fill="white",
                width=width,
            )

    return img


def make_overlay(rgb, mask, alpha=0.45):
    output = rgb.copy()

    output[mask] = (
        rgb[mask] * (1 - alpha)
        + np.array(MASK_COLOR) * alpha
    ).astype(np.uint8)

    return output


def png_bytes(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def geotiff_mask_bytes(mask, crs, transform):
    if rasterio is None:
        raise RuntimeError("Rasterio tidak tersedia.")

    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            height=mask.shape[0],
            width=mask.shape[1],
            count=1,
            dtype="uint8",
            crs=crs,
            transform=rasterio.Affine(*transform),
            compress="deflate",
        ) as dst:
            dst.write(mask.astype(np.uint8), 1)

        return mem.read()


# ============================================================
# EVALUASI IoU DAN DICE
# ============================================================

def evaluate_mask(prediction, ground_truth):
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction, ground_truth
    ).sum()

    union = np.logical_or(
        prediction, ground_truth
    ).sum()

    total = prediction.sum() + ground_truth.sum()

    iou = (
        float(intersection / union)
        if union > 0
        else 1.0
    )

    dice = (
        float(2 * intersection / total)
        if total > 0
        else 1.0
    )

    return iou, dice


def read_ground_truth(uploaded, expected_shape):
    if uploaded is None:
        return None

    image = Image.open(uploaded).convert("L")
    array = np.array(image)

    if array.shape != expected_shape:
        raise ValueError(
            "Ukuran ground truth harus sama dengan ukuran citra "
            f"({expected_shape[1]} × {expected_shape[0]} piksel)."
        )

    return array > 0


# ============================================================
# STATE DAN PROMPT
# ============================================================

def reset_prompts():
    st.session_state.points = []
    st.session_state.labels = []
    st.session_state.result = None
    st.session_state.last_click = None
    st.session_state.canvas_nonce += 1


def undo_prompt():
    st.session_state.points = st.session_state.points[:-1]
    st.session_state.labels = st.session_state.labels[:-1]
    st.session_state.result = None


def switch_image(image_id):
    if st.session_state.get("image_id") != image_id:
        st.session_state.image_id = image_id

        reset_prompts()

        st.session_state.pop("predictor", None)
        st.session_state.pop("embedded_id", None)

        st.session_state.calib_gsd = None


# ============================================================
# UPLOAD CITRA
# ============================================================

def input_section():
    with st.container(border=True):
        st.subheader("🛰️ 1 · Unggah citra")

        types = ["png", "jpg", "jpeg"]

        if rasterio:
            types += ["tif", "tiff"]

        uploaded = st.file_uploader(
            "Citra RGB (PNG, JPG, JPEG) atau GeoTIFF",
            type=types,
        )

        if uploaded is None:
            switch_image(None)

            st.caption(
                "Belum ada citra. GeoTIFF direkomendasikan "
                "karena dapat menyimpan informasi spasial."
            )

            return None

        data = uploaded.getvalue()

        is_tiff = uploaded.name.lower().endswith(
            (".tif", ".tiff")
        )

        bands = None

        try:
            if is_tiff:
                count, default, known = tiff_band_info(data)

                if count < 3:
                    st.error(
                        "GeoTIFF harus memiliki minimal 3 band RGB."
                    )
                    return None

                bands = default

                if count > 3:
                    columns = st.columns(3)

                    bands = tuple(
                        columns[i].selectbox(
                            f"Band {name}",
                            range(1, count + 1),
                            index=default[i] - 1,
                            key=f"band_{name}_{uploaded.file_id}",
                        )
                        for i, name in enumerate(
                            ("Merah", "Hijau", "Biru")
                        )
                    )

                    if not known:
                        st.warning(
                            "Urutan band tidak tercantum dalam "
                            "metadata. Pastikan pilihan RGB benar."
                        )

            info = read_image(data, is_tiff, bands)

        except Exception as err:
            st.error(f"Citra tidak dapat dibaca: {err}")
            return None

        image_id = (
            f"{hashlib.sha1(data).hexdigest()[:16]}-{bands}"
        )

        switch_image(image_id)

        height, width = info["rgb"].shape[:2]

        st.caption(
            f"**{uploaded.name}** · {width} × {height} piksel"
            + (f" · {info['crs']}" if info["crs"] else "")
        )

        if info["stretched"]:
            st.info(
                "Data bukan 8-bit. Citra dikonversi menggunakan "
                "stretch persentil 2–98 sebelum diproses."
            )

        return info, uploaded.name, image_id


# ============================================================
# SIDEBAR
# ============================================================

def sidebar(loaded):
    with st.sidebar:
        st.header("📐 Pengaturan")

        meta_gsd = (
            loaded[0]["gsd"]
            if loaded is not None
            else None
        )

        key = f"gsd_{loaded[2] if loaded else 'none'}"

        if key not in st.session_state:
            st.session_state[key] = (
                float(meta_gsd) if meta_gsd else None
            )

        gsd = st.number_input(
            "GSD (meter per piksel)",
            min_value=0.001,
            max_value=1000.0,
            step=0.001,
            format="%.4f",
            value=None,
            placeholder="Isi sesuai citra",
            key=key,
        )

        source = "-"

        if gsd is not None:
            if meta_gsd and abs(gsd - meta_gsd) < 1e-4:
                source = "metadata GeoTIFF"
            else:
                source = "input manual"

        if loaded and loaded[0]["note"]:
            st.caption("ℹ️ " + loaded[0]["note"])

        elif loaded:
            st.caption(
                "PNG/JPG tidak membawa informasi spasial "
                "yang dapat digunakan untuk menentukan GSD."
            )

        st.warning(
            "Hasil luas bergantung pada kebenaran GSD. "
            "Pastikan nilai GSD berasal dari sumber citra "
            "atau metadata yang dapat dipertanggungjawabkan."
        )

        alpha = st.slider(
            "Ketebalan overlay",
            0.1,
            0.9,
            0.45,
            0.05,
        )

        st.divider()

        st.header("🌿 Informasi model")

        device = (
            "GPU (CUDA)"
            if torch.cuda.is_available()
            else "CPU"
        )

        st.markdown(
            f"**Model:** {MODEL_LABEL}  \n"
            f"**Arsitektur:** TinyViT  \n"
            f"**Perangkat:** {device}  \n"
            "**Checkpoint:** sekitar 40 MB"
        )

        st.caption(
            "MobileSAM menggunakan prompt untuk menghasilkan "
            "mask segmentasi. Evaluasi akurasi memerlukan "
            "ground truth."
        )

    return gsd, source, alpha


# ============================================================
# PROMPT DAN SEGMENTASI
# ============================================================

def prompt_section(info, image_id, ckpt_ready):
    with st.container(border=True):
        st.subheader("📍 2 · Tentukan titik prompt")

        rgb = info["rgb"]
        height, width = rgb.shape[:2]

        canvas_col, control_col = st.columns(
            [2.3, 1],
            gap="large",
        )

        with control_col:
            mode = st.radio(
                "Mode titik",
                (MODE_POS, MODE_NEG),
            )

            st.markdown(
                """
                **Petunjuk penggunaan**

                - **Positif:** klik area mangrove.
                - **Negatif:** klik air, tambak, lahan terbuka,
                  bangunan, atau vegetasi bukan mangrove.
                - Mulai dengan beberapa titik, lalu tambahkan
                  titik jika hasil segmentasi belum sesuai.
                """
            )

            left, right = st.columns(2)

            left.button(
                "↩️ Batal",
                on_click=undo_prompt,
                width="stretch",
                disabled=not st.session_state.points,
            )

            right.button(
                "🗑️ Reset",
                on_click=reset_prompts,
                width="stretch",
                disabled=not st.session_state.points,
            )

            n_pos = sum(st.session_state.labels)

            run = st.button(
                "🔍 Jalankan segmentasi",
                type="primary",
                width="stretch",
                disabled=not (n_pos and ckpt_ready),
            )

            if not n_pos:
                st.caption(
                    "Tambahkan minimal satu titik positif."
                )

        with canvas_col:
            value = streamlit_image_coordinates(
                make_canvas(
                    rgb,
                    st.session_state.points,
                    st.session_state.labels,
                ),
                key=(
                    f"canvas_{image_id}_"
                    f"{st.session_state.canvas_nonce}"
                ),
                width="stretch",
                image_format="JPEG",
                jpeg_quality=92,
                cursor="crosshair",
            )

        if (
            value
            and value["unix_time"]
            != st.session_state.last_click
            and value["width"]
        ):
            st.session_state.last_click = value["unix_time"]

            x = min(
                width - 1,
                max(
                    0,
                    int(value["x"] * width / value["width"]),
                ),
            )

            y = min(
                height - 1,
                max(
                    0,
                    int(value["y"] * height / value["height"]),
                ),
            )

            st.session_state.points.append((x, y))

            st.session_state.labels.append(
                1 if mode == MODE_POS else 0
            )

            st.session_state.result = None

            st.rerun()

        if run:
            try:
                with st.spinner(
                    "MobileSAM sedang melakukan segmentasi..."
                ):
                    start = time.perf_counter()

                    mask, score, device = run_segmentation(
                        rgb,
                        image_id,
                        st.session_state.points,
                        st.session_state.labels,
                    )

                    st.session_state.result = {
                        "mask": mask,
                        "score": score,
                        "device": device,
                        "seconds": (
                            time.perf_counter() - start
                        ),
                    }

            except Exception as err:
                st.session_state.pop("predictor", None)
                st.session_state.pop("embedded_id", None)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                st.error(f"Segmentasi gagal: {err}")


# ============================================================
# HASIL SEGMENTASI DAN EVALUASI
# ============================================================

def result_section(
    info,
    filename,
    result,
    gsd,
    gsd_source,
    alpha,
):
    rgb = info["rgb"]
    mask = result["mask"]

    pixels = int(mask.sum())

    area_m2 = (
        None
        if gsd is None
        else pixels * gsd**2
    )

    overlay = make_overlay(rgb, mask, alpha)

    nodata_pixels = (
        0
        if info["nodata"] is None
        else int((mask & info["nodata"]).sum())
    )

    with st.container(border=True):
        st.subheader("🗺️ 3 · Hasil segmentasi")

        st.markdown(
            '<div class="legend">'
            f'<span><i style="background:rgb{MASK_COLOR}"></i>'
            'Area tersegmentasi</span>'
            f'<span><i style="background:rgb{POS_COLOR}"></i>'
            'Titik positif</span>'
            f'<span><i style="background:rgb{NEG_COLOR}"></i>'
            'Titik negatif</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        left, right = st.columns(2)

        left.image(
            rgb,
            caption="Citra asli",
            width="stretch",
        )

        right.image(
            overlay,
            caption="Overlay hasil segmentasi",
            width="stretch",
        )

        if area_m2 is None:
            st.info(
                "Isi GSD di sidebar untuk menghitung luas."
            )
        else:
            st.markdown(
                f'<div class="area-box">'
                f'Estimasi luas: <b>{area_m2 / 10000:,.4f} ha</b> '
                f'({area_m2:,.2f} m²)<br>'
                f'<small>{pixels:,} piksel × '
                f'({gsd:.4f} m)² · GSD dari {gsd_source}'
                f'</small></div>',
                unsafe_allow_html=True,
            )

        if nodata_pixels:
            st.warning(
                f"{nodata_pixels:,} piksel mask berada pada area "
                "NoData. Periksa kembali hasil segmentasi."
            )

    # --------------------------------------------------------
    # EVALUASI GROUND TRUTH
    # --------------------------------------------------------

    with st.container(border=True):
        st.subheader("📊 4 · Evaluasi IoU dan Dice")

        st.write(
            "Unggah mask ground truth dengan ukuran yang sama "
            "dengan citra asli. Area mangrove pada ground truth "
            "harus berwarna putih atau bernilai lebih dari 0."
        )

        gt_file = st.file_uploader(
            "Unggah mask ground truth (PNG/JPG)",
            type=["png", "jpg", "jpeg"],
            key=f"ground_truth_{st.session_state.image_id}",
        )

        iou = None
        dice = None

        if gt_file is not None:
            try:
                ground_truth = read_ground_truth(
                    gt_file,
                    mask.shape,
                )

                iou, dice = evaluate_mask(
                    mask,
                    ground_truth,
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Intersection over Union (IoU)",
                    f"{iou:.4f}",
                )

                col2.metric(
                    "Dice Coefficient",
                    f"{dice:.4f}",
                )

                st.caption(
                    "IoU dan Dice dihitung dengan membandingkan "
                    "mask prediksi MobileSAM terhadap mask "
                    "ground truth yang diunggah."
                )

            except Exception as err:
                st.error(
                    f"Ground truth tidak dapat dievaluasi: {err}"
                )

        else:
            st.info(
                "IoU dan Dice belum dapat dihitung karena "
                "ground truth belum diunggah."
            )

    # --------------------------------------------------------
    # LAPORAN DAN UNDUHAN
    # --------------------------------------------------------

    with st.container(border=True):
        st.subheader("📥 5 · Ringkasan dan unduhan")

        points = st.session_state.points
        labels = st.session_state.labels

        stem = os.path.splitext(filename)[0]

        now = datetime.now(
            timezone(timedelta(hours=8))
        ).strftime("%Y-%m-%d %H:%M:%S WITA")

        report = {
            "waktu": now,
            "nama_file": filename,
            "lebar_px": rgb.shape[1],
            "tinggi_px": rgb.shape[0],
            "model": MODEL_LABEL,
            "arsitektur": "TinyViT",
            "perangkat": result["device"],
            "waktu_proses_detik": round(
                result["seconds"], 2
            ),
            "titik_positif": sum(labels),
            "titik_negatif": len(labels) - sum(labels),
            "piksel_mangrove": pixels,
            "gsd_m_per_piksel": gsd,
            "sumber_gsd": gsd_source,
            "luas_m2": (
                None
                if area_m2 is None
                else round(area_m2, 4)
            ),
            "luas_ha": (
                None
                if area_m2 is None
                else round(area_m2 / 10000, 6)
            ),
            "IoU": iou,
            "Dice": dice,
            "predicted_iou_mobile_sam_bukan_akurasi": round(
                result["score"], 4
            ),
            "crs": info["crs"] or "tidak tersedia",
        }

        shown = pd.DataFrame(
            [
                (key, "-" if value is None else str(value))
                for key, value in report.items()
            ],
            columns=["Parameter", "Nilai"],
        )

        st.dataframe(
            shown,
            hide_index=True,
            width="stretch",
        )

        cols = st.columns(
            4 if info["transform"] else 3
        )

        cols[0].download_button(
            "⬇️ Mask PNG",
            png_bytes(mask.astype(np.uint8) * 255),
            f"{stem}_mask.png",
            "image/png",
            width="stretch",
        )

        cols[1].download_button(
            "⬇️ Overlay PNG",
            png_bytes(overlay),
            f"{stem}_overlay.png",
            "image/png",
            width="stretch",
        )

        cols[2].download_button(
            "⬇️ Laporan CSV",
            pd.DataFrame([report]).to_csv(
                index=False
            ).encode("utf-8-sig"),
            f"{stem}_laporan.csv",
            "text/csv",
            width="stretch",
        )

        if info["transform"] and rasterio:
            cols[3].download_button(
                "⬇️ Mask GeoTIFF",
                geotiff_mask_bytes(
                    mask,
                    info["crs"],
                    info["transform"],
                ),
                f"{stem}_mask.tif",
                "image/tiff",
                width="stretch",
            )


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main():
    st.set_page_config(
        page_title="Mangrove Monitoring Dashboard",
        page_icon="🌿",
        layout="wide",
    )

    inject_css()
    render_header()

    # Inisialisasi session state
    defaults = {
        "points": [],
        "labels": [],
        "result": None,
        "last_click": None,
        "canvas_nonce": 0,
        "calib_gsd": None,
        "ckpt_error": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    cards = st.empty()

    render_cards(
        cards,
        None,
        None,
        0,
        0,
    )

    # Memastikan checkpoint tersedia
    if st.session_state.ckpt_error is None:
        try:
            ensure_checkpoint()
        except Exception as err:
            st.session_state.ckpt_error = str(err)

    error = st.session_state.ckpt_error
    ckpt_ready = error is None

    if error:
        st.error(
            f"MobileSAM belum siap: {error}\n\n"
            "Periksa koneksi internet dan coba kembali."
        )

        if st.button("🔄 Coba unduh kembali"):
            st.session_state.ckpt_error = None
            st.rerun()

    loaded = input_section()

    gsd, gsd_source, alpha = sidebar(loaded)

    if loaded:
        info, filename, image_id = loaded

        prompt_section(
            info,
            image_id,
            ckpt_ready,
        )

        if st.session_state.result is not None:
            result_section(
                info,
                filename,
                st.session_state.result,
                gsd,
                gsd_source,
                alpha,
            )

    result = st.session_state.result

    n_pos = sum(st.session_state.labels)

    render_cards(
        cards,
        (
            None
            if result is None
            else int(result["mask"].sum())
        ),
        gsd,
        n_pos,
        len(st.session_state.labels) - n_pos,
    )


if __name__ == "__main__":
    main()
