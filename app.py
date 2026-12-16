
import os
import io
import csv
import time
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from PIL import Image, ImageDraw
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

MAX_PREVIEW_WIDTH = 900


# =========================================================
# TAMPILAN
# =========================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f5f8f6;
    }

    [data-testid="stHeader"] {
        background-color: rgba(245, 248, 246, 0.95);
    }

    .main-title {
        font-size: 30px;
        font-weight: 750;
        color: #164b38;
        margin-bottom: 2px;
    }

    .subtitle {
        color: #64756d;
        font-size: 14px;
        margin-bottom: 22px;
    }

    .section-title {
        color: #164b38;
        font-size: 19px;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 8px;
    }

    .metric-card {
        background: white;
        border: 1px solid #e3ebe6;
        border-radius: 13px;
        padding: 17px;
        min-height: 100px;
    }

    .metric-label {
        color: #718078;
        font-size: 13px;
        margin-bottom: 7px;
    }

    .metric-value {
        color: #164b38;
        font-size: 25px;
        font-weight: 750;
    }

    .info-card {
        background: #eaf3ee;
        border-left: 4px solid #398363;
        border-radius: 8px;
        padding: 12px 15px;
        color: #315b47;
        font-size: 13px;
        margin-bottom: 15px;
    }

    div.stButton > button {
        border-radius: 9px;
        font-weight: 600;
        min-height: 40px;
    }

    div[data-testid="stFileUploader"] {
        background: white;
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# FUNGSI CHECKPOINT
# =========================================================

def download_checkpoint():
    """Mengunduh bobot MobileSAM secara otomatis."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if CHECKPOINT_PATH.exists():
        if CHECKPOINT_PATH.stat().st_size > 1_000_000:
            return

        CHECKPOINT_PATH.unlink()

    temporary_path = MODEL_DIR / f"{CHECKPOINT_NAME}.part"

    try:
        request = urllib.request.Request(
            CHECKPOINT_URL,
            headers={"User-Agent": "Mozilla/5.0"},
        )

        with urllib.request.urlopen(request, timeout=180) as response:
            total_size = response.headers.get("Content-Length")
            total_size = int(total_size) if total_size else None

            downloaded = 0
            chunk_size = 1024 * 1024

            progress = st.progress(0)
            status = st.empty()

            with open(temporary_path, "wb") as file:
                while True:
                    chunk = response.read(chunk_size)

                    if not chunk:
                        break

                    file.write(chunk)
                    downloaded += len(chunk)

                    if total_size:
                        percent = min(downloaded / total_size, 1.0)
                        progress.progress(percent)

                    status.caption(
                        f"Mengunduh model: "
                        f"{downloaded / (1024 * 1024):.1f} MB"
                    )

            progress.empty()
            status.empty()

        if temporary_path.stat().st_size < 1_000_000:
            raise RuntimeError(
                "File model yang terunduh terlalu kecil. "
                "Periksa kembali sumber checkpoint."
            )

        os.replace(temporary_path, CHECKPOINT_PATH)

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise


# =========================================================
# MEMUAT MODEL
# =========================================================

@st.cache_resource(show_spinner=False, max_entries=1)
def load_sam_model(checkpoint_path, model_type):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = sam_model_registry[model_type](
        checkpoint=checkpoint_path
    )

    model.to(device=device)
    model.eval()

    return model, device


# =========================================================
# MEMBACA CITRA
# =========================================================

def image_to_rgb(uploaded_file):
    """
    Membaca PNG/JPG/JPEG dan GeoTIFF.
    Mengembalikan citra RGB dan GSD jika tersedia.
    """

    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()

    gsd = None
    crs_name = None

    if filename.endswith((".tif", ".tiff")):
        try:
            import rasterio

            with rasterio.io.MemoryFile(file_bytes) as memory_file:
                with memory_file.open() as dataset:

                    band_count = dataset.count

                    if band_count >= 3:
                        bands = dataset.read([1, 2, 3])
                    elif band_count == 2:
                        first = dataset.read(1)
                        second = dataset.read(2)
                        bands = np.stack(
                            [first, second, first],
                            axis=0,
                        )
                    else:
                        first = dataset.read(1)
                        bands = np.stack(
                            [first, first, first],
                            axis=0,
                        )

                    transform = dataset.transform

                    pixel_x = abs(transform.a)
                    pixel_y = abs(transform.e)

                    if pixel_x > 0 and pixel_y > 0:
                        gsd = (pixel_x + pixel_y) / 2

                    if dataset.crs:
                        crs_name = str(dataset.crs)

            bands = np.moveaxis(bands, 0, -1).astype(np.float32)

            rgb = np.zeros_like(bands, dtype=np.uint8)

            for channel in range(3):
                band = bands[:, :, channel]
                valid = np.isfinite(band)

                if not np.any(valid):
                    continue

                low, high = np.percentile(
                    band[valid],
                    [2, 98],
                )

                if high <= low:
                    high = low + 1

                normalized = np.clip(
                    (band - low) / (high - low),
                    0,
                    1,
                )

                rgb[:, :, channel] = (
                    normalized * 255
                ).astype(np.uint8)

            return Image.fromarray(rgb), gsd, crs_name

        except ImportError:
            raise RuntimeError(
                "Untuk membaca GeoTIFF, tambahkan rasterio "
                "ke requirements.txt."
            )

        except Exception as error:
            raise RuntimeError(
                f"Gagal membaca GeoTIFF: {error}"
            )

    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")

    return image, gsd, crs_name


def create_preview(image):
    """Membuat pratinjau agar ukuran gambar tidak terlalu besar."""

    width, height = image.size

    if width <= MAX_PREVIEW_WIDTH:
        return image.copy()

    new_height = int(
        height * MAX_PREVIEW_WIDTH / width
    )

    return image.resize(
        (MAX_PREVIEW_WIDTH, new_height),
        Image.Resampling.LANCZOS,
    )


# =========================================================
# FUNGSI PROMPT DAN SEGMENTASI
# =========================================================

def run_segmentation(model, image, points, labels):
    predictor = SamPredictor(model)

    image_array = np.array(image.convert("RGB"))
    predictor.set_image(image_array)

    point_array = np.array(
        points,
        dtype=np.float32,
    )

    label_array = np.array(
        labels,
        dtype=np.int32,
    )

    masks, scores, _ = predictor.predict(
        point_coords=point_array,
        point_labels=label_array,
        multimask_output=True,
    )

    best_index = int(np.argmax(scores))

    return (
        masks[best_index],
        float(scores[best_index]),
    )


def create_overlay(image, mask, alpha=0.45):
    """Menampilkan mask dengan warna hijau di atas citra asli."""

    base = image.convert("RGBA")

    mask_array = np.asarray(mask).astype(bool)

    color_layer = np.zeros(
        (mask_array.shape[0], mask_array.shape[1], 4),
        dtype=np.uint8,
    )

    color_layer[mask_array] = [
        35, 190, 105, int(255 * alpha)
    ]

    overlay = Image.alpha_composite(
        base,
        Image.fromarray(color_layer, mode="RGBA"),
    )

    return overlay.convert("RGB")


def create_prompt_preview(image, points, labels):
    """Menggambar titik prompt pada pratinjau citra."""

    preview = image.copy().convert("RGB")
    draw = ImageDraw.Draw(preview)

    for point, label in zip(points, labels):
        x, y = point

        radius = max(5, int(preview.width / 120))

        if label == 1:
            color = (30, 200, 90)
        else:
            color = (235, 65, 65)

        draw.ellipse(
            (
                x - radius,
                y - radius,
                x + radius,
                y + radius,
            ),
            fill=color,
            outline="white",
            width=2,
        )

    return preview


# =========================================================
# EVALUASI IoU DAN DICE
# =========================================================

def calculate_iou_dice(prediction, ground_truth):
    prediction = np.asarray(prediction).astype(bool)
    ground_truth = np.asarray(ground_truth).astype(bool)

    if prediction.shape != ground_truth.shape:
        raise ValueError(
            "Ukuran mask prediksi dan ground truth harus sama."
        )

    intersection = np.logical_and(
        prediction,
        ground_truth,
    ).sum()

    union = np.logical_or(
        prediction,
        ground_truth,
    ).sum()

    total = prediction.sum() + ground_truth.sum()

    iou = (
        intersection / union
        if union > 0
        else 1.0
    )

    dice = (
        (2 * intersection) / total
        if total > 0
        else 1.0
    )

    return float(iou), float(dice)


def read_ground_truth(uploaded_mask):
    """Membaca ground truth sebagai mask biner."""

    image = Image.open(uploaded_mask).convert("L")
    array = np.asarray(image)

    return array > 0


# =========================================================
# FUNGSI EKSPOR
# =========================================================

def image_to_bytes(image, image_format="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def mask_to_bytes(mask):
    mask_image = Image.fromarray(
        (np.asarray(mask).astype(np.uint8) * 255)
    )

    return image_to_bytes(mask_image)


def create_csv_report(
    image_name,
    gsd,
    pixel_count,
    area_m2,
    area_ha,
    iou=None,
    dice=None,
    model_score=None,
):
    report = pd.DataFrame(
        [
            {
                "Nama Citra": image_name,
                "Model": MODEL_NAME,
                "GSD (meter/piksel)": gsd,
                "Jumlah Piksel Mangrove": pixel_count,
                "Luas (m2)": area_m2,
                "Luas (hektare)": area_ha,
                "IoU": iou,
                "Dice": dice,
                "Predicted Score": model_score,
            }
        ]
    )

    return report.to_csv(index=False).encode("utf-8-sig")


# =========================================================
# SESSION STATE
# =========================================================

DEFAULT_STATE = {
    "points": [],
    "labels": [],
    "mask": None,
    "model_score": None,
    "image_hash": None,
    "image_name": None,
    "last_click": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_segmentation():
    st.session_state.points = []
    st.session_state.labels = []
    st.session_state.mask = None
    st.session_state.model_score = None
    st.session_state.last_click = None


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="main-title">
        🌿 Mangrove Mapping Dashboard
    </div>
    <div class="subtitle">
        Pemetaan tutupan mangrove menggunakan
        Segment Anything Model berbasis prompt.
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 🌱 Pengaturan")

    st.markdown("**Model segmentasi**")
    st.info(
        f"{MODEL_NAME}\n\n"
        "Model digunakan untuk segmentasi berbasis prompt."
    )

    st.markdown("---")

    st.markdown("**Panduan penggunaan**")
    st.markdown(
        """
        1. Unggah citra mangrove.
        2. Tentukan jenis prompt.
        3. Klik objek pada citra.
        4. Jalankan segmentasi.
        5. Periksa hasil dan luas.
        6. Unggah ground truth untuk evaluasi.
        """
    )

    st.markdown("---")

    st.caption(
        "IoU dan Dice dihitung dengan membandingkan "
        "mask prediksi terhadap ground truth."
    )


# =========================================================
# MEMUAT MODEL OTOMATIS
# =========================================================

if not CHECKPOINT_PATH.exists():
    with st.spinner(
        "Menyiapkan model MobileSAM untuk pertama kali..."
    ):
        try:
            download_checkpoint()
        except Exception as error:
            st.error(
                f"Gagal mengunduh model: {error}"
            )
            st.info(
                "Pastikan aplikasi memiliki akses internet "
                "dan URL checkpoint dapat diakses."
            )
            st.stop()

try:
    with st.spinner("Memuat model MobileSAM..."):
        sam_model, DEVICE = load_sam_model(
            str(CHECKPOINT_PATH),
            MODEL_TYPE,
        )

except Exception as error:
    st.error(
        f"Model gagal dimuat: {error}"
    )
    st.stop()


# =========================================================
# UPLOAD CITRA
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


# Membuat identitas citra untuk mendeteksi perubahan file.
current_hash = hashlib.md5(
    uploaded_image.getvalue()
).hexdigest()

if st.session_state.image_hash != current_hash:
    reset_segmentation()
    st.session_state.image_hash = current_hash
    st.session_state.image_name = uploaded_image.name

try:
    original_image, metadata_gsd, crs_name = image_to_rgb(
        uploaded_image
    )

except Exception as error:
    st.error(str(error))
    st.stop()


image_width, image_height = original_image.size

preview_image = create_preview(original_image)

preview_width, preview_height = preview_image.size

scale_x = image_width / preview_width
scale_y = image_height / preview_height


# =========================================================
# INFORMASI CITRA
# =========================================================

info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:
    st.metric("Lebar Citra", f"{image_width:,} px")

with info_col2:
    st.metric("Tinggi Citra", f"{image_height:,} px")

with info_col3:
    st.metric(
        "Perangkat",
        "GPU" if DEVICE == "cuda" else "CPU",
    )

if crs_name:
    st.caption(f"Sistem koordinat: {crs_name}")


# =========================================================
# PENGATURAN GSD
# =========================================================

st.markdown(
    '<div class="section-title">2. Pengaturan Resolusi Spasial</div>',
    unsafe_allow_html=True,
)

gsd_col1, gsd_col2 = st.columns([1, 2])

with gsd_col1:
    if metadata_gsd is not None:
        st.success(
            f"GSD GeoTIFF terdeteksi: {metadata_gsd:.4f} meter/piksel"
        )

        gsd = st.number_input(
            "GSD (meter/piksel)",
            min_value=0.0001,
            value=float(metadata_gsd),
            step=0.1,
            format="%.4f",
            help="Nilai awal diambil dari metadata GeoTIFF.",
        )

    else:
        gsd = st.number_input(
            "GSD (meter/piksel)",
            min_value=0.0001,
            value=10.0,
            step=0.5,
            format="%.4f",
            help="Masukkan resolusi spasial citra secara manual.",
        )

with gsd_col2:
    st.markdown(
        """
        <div class="info-card">
            GSD adalah ukuran jarak di permukaan bumi
            yang direpresentasikan oleh satu piksel.
            Untuk citra Sentinel-2 band resolusi 10 m,
            masukkan 10 meter/piksel.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# PROMPT SEGMENTASI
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
            <b>Positif (+)</b>: titik pada objek mangrove.<br>
            <b>Negatif (-)</b>: titik pada objek yang bukan mangrove.
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <div class="info-card">
        Klik beberapa titik pada citra untuk memberikan prompt.
        Gunakan titik positif pada area mangrove dan titik negatif
        pada area non-mangrove.
    </div>
    """,
    unsafe_allow_html=True,
)

# Tampilkan gambar dengan titik yang sudah dipilih.
prompt_image = create_prompt_preview(
    preview_image,
    [
        (int(x / scale_x), int(y / scale_y))
        for x, y in st.session_state.points
    ],
    st.session_state.labels,
)

clicked_position = streamlit_image_coordinates(
    prompt_image,
    key=f"image_click_{current_hash}",
)

if clicked_position is not None:
    click_x = int(clicked_position["x"])
    click_y = int(clicked_position["y"])

    click_key = (click_x, click_y)

    if (
        click_key != st.session_state.last_click
        and 0 <= click_x < preview_width
        and 0 <= click_y < preview_height
    ):
        original_x = int(click_x * scale_x)
        original_y = int(click_y * scale_y)

        label = (
            1
            if prompt_type == "Positif (+)"
            else 0
        )

        st.session_state.points.append(
            [original_x, original_y]
        )

        st.session_state.labels.append(label)

        st.session_state.last_click = click_key

        st.rerun()


# =========================================================
# DAFTAR PROMPT
# =========================================================

prompt_count_col1, prompt_count_col2 = st.columns(2)

positive_count = st.session_state.labels.count(1)
negative_count = st.session_state.labels.count(0)

with prompt_count_col1:
    st.metric("Prompt Positif", positive_count)

with prompt_count_col2:
    st.metric("Prompt Negatif", negative_count)


if st.session_state.points:
    prompt_data = []

    for index, (point, label) in enumerate(
        zip(
            st.session_state.points,
            st.session_state.labels,
        ),
        start=1,
    ):
        prompt_data.append(
            {
                "No.": index,
                "Jenis Prompt": (
                    "Positif" if label == 1 else "Negatif"
                ),
                "X (piksel)": point[0],
                "Y (piksel)": point[1],
            }
        )

    st.dataframe(
        pd.DataFrame(prompt_data),
        use_container_width=True,
        hide_index=True,
    )


button_col1, button_col2 = st.columns(2)

with button_col1:
    if st.button(
        "↩️ Hapus Prompt Terakhir",
        use_container_width=True,
        disabled=len(st.session_state.points) == 0,
    ):
        st.session_state.points.pop()
        st.session_state.labels.pop()
        st.session_state.mask = None
        st.session_state.model_score = None
        st.session_state.last_click = None
        st.rerun()

with button_col2:
    if st.button(
        "🗑️ Reset Semua Prompt",
        use_container_width=True,
        disabled=len(st.session_state.points) == 0,
    ):
        reset_segmentation()
        st.rerun()


# =========================================================
# JALANKAN SEGMENTASI
# =========================================================

st.markdown("---")

run_button = st.button(
    "🌿 Jalankan Segmentasi Mangrove",
    type="primary",
    use_container_width=True,
)

if run_button:
    if len(st.session_state.points) == 0:
        st.warning(
            "Tambahkan minimal satu titik prompt terlebih dahulu."
        )

    elif 1 not in st.session_state.labels:
        st.warning(
            "Tambahkan minimal satu prompt positif pada area mangrove."
        )

    else:
        try:
            with st.spinner(
                "MobileSAM sedang melakukan segmentasi..."
            ):
                mask, score = run_segmentation(
                    sam_model,
                    original_image,
                    st.session_state.points,
                    st.session_state.labels,
                )

                st.session_state.mask = mask
                st.session_state.model_score = score

            st.success(
                "Segmentasi berhasil dilakukan."
            )

        except Exception as error:
            st.error(
                f"Segmentasi gagal: {error}"
            )


# =========================================================
# HASIL SEGMENTASI
# =========================================================

if st.session_state.mask is not None:

    mask = st.session_state.mask

    st.markdown(
        '<div class="section-title">4. Hasil Segmentasi</div>',
        unsafe_allow_html=True,
    )

    overlay_image = create_overlay(
        original_image,
        mask,
    )

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.markdown("**Citra Asli**")
        st.image(
            original_image,
            use_container_width=True,
        )

    with result_col2:
        st.markdown("**Hasil Segmentasi**")
        st.image(
            overlay_image,
            use_container_width=True,
        )

    # -----------------------------------------------------
    # PERHITUNGAN LUAS
    # -----------------------------------------------------

    pixel_count = int(
        np.asarray(mask).astype(bool).sum()
    )

    area_m2 = pixel_count * (gsd ** 2)
    area_ha = area_m2 / 10_000

    st.markdown(
        '<div class="section-title">5. Estimasi Luas Mangrove</div>',
        unsafe_allow_html=True,
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Jumlah Piksel Mangrove</div>
                <div class="metric-value">{pixel_count:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with metric2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Estimasi Luas (m²)</div>
                <div class="metric-value">{area_m2:,.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with metric3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Estimasi Luas (ha)</div>
                <div class="metric-value">{area_ha:,.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "Rumus: Luas = jumlah piksel mangrove × GSD². "
        "Perhitungan mengasumsikan ukuran piksel seragam "
        "dan GSD dinyatakan dalam meter."
    )

    st.markdown(
        f"**Predicted score MobileSAM:** `{st.session_state.model_score:.4f}`"
    )

    st.warning(
        "Predicted score dari model bukan nilai akurasi evaluasi. "
        "Nilai IoU dan Dice harus dihitung dengan membandingkan "
        "hasil segmentasi terhadap ground truth."
    )

    # -----------------------------------------------------
    # EVALUASI GROUND TRUTH
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">6. Evaluasi IoU dan Dice</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Unggah mask ground truth yang sudah disiapkan "
        "dan memiliki ukuran serta posisi yang sama dengan citra."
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
                ground_truth_file
            )

            if ground_truth.shape != mask.shape:
                st.error(
                    "Ukuran ground truth tidak sama dengan "
                    "hasil prediksi. Samakan dimensi dan "
                    "pastikan keduanya sejajar secara spasial."
                )

            else:
                iou_value, dice_value = calculate_iou_dice(
                    mask,
                    ground_truth,
                )

                evaluation_col1, evaluation_col2 = st.columns(2)

                with evaluation_col1:
                    st.metric(
                        "Intersection over Union (IoU)",
                        f"{iou_value:.4f}",
                    )

                with evaluation_col2:
                    st.metric(
                        "Dice Coefficient",
                        f"{dice_value:.4f}",
                    )

                st.markdown("**Perbandingan Mask**")

                compare_col1, compare_col2 = st.columns(2)

                with compare_col1:
                    st.caption("Ground Truth")
                    st.image(
                        ground_truth.astype(np.uint8) * 255,
                        use_container_width=True,
                    )

                with compare_col2:
                    st.caption("Prediksi MobileSAM")
                    st.image(
                        mask.astype(np.uint8) * 255,
                        use_container_width=True,
                    )

        except Exception as error:
            st.error(
                f"Gagal membaca ground truth: {error}"
            )

    # -----------------------------------------------------
    # EKSPOR HASIL
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">7. Unduh Hasil</div>',
        unsafe_allow_html=True,
    )

    download_col1, download_col2, download_col3 = st.columns(3)

    with download_col1:
        st.download_button(
            "⬇️ Unduh Mask",
            data=mask_to_bytes(mask),
            file_name="mask_segmentasi_mangrove.png",
            mime="image/png",
            use_container_width=True,
        )

    with download_col2:
        st.download_button(
            "⬇️ Unduh Overlay",
            data=image_to_bytes(overlay_image),
            file_name="overlay_mangrove.png",
            mime="image/png",
            use_container_width=True,
        )

    with download_col3:
        report_csv = create_csv_report(
            image_name=uploaded_image.name,
            gsd=gsd,
            pixel_count=pixel_count,
            area_m2=area_m2,
            area_ha=area_ha,
            iou=iou_value,
            dice=dice_value,
            model_score=st.session_state.model_score,
        )

        st.download_button(
            "⬇️ Unduh Laporan CSV",
            data=report_csv,
            file_name="laporan_segmentasi_mangrove.csv",
            mime="text/csv",
            use_container_width=True,
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#829087; font-size:12px;">
        Mangrove Mapping Dashboard · MobileSAM ·
        Segmentasi Berbasis Prompt
    </div>
    """,
    unsafe_allow_html=True,
)
