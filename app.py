"""Mangrove Monitoring Dashboard - segmentasi tutupan mangrove dengan Segment Anything (SAM).

Jalankan:  streamlit run app.py
Checkpoint SAM diunduh otomatis ke ./models saat pertama kali dijalankan.

Ganti model cukup dengan mengubah blok konfigurasi MODEL di bawah (vit_b / vit_l / vit_h).
"""

import hashlib
import io
import math
import os
import shutil
import socket
import threading
import time
import urllib.request
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps
from segment_anything import SamPredictor, sam_model_registry
from streamlit_image_coordinates import streamlit_image_coordinates

try:  # GeoTIFF bersifat opsional: PNG/JPG tetap jalan tanpa rasterio
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.io import MemoryFile
    from rasterio.warp import transform as warp_transform
except ImportError:
    rasterio = None

# --------------------------------------------------------------------------- #
# Konfigurasi model: pilih SATU, lainnya biarkan di MODEL_SPECS
# --------------------------------------------------------------------------- #
MODEL_TYPE = "vit_b"  # "vit_b" (Streamlit Cloud), "vit_l", atau "vit_h"

# CATATAN: ukuran dan SHA-256 di bawah harus diverifikasi sekali dengan
#   ls -l <file>   dan   sha256sum <file>
# Jika ragu, set "sha256" ke None untuk melewati pengecekan hash (ukuran tetap dicek).
MODEL_SPECS = {
    "vit_b": {
        "file": "sam_vit_b_01ec64.pth",
        "size": 375_042_383,
        "sha256": "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
        "min_ram_gb": 3.0,
    },
    "vit_l": {
        "file": "sam_vit_l_0b3195.pth",
        "size": 1_249_524_607,
        "sha256": "3adcc4315b642a4d2101128f611684e8734c41232a17c648ed1693702a49a622",
        "min_ram_gb": 5.0,
    },
    "vit_h": {
        "file": "sam_vit_h_4b8939.pth",
        "size": 2_564_550_879,
        "sha256": "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
        "min_ram_gb": 6.0,
    },
}
_SPEC = MODEL_SPECS[MODEL_TYPE]
MODEL_LABEL = "SAM ViT-" + MODEL_TYPE.split("_")[1].upper()  # contoh: "SAM ViT-B"
CKPT_NAME = _SPEC["file"]
CKPT_SIZE = _SPEC["size"]
CKPT_SHA256 = _SPEC["sha256"]
MIN_FREE_RAM_GB = _SPEC["min_ram_gb"]  # ambang peringatan RAM untuk inferensi di CPU
CKPT_GB = CKPT_SIZE / 1e9

# --------------------------------------------------------------------------- #
# Konstanta
# --------------------------------------------------------------------------- #
APP_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(APP_DIR, "models")
CKPT_PATH = os.path.join(CKPT_DIR, CKPT_NAME)
CKPT_URL = f"https://dl.fbaipublicfiles.com/segment_anything/{CKPT_NAME}"

MAX_PIXELS = 10_000_000  # batas ukuran citra agar RAM tidak habis (dinaikkan jika RAM besar)
CANVAS_MAX_WIDTH = 1400  # hanya untuk tampilan; SAM memakai citra asli

MASK_COLOR = (255, 196, 0)   # kuning amber: kontras dengan vegetasi hijau
POS_COLOR = (22, 200, 80)    # hijau = titik positif
NEG_COLOR = (230, 45, 45)    # merah = titik negatif

MODE_POS = "🟢 Positif (mangrove)"
MODE_NEG = "🔴 Negatif (bukan mangrove)"

Image.MAX_IMAGE_PIXELS = MAX_PIXELS * 2


# --------------------------------------------------------------------------- #
# Tampilan
# --------------------------------------------------------------------------- #
def apply_theme():
    """Tema terang mangrove tanpa file config.toml, agar cukup mengunggah dua file."""
    theme = {
        "theme.base": "light",
        "theme.primaryColor": "#1F6F4A",
        "theme.backgroundColor": "#FBFAF5",
        "theme.secondaryBackgroundColor": "#F1F5EE",
        "theme.textColor": "#17271F",
    }
    changed = False
    for name, value in theme.items():
        if st.get_option(name) != value:
            st._config.set_option(name, value)
            changed = True
    if changed:  # tema dikirim ke browser pada run berikutnya
        st.rerun()


def inject_css():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root { --forest:#0F3D2E; --mangrove:#1F6F4A; --leaf:#3E9B6A; --cream:#F6F1E3; --ink:#17271F; --line:#DCE5DE; }
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp button, .stApp input {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
}
.stApp { background:#FBFAF5; color:var(--ink); }
header[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:2.6rem; padding-bottom:3rem; max-width:1280px; }
section[data-testid="stSidebar"] { background:var(--cream); border-right:1px solid #E6DFC8; }
.hero { background:linear-gradient(120deg,#0F3D2E 0%,#1F6F4A 70%,#3E9B6A 100%); border-radius:18px;
        padding:26px 30px; margin-bottom:16px; position:relative; overflow:hidden; }
.hero h1 { color:#fff !important; font-size:2rem; font-weight:800; margin:0; padding:0; }
.hero .sub { color:var(--cream); font-weight:600; margin:4px 0 8px; }
.hero .desc { color:#D5E8DD; font-size:.9rem; margin:0; max-width:760px; }
.hero svg { position:absolute; right:24px; bottom:-6px; width:170px; opacity:.16; }
.cards { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin-bottom:18px; }
.card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px 16px;
        border-top:4px solid var(--mangrove); box-shadow:0 2px 8px rgba(15,61,46,.06); }
.card .ico { font-size:1.15rem; }
.card .lbl { color:#5C6F64; font-size:.78rem; font-weight:600; margin-top:4px; }
.card .val { color:var(--forest); font-size:1.55rem; font-weight:800; line-height:1.35; overflow-wrap:anywhere; }
.card .hint { color:#7C8B82; font-size:.72rem; }
@media (max-width:900px) { .cards { grid-template-columns:repeat(2,minmax(0,1fr)); } }
.legend { display:flex; flex-wrap:wrap; gap:16px; font-size:.82rem; margin:4px 0 8px; }
.legend i { display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }
.area-box { background:var(--cream); border-left:5px solid var(--mangrove); border-radius:10px; padding:12px 16px; margin-bottom:10px; }
.area-box b { color:var(--forest); font-size:1.35rem; }
div[data-testid="stFileUploaderDropzone"] { background:#F1F7F2; border:2px dashed var(--leaf); }
.stButton button[kind="primary"] { background:var(--mangrove); border-color:var(--mangrove); color:#fff; font-weight:700; }
.stButton button[kind="primary"]:hover { background:var(--forest); border-color:var(--forest); color:#fff; }
.stButton button[kind="primary"]:disabled { opacity:.45; }
</style>
""",
        unsafe_allow_html=True,
    )


def render_header():
    st.markdown(
        """
<div class="hero">
  <svg viewBox="0 0 120 100" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round">
    <circle cx="60" cy="28" r="22"/><circle cx="40" cy="38" r="15"/><circle cx="82" cy="38" r="15"/>
    <path d="M60 50V72M60 68C45 72 40 82 34 96M60 68C75 72 80 82 86 96M60 72C54 80 52 88 50 96M60 72C66 80 68 88 70 96"/>
  </svg>
  <h1>🌿 Mangrove Monitoring Dashboard</h1>
  <div class="sub">Segmentasi Tutupan Mangrove Menggunakan Segment Anything Model (SAM)</div>
  <p class="desc">Unggah citra satelit atau foto udara, tandai titik mangrove dan bukan mangrove,
  lalu hitung estimasi luas tutupan dari mask hasil segmentasi.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def card(icon, label, value, hint):
    return (
        f'<div class="card"><div class="ico">{icon}</div><div class="lbl">{label}</div>'
        f'<div class="val">{value}</div><div class="hint">{hint}</div></div>'
    )


def render_cards(slot, pixels, gsd, n_pos, n_neg):
    area = "–" if pixels is None or gsd is None else f"{pixels * gsd**2 / 10_000:,.4f}"
    slot.markdown(
        '<div class="cards">'
        + card("🗺️", "Luas mangrove tersegmentasi", area, "hektare (ha)")
        + card("🛰️", "Jumlah piksel mangrove", "–" if pixels is None else f"{pixels:,}", "piksel pada mask")
        + card("📐", "GSD citra", "–" if gsd is None else f"{gsd:.4f}", "meter per piksel")
        + card("📍", "Prompt positif / negatif", f"{n_pos} / {n_neg}", "jumlah titik")
        + "</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Checkpoint: unduh otomatis + validasi
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_locks():
    """Satu lock untuk unduhan dan satu untuk inferensi, dipakai semua sesi."""
    return {"download": threading.Lock(), "inference": threading.Lock()}


@st.cache_data(show_spinner=False)
def file_sha256(path, size, mtime_ns):
    """Hash dihitung sekali per versi file (size/mtime menjadi kunci cache)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_problem(path):
    """Mengembalikan None jika checkpoint valid, atau penjelasan masalahnya."""
    info = os.stat(path)
    if info.st_size != CKPT_SIZE:
        return f"ukuran {info.st_size:,} byte, seharusnya {CKPT_SIZE:,} byte"
    if CKPT_SHA256 and file_sha256(path, info.st_size, info.st_mtime_ns) != CKPT_SHA256:
        return "checksum SHA-256 tidak cocok (file rusak)"
    return None


def download_checkpoint(ckpt_path, retries=3):
    part_path = ckpt_path + ".part"
    bar = st.progress(0.0, text="Menghubungi server Meta…")
    last_update = [0.0]

    def report(blocks, block_size, total):
        now = time.monotonic()
        done = min(blocks * block_size, CKPT_SIZE)
        if now - last_update[0] > 0.5 or done >= CKPT_SIZE:
            last_update[0] = now
            bar.progress(done / CKPT_SIZE, text=f"Terunduh {done / 1e9:.2f} dari {CKPT_GB:.2f} GB")

    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(60)  # agar koneksi macet tidak menggantung selamanya
    try:
        for attempt in range(1, retries + 1):
            try:
                urllib.request.urlretrieve(CKPT_URL, part_path, reporthook=report)
                problem = checkpoint_problem(part_path)
                if problem:
                    raise OSError(f"hasil unduhan tidak valid: {problem}")
                os.replace(part_path, ckpt_path)  # atomik: tidak ada file setengah jadi
                return
            except (OSError, urllib.error.ContentTooShortError) as err:
                if os.path.exists(part_path):
                    os.remove(part_path)
                if attempt == retries:
                    raise RuntimeError(f"Unduhan gagal setelah {retries} percobaan: {err}") from err
                st.warning(f"Unduhan terputus ({err}). Mencoba lagi ({attempt + 1}/{retries})…")
                time.sleep(3 * attempt)
    finally:
        socket.setdefaulttimeout(old_timeout)
        if os.path.exists(part_path):
            os.remove(part_path)
        bar.empty()


def ensure_checkpoint():
    """Pastikan checkpoint ada dan valid. Melempar RuntimeError bila gagal."""
    try:
        os.makedirs(CKPT_DIR, exist_ok=True)
        with get_locks()["download"]:
            if os.path.exists(CKPT_PATH):
                with st.spinner(f"Memeriksa checkpoint {MODEL_LABEL}…"):
                    problem = checkpoint_problem(CKPT_PATH)
                if problem:
                    st.warning(f"Checkpoint tidak valid ({problem}). File dihapus dan diunduh ulang.")
                    os.remove(CKPT_PATH)

            if not os.path.exists(CKPT_PATH):
                free = shutil.disk_usage(CKPT_DIR).free
                if free < CKPT_SIZE * 1.1:
                    raise RuntimeError(
                        f"Ruang disk kurang: tersisa {free / 1e9:.1f} GB, "
                        f"perlu sekitar {CKPT_SIZE * 1.1 / 1e9:.1f} GB.")
                with st.spinner(f"Mengunduh model weight {MODEL_LABEL} (±{CKPT_GB:.2f} GB, hanya sekali)…"):
                    download_checkpoint(CKPT_PATH)
                st.success(f"Checkpoint {MODEL_LABEL} berhasil diunduh dan diverifikasi.")
    except OSError as err:
        raise RuntimeError(f"Tidak dapat menulis/membaca folder model: {err}") from err


# --------------------------------------------------------------------------- #
# Model dan inferensi
# --------------------------------------------------------------------------- #
def available_ram_gb():
    """RAM tersedia (Linux, memperhitungkan batas container). None jika tidak diketahui."""
    values = []
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    values.append(int(line.split()[1]) * 1024)
    except OSError:
        pass
    try:
        with open("/sys/fs/cgroup/memory.max") as f_max, open("/sys/fs/cgroup/memory.current") as f_cur:
            limit = f_max.read().strip()
            if limit != "max":
                values.append(int(limit) - int(f_cur.read()))
    except (OSError, ValueError):
        pass
    return min(values) / 1024**3 if values else None


@st.cache_resource(show_spinner=False, max_entries=1)
def load_sam_model(ckpt_path, model_type):
    """Memuat SAM sekali per server.

    Model dibuat di device 'meta' lalu bobot dipasang langsung dari file (mmap),
    sehingga tidak ada dua salinan bobot di RAM. Arsitektur dan bobot tetap sama.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.device("meta"):
        sam = sam_model_registry[model_type](checkpoint=None)
    try:
        state = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=True)
    except RuntimeError:  # format checkpoint lama tidak mendukung mmap
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sam.load_state_dict(state, assign=True)
    # Dua buffer ini tidak tersimpan di checkpoint; nilainya sama dengan bawaan SAM.
    sam.pixel_mean = torch.tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    sam.pixel_std = torch.tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    sam.to(device=device)
    sam.eval()
    return sam, device


def run_segmentation(rgb, image_id, points, labels):
    sam, device = load_sam_model(CKPT_PATH, MODEL_TYPE)
    with get_locks()["inference"], torch.inference_mode():
        # Embedding citra (bagian paling berat) dihitung sekali per citra per sesi.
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


# --------------------------------------------------------------------------- #
# Pembacaan citra
# --------------------------------------------------------------------------- #
def metres_per_degree(lat):
    phi = math.radians(lat)
    return (
        111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi),                 # bujur
        111132.92 - 559.82 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi),   # lintang
    )


def gsd_from_georef(crs, tf, width, height):
    """GSD (m/piksel) = akar luas satu piksel. Mengembalikan (gsd, catatan)."""
    det = abs(tf.a * tf.e - tf.b * tf.d)
    cx, cy = tf * (width / 2, height / 2)

    if crs.is_geographic:
        m_lon, m_lat = metres_per_degree(cy)
        return math.sqrt(det * m_lon * m_lat), (
            f"CRS geografis (derajat). GSD diperkirakan pada lintang {cy:.4f}°. "
            "Untuk hasil yang lebih teliti, reproyeksikan ke UTM."
        )
    if crs.is_projected:
        unit_m = crs.linear_units_factor[1]
        gsd = math.sqrt(det) * unit_m
        if crs.to_epsg() == 3857:
            lat = warp_transform(crs, "EPSG:4326", [cx], [cy])[1][0]
            return gsd * math.cos(math.radians(lat)), (
                f"Web Mercator tidak mempertahankan luas; GSD sudah dikoreksi dengan cos({lat:.3f}°). "
                "Disarankan reproyeksi ke UTM."
            )
        return gsd, "Dibaca dari ukuran piksel raster pada CRS terproyeksi."
    return None, "Jenis CRS tidak dikenali; isi GSD secara manual."


@st.cache_data(show_spinner=False, max_entries=1)
def tiff_band_info(data):
    with warnings.catch_warnings(), MemoryFile(data) as mem, mem.open() as ds:
        warnings.simplefilter("ignore")
        interp = list(ds.colorinterp)
        wanted = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        default = tuple(interp.index(c) + 1 for c in wanted) if all(c in interp for c in wanted) else (1, 2, 3)
        return ds.count, default, all(c in interp for c in wanted)


def check_size(width, height):
    if width * height > MAX_PIXELS:
        raise ValueError(
            f"Citra {width} x {height} ({width * height / 1e6:.1f} MP) melebihi batas "
            f"{MAX_PIXELS / 1e6:.0f} MP. Potong (crop) citra terlebih dahulu; "
            "jika diperkecil (resample), GSD juga harus disesuaikan."
        )


@st.cache_data(show_spinner="Membaca citra…", max_entries=1)
def read_image(data, is_tiff, bands):
    if not is_tiff:
        img = Image.open(io.BytesIO(data))
        check_size(*img.size)
        rgb = np.array(ImageOps.exif_transpose(img).convert("RGB"))
        return {"rgb": rgb, "crs": None, "transform": None, "gsd": None, "note": None,
                "nodata": None, "stretched": False}

    with warnings.catch_warnings(), MemoryFile(data) as mem, mem.open() as ds:
        warnings.simplefilter("ignore")
        check_size(ds.width, ds.height)
        array = ds.read(list(bands))
        valid = ds.dataset_mask() > 0
        stretched = array.dtype != np.uint8
        if stretched:  # SAM membutuhkan RGB 8-bit: stretch persentil 2-98 per band
            out = np.zeros(array.shape, dtype=np.uint8)
            for i in range(3):
                band = array[i].astype(np.float32)
                usable = band[valid & np.isfinite(band)]
                if usable.size:
                    lo, hi = np.percentile(usable, (2, 98))
                    scaled = (np.nan_to_num(band) - lo) / max(hi - lo, 1e-6) * 255
                    out[i] = np.clip(scaled, 0, 255).astype(np.uint8)
            array = out
        rgb = np.ascontiguousarray(np.moveaxis(array, 0, -1))
        rgb[~valid] = 0

        crs, tf, gsd, note = ds.crs, ds.transform, None, None
        if crs and not tf.is_identity:
            gsd, note = gsd_from_georef(crs, tf, ds.width, ds.height)
        else:
            note = "GeoTIFF ini tidak memiliki CRS/geotransform yang lengkap."
        return {
            "rgb": rgb,
            "crs": crs.to_string() if crs else None,
            "transform": tuple(tf)[:6] if crs and not tf.is_identity else None,
            "gsd": gsd,
            "note": note,
            "nodata": None if valid.all() else ~valid,
            "stretched": stretched,
        }


# --------------------------------------------------------------------------- #
# Visualisasi dan ekspor
# --------------------------------------------------------------------------- #
def make_canvas(rgb, points, labels):
    img = Image.fromarray(rgb)
    scale = min(1.0, CANVAS_MAX_WIDTH / img.width)
    if scale < 1:
        img = img.resize((CANVAS_MAX_WIDTH, max(1, round(img.height * scale))), Image.LANCZOS)
    else:
        img = img.copy()
    draw = ImageDraw.Draw(img)
    r = max(6, img.width // 110)
    w = max(2, r // 4)
    for (x, y), label in zip(points, labels):
        cx, cy = x * scale, y * scale
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=POS_COLOR if label else NEG_COLOR,
                     outline="white", width=w)
        draw.line([cx - r / 2, cy, cx + r / 2, cy], fill="white", width=w)
        if label:
            draw.line([cx, cy - r / 2, cx, cy + r / 2], fill="white", width=w)
    return img


def make_overlay(rgb, mask, alpha):
    out = rgb.copy()
    out[mask] = (rgb[mask] * (1 - alpha) + np.array(MASK_COLOR) * alpha).astype(np.uint8)
    return out


def png_bytes(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


def geotiff_mask_bytes(mask, crs, transform):
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", height=mask.shape[0], width=mask.shape[1], count=1,
                      dtype="uint8", crs=crs, transform=rasterio.Affine(*transform),
                      compress="deflate") as dst:
            dst.write(mask.astype(np.uint8), 1)
        return mem.read()


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def reset_prompts():
    st.session_state.points = []
    st.session_state.labels = []
    st.session_state.result = None
    st.session_state.last_click = None
    st.session_state.canvas_nonce = st.session_state.get("canvas_nonce", 0) + 1


def undo_prompt():
    st.session_state.points = st.session_state.points[:-1]
    st.session_state.labels = st.session_state.labels[:-1]
    st.session_state.result = None


def switch_image(image_id):
    """Buang prompt, mask, dan embedding saat citra berganti."""
    if st.session_state.get("image_id") != image_id:
        st.session_state.image_id = image_id
        reset_prompts()
        st.session_state.pop("predictor", None)
        st.session_state.pop("embedded_id", None)
        st.session_state.calib_gsd = None
        reset_calib()


# --------------------------------------------------------------------------- #
# Bagian halaman
# --------------------------------------------------------------------------- #
def input_section():
    """Uploader. Mengembalikan (info_citra, nama_file, image_id) atau None."""
    with st.container(border=True):
        st.subheader("🛰️ 1 · Unggah citra")
        types = ["png", "jpg", "jpeg"] + (["tif", "tiff"] if rasterio else [])
        uploaded = st.file_uploader("Citra RGB (PNG, JPG, JPEG) atau GeoTIFF", type=types)
        if uploaded is None:
            switch_image(None)
            st.caption("Belum ada citra. GeoTIFF direkomendasikan karena menyimpan CRS dan ukuran piksel.")
            return None

        data = uploaded.getvalue()
        is_tiff = uploaded.name.lower().endswith((".tif", ".tiff"))
        bands = None
        try:
            if is_tiff:
                count, default, known = tiff_band_info(data)
                if count < 3:
                    st.error("GeoTIFF harus memiliki minimal 3 band (R, G, B).")
                    switch_image(None)
                    return None
                bands = default
                if count > 3:
                    cols = st.columns(3)
                    bands = tuple(
                        cols[i].selectbox(f"Band {name}", range(1, count + 1), index=default[i] - 1,
                                          key=f"band_{name}_{uploaded.file_id}")
                        for i, name in enumerate(("Merah", "Hijau", "Biru"))
                    )
                    if not known:
                        st.warning("Urutan band tidak tercantum di metadata. Pastikan pilihan R, G, B benar.")
            info = read_image(data, is_tiff, bands)
        except Exception as err:  # file rusak, format tidak didukung, terlalu besar
            st.error(f"Citra tidak dapat dibaca: {err}")
            switch_image(None)
            return None

        image_id = f"{hashlib.sha1(data).hexdigest()[:16]}-{bands}"
        switch_image(image_id)
        h, w = info["rgb"].shape[:2]
        st.caption(f"**{uploaded.name}** · {w} × {h} piksel" + (f" · {info['crs']}" if info["crs"] else ""))
        if info["stretched"]:
            st.info("Data bukan 8-bit, sehingga dikonversi dengan stretch persentil 2–98 sebelum diproses SAM.")
        if max(w, h) > 4000:
            st.warning("SAM memperkecil sisi terpanjang menjadi 1024 piksel. Detail kecil pada citra "
                       "sebesar ini bisa hilang; pertimbangkan memotong citra menjadi beberapa bagian.")
        return info, uploaded.name, image_id


def sidebar(loaded):
    """Pengaturan GSD dan informasi model. Mengembalikan (gsd, sumber, alpha)."""
    with st.sidebar:
        st.header("📐 Pengaturan")
        meta_gsd = loaded[0]["gsd"] if loaded else None
        key = f"gsd_{loaded[2] if loaded else 'none'}"
        st.session_state.setdefault(key, float(meta_gsd) if meta_gsd else None)
        gsd = st.number_input(
            "GSD (meter per piksel)",
            min_value=0.001, max_value=1000.0, step=0.001, format="%.4f",
            value=None,
            placeholder="Isi sesuai citra Anda", key=key,
        )
        source = "-"
        if gsd is not None:
            calib = st.session_state.calib_gsd
            if meta_gsd and abs(gsd - meta_gsd) < 1e-4:
                source = "metadata GeoTIFF"
            elif calib and abs(gsd - calib) < 1e-4:
                source = "kalibrasi garis skala"
            else:
                source = "input manual"
        if loaded and loaded[0]["note"]:
            st.caption("ℹ️ " + loaded[0]["note"])
        elif loaded:
            st.caption("ℹ️ PNG/JPG tidak membawa informasi spasial yang dapat dipercaya. "
                       "Ambil GSD dari laporan pemotretan, penyedia citra, atau QGIS.")
        st.warning("Hasil luas **bergantung sepenuhnya pada kebenaran GSD**. "
                   "Salah 10% pada GSD menghasilkan selisih luas sekitar 21%.")

        alpha = st.slider("Ketebalan overlay", 0.1, 0.9, 0.45, 0.05)

        st.divider()
        st.header("🌿 Informasi model")
        device = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
        st.markdown(f"**Model:** {MODEL_LABEL}  \n**Perangkat:** {device}  \n"
                    f"**Checkpoint:** {CKPT_GB:.2f} GB")
        st.caption("Luas dihitung sebagai luas planimetrik mask: piksel × GSD² / 10.000. "
                   "Mask perlu divalidasi terhadap data acuan sebelum dipakai sebagai hasil penelitian.")
    return gsd, source, alpha


def add_calib_click(point):
    pts = st.session_state.calib_points
    st.session_state.calib_points = (pts if len(pts) < 2 else []) + [point]  # klik ke-3 = ulang


def reset_calib():
    st.session_state.calib_points = []
    st.session_state.calib_nonce += 1


def apply_calib(image_id, gsd):
    """Callback: berjalan sebelum widget GSD dibuat, sehingga nilainya boleh diubah."""
    st.session_state[f"gsd_{image_id}"] = gsd
    st.session_state.calib_gsd = gsd


def calibration_section(info, image_id):
    """Hitung GSD dari dua klik pada garis skala atau jarak yang diketahui."""
    with st.container(border=True):
        if not st.toggle("📏 Kalibrasi GSD dari garis skala peta", key=f"calib_on_{image_id}"):
            st.caption("Aktifkan jika citra berupa screenshot peta yang memuat garis skala.")
            return
        rgb = info["rgb"]
        height, width = rgb.shape[:2]
        st.markdown("**1.** Klik ujung kiri garis skala. **2.** Klik ujung kanannya. "
                    "**3.** Isi jaraknya, lalu klik **Pakai GSD ini**.")
        zoom = st.checkbox("Perbesar pojok kanan bawah (letak skala Google Maps)", value=True,
                           key=f"calib_zoom_{image_id}", on_change=reset_calib)
        x0, y0 = (int(width * 0.7), int(height * 0.85)) if zoom else (0, 0)
        view = Image.fromarray(rgb[y0:, x0:])
        disp_w = CANVAS_MAX_WIDTH if zoom else min(view.width, CANVAS_MAX_WIDTH)
        scale = disp_w / view.width
        view = view.resize((disp_w, max(1, round(view.height * scale))),
                           Image.NEAREST if scale > 1 else Image.LANCZOS)

        points = st.session_state.calib_points
        draw = ImageDraw.Draw(view)
        marks = [((x - x0) * scale, (y - y0) * scale) for x, y in points]
        if len(marks) == 2:
            draw.line(marks, fill=NEG_COLOR, width=2)
        for cx, cy in marks:
            draw.line([cx, cy - 14, cx, cy + 14], fill=NEG_COLOR, width=2)
            draw.line([cx - 6, cy, cx + 6, cy], fill=NEG_COLOR, width=2)

        value = streamlit_image_coordinates(
            view, key=f"calib_{image_id}_{st.session_state.calib_nonce}",
            width="stretch", cursor="crosshair",
        )
        if value and value["unix_time"] != st.session_state.calib_click and value["width"]:
            st.session_state.calib_click = value["unix_time"]
            x = x0 + value["x"] * view.width / value["width"] / scale
            y = y0 + value["y"] * view.height / value["height"] / scale
            add_calib_click((min(width - 1.0, max(0.0, x)), min(height - 1.0, max(0.0, y))))
            st.rerun()

        left, right = st.columns([2, 1])
        distance = left.number_input("Jarak sebenarnya (meter)", min_value=0.1, value=None, step=10.0,
                                     placeholder="misalnya 50", key=f"calib_m_{image_id}")
        right.button("Ulangi klik", on_click=reset_calib, width="stretch", disabled=not points)

        if len(points) < 2:
            st.caption(f"Titik dipilih: {len(points)} dari 2.")
            return
        length = math.dist(*points)
        if length < 20:
            st.warning("Kedua titik terlalu berdekatan. Klik **Ulangi klik**.")
            return
        if distance is None:
            st.info(f"Panjang garis: {length:.1f} piksel. Sekarang isi jaraknya.")
            return
        gsd = round(distance / length, 4)
        if not 0.001 <= gsd <= 1000:
            st.warning("GSD di luar rentang wajar. Periksa jarak dan titik yang diklik.")
            return
        st.success(f"{distance:g} m ÷ {length:.1f} piksel = **GSD {gsd:.4f} m/piksel** "
                   f"(salah klik 2 piksel ≈ ±{4 / length * 100:.0f}% pada luas)")
        st.button("✅ Pakai GSD ini", type="primary", on_click=apply_calib, args=(image_id, gsd))


def prompt_section(info, image_id, ckpt_ready):
    with st.container(border=True):
        st.subheader("📍 2 · Tentukan titik prompt")
        rgb = info["rgb"]
        height, width = rgb.shape[:2]
        canvas_col, control_col = st.columns([2.3, 1], gap="large")

        with control_col:
            mode = st.radio("Mode titik", (MODE_POS, MODE_NEG))
            st.markdown(
                "**Petunjuk**\n"
                "- **Positif:** klik tajuk mangrove yang ingin diambil.\n"
                "- **Negatif:** klik air, tambak, lahan terbuka, bangunan, atau vegetasi lain.\n"
                "- Mulai dengan 1–3 titik, lalu tambah titik pada area yang salah."
            )
            left, right = st.columns(2)
            left.button("↩️ Batal", on_click=undo_prompt, width="stretch",
                        disabled=not st.session_state.points)
            right.button("🗑️ Reset", on_click=reset_prompts, width="stretch",
                         disabled=not st.session_state.points)
            n_pos = sum(st.session_state.labels)
            run = st.button("🔍 Jalankan segmentasi", type="primary", width="stretch",
                            disabled=not (n_pos and ckpt_ready))
            if not n_pos:
                st.caption("Tambahkan minimal satu titik positif.")
            ram = available_ram_gb()
            if ram is not None and not torch.cuda.is_available() and ram < MIN_FREE_RAM_GB \
                    and "embedded_id" not in st.session_state:
                st.warning(f"RAM tersedia hanya sekitar {ram:.1f} GB. {MODEL_LABEL} di CPU butuh sekitar "
                           f"{MIN_FREE_RAM_GB:.0f} GB; aplikasi bisa berhenti mendadak.")

        with canvas_col:
            value = streamlit_image_coordinates(
                make_canvas(rgb, st.session_state.points, st.session_state.labels),
                key=f"canvas_{image_id}_{st.session_state.canvas_nonce}",
                width="stretch", image_format="JPEG", jpeg_quality=92, cursor="crosshair",
            )

        # unix_time membedakan klik baru dari nilai lama yang tersimpan di komponen.
        if value and value["unix_time"] != st.session_state.last_click and value["width"]:
            st.session_state.last_click = value["unix_time"]
            x = min(width - 1, max(0, int(value["x"] * width / value["width"])))
            y = min(height - 1, max(0, int(value["y"] * height / value["height"])))
            st.session_state.points = st.session_state.points + [(x, y)]
            st.session_state.labels = st.session_state.labels + [1 if mode == MODE_POS else 0]
            st.session_state.result = None  # mask lama tidak sesuai prompt baru
            st.rerun()

        if run:
            try:
                with st.spinner("SAM sedang bekerja… di CPU bisa memakan waktu beberapa menit."):
                    start = time.perf_counter()
                    mask, score, device = run_segmentation(
                        rgb, image_id, st.session_state.points, st.session_state.labels)
                    st.session_state.result = {
                        "mask": mask, "score": score, "device": device,
                        "seconds": time.perf_counter() - start,
                    }
            except (MemoryError, RuntimeError) as err:
                st.session_state.pop("predictor", None)
                st.session_state.pop("embedded_id", None)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                text = str(err).lower()
                if isinstance(err, MemoryError) or "out of memory" in text or "allocate" in text:
                    st.error(f"Memori tidak cukup untuk {MODEL_LABEL}. Tutup aplikasi lain, gunakan citra "
                             "lebih kecil, atau pindah ke server dengan RAM/VRAM lebih besar.")
                else:
                    st.error(f"Segmentasi gagal: {err}")


def result_section(info, filename, result, gsd, gsd_source, alpha):
    rgb, mask = info["rgb"], result["mask"]
    pixels = int(mask.sum())
    area_m2 = None if gsd is None else pixels * gsd**2
    overlay = make_overlay(rgb, mask, alpha)
    nodata_pixels = 0 if info["nodata"] is None else int((mask & info["nodata"]).sum())

    with st.container(border=True):
        st.subheader("🗺️ 3 · Hasil segmentasi")
        st.markdown(
            '<div class="legend">'
            f'<span><i style="background:rgb{MASK_COLOR}"></i>Area tersegmentasi (mangrove)</span>'
            f'<span><i style="background:rgb{POS_COLOR}"></i>Titik positif</span>'
            f'<span><i style="background:rgb{NEG_COLOR}"></i>Titik negatif</span></div>',
            unsafe_allow_html=True,
        )
        left, right = st.columns(2)
        left.image(rgb, caption="Citra asli", width="stretch")
        right.image(overlay, caption="Overlay mask mangrove", width="stretch")

        if area_m2 is None:
            st.info("Isi **GSD** di sidebar untuk menghitung luas.")
        else:
            st.markdown(
                f'<div class="area-box">Estimasi luas: <b>{area_m2 / 10_000:,.4f} ha</b> '
                f"({area_m2:,.2f} m²)<br><small>{pixels:,} piksel × ({gsd:.4f} m)² · "
                f"GSD dari {gsd_source}</small></div>",
                unsafe_allow_html=True,
            )
        if nodata_pixels:
            st.warning(f"{nodata_pixels:,} piksel mask berada di area NoData dan ikut terhitung. "
                       "Tambahkan titik negatif di area tersebut.")

    with st.container(border=True):
        st.subheader("📊 4 · Ringkasan dan unduhan")
        points = st.session_state.points
        labels = st.session_state.labels
        stem = os.path.splitext(filename)[0]
        now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S WITA")
        report = {
            "waktu": now,
            "nama_file": filename,
            "lebar_px": rgb.shape[1],
            "tinggi_px": rgb.shape[0],
            "model": f"{MODEL_LABEL} ({os.path.splitext(CKPT_NAME)[0]})",
            "perangkat": result["device"],
            "waktu_proses_detik": round(result["seconds"], 1),
            "titik_positif": sum(labels),
            "titik_negatif": len(labels) - sum(labels),
            "prompt_x_y_label": "; ".join(f"({x},{y},{l})" for (x, y), l in zip(points, labels)),
            "piksel_mangrove": pixels,
            "piksel_mask_di_nodata": nodata_pixels,
            "gsd_m_per_piksel": gsd,
            "sumber_gsd": gsd_source,
            "luas_m2": None if area_m2 is None else round(area_m2, 4),
            "luas_ha": None if area_m2 is None else round(area_m2 / 10_000, 6),
            "crs": info["crs"] or "tidak tersedia",
            "predicted_iou_sam_bukan_akurasi": round(result["score"], 4),
        }
        shown = pd.DataFrame(
            [(k, "-" if v is None else str(v)) for k, v in report.items()
             if k != "predicted_iou_sam_bukan_akurasi"],
            columns=["Parameter", "Nilai"],
        )
        st.dataframe(shown, hide_index=True, width="stretch")

        cols = st.columns(4 if info["transform"] else 3)
        cols[0].download_button("⬇️ Mask (PNG)", png_bytes(mask.astype(np.uint8) * 255),
                                f"{stem}_mask.png", "image/png", width="stretch", on_click="ignore")
        cols[1].download_button("⬇️ Overlay (PNG)", png_bytes(overlay), f"{stem}_overlay.png",
                                "image/png", width="stretch", on_click="ignore")
        cols[2].download_button("⬇️ Laporan (CSV)",
                                pd.DataFrame([report]).to_csv(index=False).encode("utf-8-sig"),
                                f"{stem}_laporan.csv", "text/csv", width="stretch",
                                on_click="ignore", disabled=gsd is None)
        if info["transform"]:
            cols[3].download_button("⬇️ Mask (GeoTIFF)",
                                    geotiff_mask_bytes(mask, info["crs"], info["transform"]),
                                    f"{stem}_mask.tif", "image/tiff", width="stretch",
                                    on_click="ignore")


# --------------------------------------------------------------------------- #
# Program utama
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(page_title="Mangrove Monitoring Dashboard", page_icon="🌿", layout="wide")
    apply_theme()
    inject_css()
    render_header()
    cards = st.empty()
    st.session_state.setdefault("points", [])
    st.session_state.setdefault("labels", [])
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("last_click", None)
    st.session_state.setdefault("canvas_nonce", 0)
    st.session_state.setdefault("calib_points", [])
    st.session_state.setdefault("calib_nonce", 0)
    st.session_state.setdefault("calib_click", None)
    st.session_state.setdefault("calib_gsd", None)
    render_cards(cards, None, None, 0, 0)

    # Setelah gagal, unduhan hanya diulang lewat tombol, bukan di setiap klik.
    if st.session_state.get("ckpt_error") is None:
        try:
            ensure_checkpoint()
        except RuntimeError as err:
            st.session_state.ckpt_error = str(err)
    error = st.session_state.get("ckpt_error")
    ckpt_ready = error is None
    if error:
        st.error(f"{error}\n\nPeriksa koneksi internet dan ruang disk, lalu klik **Coba lagi**.")
        st.button("🔄 Coba lagi", on_click=lambda: st.session_state.pop("ckpt_error", None))

    loaded = input_section()
    gsd, gsd_source, alpha = sidebar(loaded)

    if loaded:
        info, filename, image_id = loaded
        calibration_section(info, image_id)
        prompt_section(info, image_id, ckpt_ready)
        if st.session_state.result is not None:
            result_section(info, filename, st.session_state.result, gsd, gsd_source, alpha)

    result = st.session_state.result
    n_pos = sum(st.session_state.labels)
    render_cards(cards, None if result is None else int(result["mask"].sum()), gsd,
                 n_pos, len(st.session_state.labels) - n_pos)


main()
