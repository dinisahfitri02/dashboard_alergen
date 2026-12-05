
import os
import sys
import json
import re
import unicodedata
import subprocess
import importlib.util
from pathlib import Path

os.environ["FLAGS_use_mkldnn"] = "0"

import torch
import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageDraw


@st.cache_resource
def install_detectron2():
    if importlib.util.find_spec("detectron2") is None:
        st.warning("Sedang memasang Detectron2. Mohon tunggu...")

        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            "git+https://github.com/facebookresearch/detectron2.git@v0.6"
        ])

    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    return get_cfg, DefaultPredictor

get_cfg, DefaultPredictor = install_detectron2()

# Menentukan lokasi konfigurasi dan model.
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
ALLERGEN_PATH = BASE_DIR / "allergens.json"

# Membaca kamus alergen yang disamakan dengan notebook eksperimen.
with open(ALLERGEN_PATH, "r", encoding="utf-8") as file:
    ALLERGENS = json.load(file)

# Mengatur tampilan dasar dashboard.
st.set_page_config(
    page_title="Deteksi Komposisi dan Alergen",
    page_icon="🔎",
    layout="wide"
)

st.title("Deteksi Area Komposisi dan Identifikasi Alergen")
st.caption(
    "Prototype menggunakan Faster R-CNN (Detectron2) untuk mendeteksi area komposisi, "
    "PaddleOCR untuk membaca teks, dan pencocokan istilah untuk mengenali alergen."
)

# Menampilkan informasi bahwa model yang digunakan masih model sementara.
st.info(
    "Model deteksi menggunakan checkpoint Faster R-CNN Detectron2. "
)

# Memastikan file model tersedia sebelum dashboard digunakan.
if not MODEL_PATH.exists():
    st.error(
        f"File model tidak ditemukan: {MODEL_PATH}. "
        "Letakkan best.pth di folder models sesuai konfigurasi."
    )
    st.stop()

if not DETECTRON2_CONFIG_PATH.exists():
    st.error(f"File konfigurasi Detectron2 tidak ditemukan: {DETECTRON2_CONFIG_PATH}")
    st.stop()

# Memuat konfigurasi dan checkpoint Faster R-CNN Detectron2 satu kali.
@st.cache_resource
def load_detector(config_path, model_path, confidence, device):
    cfg = get_cfg()
    cfg.merge_from_file(str(config_path))
    cfg.MODEL.WEIGHTS = str(model_path)
    cfg.MODEL.DEVICE = device
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = float(confidence)
    return DefaultPredictor(cfg)

# Memuat PaddleOCR dengan menonaktifkan OneDNN untuk menghindari error convolution.
@st.cache_resource
def load_ocr():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        use_angle_cls=True,
        lang="en",
        show_log=False,
        enable_mkldnn=False
    )

# Menyiapkan model deteksi dan OCR.
detector = load_detector(DETECTRON2_CONFIG_PATH, MODEL_PATH, CONFIDENCE, DEVICE)

# Menormalisasi teks dengan aturan yang sama seperti notebook.
def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[^\w\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# Mencari istilah alergen berdasarkan kata atau frasa utuh.
def find_allergens(text):
    normalized = normalize_text(text)
    print("\n=== DEBUG MATCHING ===")
    print("Teks asli:", repr(text))
    print("Teks normalisasi:", repr(normalized))
    found = []
    evidence = []

    for category, terms in ALLERGENS.items():
        hits = [
            term for term in terms
            if re.search(
                r"(?<!\w)" + re.escape(normalize_text(term)) + r"(?!\w)",
                normalized
            )
        ]
        if hits:
            found.append(category)
            evidence.append({"kategori": category, "istilah": hits})
    print("Kategori ditemukan:", found)
    print("Bukti pencocokan:", evidence)
    return found, evidence

# Mengubah hasil tangkapan atau unggahan menjadi gambar OpenCV.
def read_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    return image_rgb, image_bgr

# Menjalankan Faster R-CNN Detectron2 dan mengambil bounding box kelas komposisi.
def detect_composition(image_bgr):
    outputs = detector(image_bgr)
    instances = outputs["instances"].to("cpu")
    boxes = []

    if len(instances) == 0:
        return boxes

    pred_boxes = instances.pred_boxes.tensor.numpy()
    scores = instances.scores.numpy()
    classes = instances.pred_classes.numpy()

    # Dataset pada config.yaml hanya memiliki satu kelas: komposisi (kelas 0).
    for box, score, class_id in zip(pred_boxes, scores, classes):
        if int(class_id) != 0 or float(score) < CONFIDENCE:
            continue
        x1, y1, x2, y2 = np.round(box).astype(int).tolist()
        boxes.append((x1, y1, x2, y2, float(score)))

    return boxes

# Memotong area hasil deteksi agar OCR hanya membaca bagian komposisi.
def crop_detected_regions(image_bgr, boxes, pad=0.02, min_sisi=640):
    height, width = image_bgr.shape[:2]
    crops = []

    for index, (x1, y1, x2, y2, score) in enumerate(boxes, start=1):
        px = (x2 - x1) * pad
        py = (y2 - y1) * pad

        x1 = int(max(0, x1 - px))
        y1 = int(max(0, y1 - py))
        x2 = int(min(width, x2 + px))
        y2 = int(min(height, y2 + py))

        if x2 <= x1 or y2 <= y1:
            continue

        crop = image_bgr[y1:y2, x1:x2]

        if crop.size and min(crop.shape[:2]) < min_sisi:
            scale = min_sisi / min(crop.shape[:2])
            crop = cv2.resize(
                crop,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC
            )

        if crop.size > 0:
            crops.append({
                "nomor": index,
                "crop": crop,
                "confidence": score
            })

    return crops

# Membaca teks dari setiap crop menggunakan PaddleOCR sesuai notebook.
def extract_text(crops):
    ocr = load_ocr()
    all_texts = []
    crop_results = []

    for item in crops:
        result = ocr.ocr(item["crop"], cls=True)
        lines = []

        if result and result[0]:
            for line in result[0]:
                lines.append(line[1][0])

        crop_text = " ".join(lines)
        print(f"\n=== OCR AREA {item['nomor']} ===")
        print("Teks OCR:", repr(crop_text))
        all_texts.append(crop_text)
        crop_results.append({
            "nomor": item["nomor"],
            "teks": crop_text,
            "confidence_deteksi": item["confidence"],
            "gambar": item["crop"]
        })

    return " ".join(all_texts).strip(), crop_results

# Membuat salinan gambar dengan bounding box dan confidence deteksi.
def draw_boxes(image_rgb, boxes):
    output = Image.fromarray(image_rgb.copy())
    draw = ImageDraw.Draw(output)

    for x1, y1, x2, y2, score in boxes:
        draw.rectangle((x1, y1, x2, y2), outline="red", width=4)
        draw.text((x1, max(0, y1 - 22)), f"Komposisi {score:.2f}", fill="red")

    return output

# Memilih sumber gambar: kamera langsung atau unggah file.
source_choice = st.radio(
    "Pilih sumber gambar",
    ["Ambil foto dari kamera", "Unggah foto"],
    horizontal=True
)

uploaded_image = None

if source_choice == "Ambil foto dari kamera":
    st.write("Arahkan kamera ke label komposisi, lalu tekan tombol ambil foto.")
    uploaded_image = st.camera_input("Ambil foto kemasan makanan")
else:
    uploaded_image = st.file_uploader(
        "Pilih gambar kemasan makanan",
        type=["jpg", "jpeg", "png"]
    )

# Menjalankan deteksi, OCR, dan pencocokan setelah gambar tersedia.
if uploaded_image is not None:
    image_rgb, image_bgr = read_image(uploaded_image)

    st.subheader("Gambar masukan")
    st.image(image_rgb, caption="Gambar yang akan dianalisis", use_container_width=True)

    if st.button("Proses gambar", type="primary"):
        with st.spinner("Mendeteksi area komposisi..."):
            boxes = detect_composition(image_bgr)

        if not boxes:
            st.warning(
                "Area komposisi belum berhasil dideteksi. "
                "Coba ambil foto dengan pencahayaan lebih baik dan label terlihat jelas."
            )
        else:
            st.success(f"Ditemukan {len(boxes)} area komposisi.")

            # Menampilkan gambar dengan bounding box hasil deteksi.
            st.subheader("Hasil deteksi area komposisi")
            st.image(
                draw_boxes(image_rgb, boxes),
                caption="Bounding box hasil deteksi Faster R-CNN",
                use_container_width=True
            )

            # Memotong area komposisi dan menjalankan OCR pada setiap crop.
            crops = crop_detected_regions(image_bgr, boxes)
            with st.spinner("Membaca teks komposisi menggunakan PaddleOCR..."):
                extracted_text, crop_results = extract_text(crops)

            st.subheader("Teks hasil PaddleOCR")
            if extracted_text:
                st.text_area(
                    "Teks komposisi yang terbaca",
                    value=extracted_text,
                    height=180
                )
            else:
                st.warning("OCR belum berhasil membaca teks dari area yang terdeteksi.")

            # Mencocokkan teks OCR dengan daftar istilah alergen.
            categories, evidence = find_allergens(extracted_text)

            st.subheader("Hasil identifikasi alergen")
            if categories:
                st.warning("Ditemukan istilah yang cocok dengan kamus alergen.")
                for item in evidence:
                    st.markdown(
                        f"- **{item['kategori']}** — istilah terdeteksi: "
                        f"{', '.join(item['istilah'])}"
                    )
            else:
                st.info(
                    "Tidak ditemukan istilah alergen yang cocok pada teks yang berhasil dibaca. "
                    "Hasil ini bukan bukti bahwa produk bebas alergen."
                )

            # Menampilkan crop agar pengguna dapat memeriksa bagian yang dibaca OCR.
            with st.expander("Lihat potongan area yang diproses"):
                for item in crop_results:
                    st.write(
                        f"Area {item['nomor']} — confidence deteksi: "
                        f"{item['confidence_deteksi']:.3f}"
                    )
                    st.image(
                        cv2.cvtColor(item["gambar"], cv2.COLOR_BGR2RGB),
                        caption=f"Crop area komposisi {item['nomor']}",
                        use_container_width=True
                    )
                    st.caption(item["teks"] if item["teks"] else "Tidak ada teks terbaca.")

# Menampilkan batasan prototype agar hasil tidak disalahartikan.
st.divider()
st.caption(
    "Catatan: sistem menggunakan Faster R-CNN Detectron2 dan hanya memeriksa teks pada area komposisi yang berhasil dideteksi. "
    "Peringatan alergen di luar area tersebut, kontaminasi silang yang tidak tertulis, "
    "atau informasi yang gagal dibaca OCR mungkin tidak terdeteksi. "
    "Hasil prototype bukan jaminan produk bebas alergen."
)
