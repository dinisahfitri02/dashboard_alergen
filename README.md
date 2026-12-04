# Dashboard Streamlit — Deteksi Area Komposisi dan Identifikasi Alergen

Dashboard prototype dengan alur:
1. Faster R-CNN (Detectron2, ResNet-50 FPN) mendeteksi area `komposisi`.
2. Sistem memotong area berdasarkan bounding box.
3. PaddleOCR membaca teks pada crop.
4. Teks dinormalisasi dan dicocokkan dengan `allergens.json`.ls

## Struktur folder

```text
dashboard_streamlit_alergen/
├── app.py
├── config.json
├── config.yaml
├── allergens.json
├── requirements.txt
└── models/
    └── best.pth   # salin checkpoint sendiri ke sini
```

## Kesesuaian konfigurasi model

`config.yaml` yang disertakan berasal dari konfigurasi training yang diberikan. Konfigurasi tersebut menunjukkan:
- Meta-architecture: `GeneralizedRCNN`.
- Backbone: ResNet-50 dengan FPN.
- ROI head: `StandardROIHeads`.
- Jumlah kelas: `1`, yaitu `komposisi`.
- Format input: BGR.
- Ukuran sisi pendek pengujian: 640; sisi panjang maksimum: 1066.

Aplikasi memuat `config.yaml`, lalu mengganti `MODEL.WEIGHTS` dengan `models/best.pth`, perangkat dengan nilai `device` di `config.json`, dan threshold dengan `confidence`.

**Penting:** file `best.pth` tidak disertakan. Salin checkpoint hasil training Detectron2 ke `models/best.pth`. Pastikan checkpoint tersebut dibuat dengan konfigurasi/arsitektur yang sama.

## Instalasi

### Catatan kompatibilitas Detectron2

Detectron2 tidak menyediakan instalasi Windows native yang resmi dan sederhana seperti paket Python biasa. Untuk menjalankan aplikasi ini, gunakan lingkungan Linux yang kompatibel (misalnya Ubuntu/WSL2 atau Linux) dan pasang Detectron2 dari panduan instalasi resmi sesuai versi PyTorch, torchvision, CUDA, dan compiler yang digunakan.

Setelah lingkungan Python dan Detectron2 siap, pasang dependensi dashboard:

```bash
python -m pip install -r requirements.txt
```

Kemudian pastikan Detectron2 dapat diimpor:

```bash
python -c "import detectron2; print('Detectron2 siap')"
```

Jangan memasang versi PyTorch/torchvision yang berbeda secara sembarang dari pasangan yang dipakai untuk membangun Detectron2.

## Menjalankan dashboard

```bash
streamlit run app.py
```

Pilih **Ambil foto dari kamera** atau **Unggah foto**, lalu tekan **Proses gambar**.

## Pengaturan

Edit `config.json`:
- `model_path`: lokasi checkpoint Detectron2.
- `detectron2_config`: lokasi YAML konfigurasi training.
- `confidence`: threshold skor deteksi. Nilai awal `0.25` adalah nilai awal konfigurasi dashboard, bukan klaim threshold optimal hasil validasi.
- `device`: gunakan `cpu` atau `cuda`, sesuai lingkungan yang tersedia.

Contoh:
```json
{
  "model_path": "models/best.pth",
  "detectron2_config": "config.yaml",
  "confidence": 0.25,
  "device": "cpu"
}
```

## Catatan hasil

- OCR hanya dijalankan pada area yang terdeteksi sebagai komposisi.
- Jika tidak ada istilah yang cocok, aplikasi tidak menyimpulkan produk bebas alergen.
- Peringatan alergen di luar area yang terdeteksi, kontaminasi silang yang tidak tertulis, atau teks yang gagal dibaca OCR mungkin tidak terdeteksi.
- Hasil aplikasi merupakan prototype dan perlu diuji dengan foto kemasan yang bervariasi.
