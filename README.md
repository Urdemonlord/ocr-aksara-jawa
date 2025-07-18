# OCR Aksara Jawa dengan YOLOv8

Proyek ini mengimplementasikan sistem OCR (Optical Character Recognition) untuk mendeteksi dan mengenali aksara Jawa menggunakan model deep learning YOLOv8. Sistem ini menyediakan antarmuka web interaktif dengan Gradio untuk memudahkan penggunaan.

## Performa Model

Model YOLOv8 yang dilatih mencapai performa sebagai berikut:
- **Precision**: 90.5%
- **Recall**: 86.3%
- **mAP50**: 94.7%
- **mAP50-95**: 69.5%

## Prasyarat

Pastikan semua dependensi terinstall:

```bash
pip install -r requirements_yolo.txt
```

Dependensi utama meliputi:
- ultralytics==8.3.167
- torch
- gradio
- opencv-python
- matplotlib
- seaborn
- numpy

## Cara Menggunakan

### 1. Training Model YOLOv8

Untuk melatih model pada dataset aksara Jawa:

```bash
python train_yolo.py --model-size small --epochs 30 --batch-size 8 --img-size 640
```

Parameter yang dapat disesuaikan:
- `--model-size`: nano, small, medium, large, atau xlarge
- `--epochs`: jumlah epoch untuk training
- `--batch-size`: ukuran batch
- `--img-size`: resolusi gambar untuk training
- `--device`: device untuk training (cpu, 0, 0,1,2,3, dll.)

### 2. Menjalankan Deteksi pada Gambar

Untuk mendeteksi aksara Jawa pada gambar:

```bash
python detect_yolo.py --source path/to/image.jpg --conf 0.25
```

### 3. Menjalankan UI Gradio

Setelah model dilatih (atau menggunakan model pre-trained), jalankan aplikasi Gradio:

```bash
python app_yolo.py
```

Ini akan memulai server web lokal dan memberikan URL untuk mengakses UI OCR (biasanya http://127.0.0.1:7860).

## Struktur Dataset

Dataset aksara Jawa diorganisir dalam struktur format YOLO:

```
javanese_dataset/
├── images/
│   └── train/
│       ├── img001.jpg
│       └── ...
├── labels/
│   └── train/
│       ├── img001.txt
│       └── ...
├── classes.txt
└── hanacaraka.yaml
```

File konfigurasi `hanacaraka.yaml` mengikuti format:
```yaml
path: C:/Users/click/ocr-model/javanese_dataset
train: images/train
val: images/train
nc: 20
names:
  0: ba
  1: ca
  # ... dan seterusnya
```

## Struktur Proyek

```
ocr-model/
├── train_yolo.py         # Script untuk melatih model
├── detect_yolo.py        # Script untuk melakukan deteksi
├── app_yolo.py           # Aplikasi Gradio UI
├── best_model.pt         # Model terlatih terbaik
├── requirements_yolo.txt # Dependensi
├── javanese_dataset/     # Dataset
├── example_images/       # Contoh gambar untuk pengujian
└── runs/                 # Hasil training
    └── detect/
        └── aksara_jawa3/ # Hasil eksperimen terbaru
```

## Visualisasi

Proyek ini menyertakan visualisasi performa model:
- `aksara_jawa_model_metrics.png`: Grafik precision/recall dan mAP untuk setiap karakter
- `aksara_jawa_metrics_heatmap.png`: Heatmap performa model
- `aksara_jawa_radar_chart.png`: Radar chart performa keseluruhan
- `ocr_app_architecture.png`: Arsitektur aplikasi OCR
- `yolov8_architecture.png`: Arsitektur model YOLOv8

## Tips untuk Hasil Terbaik

- Gunakan gambar dengan pencahayaan yang baik
- Pastikan aksara terlihat jelas dengan kontras yang baik
- Sesuaikan confidence threshold (--conf) untuk menyeimbangkan deteksi palsu vs missed detection
- Untuk aksara yang sulit dideteksi (seperti 'la' dan 'nga'), pertimbangkan augmentasi data tambahan
