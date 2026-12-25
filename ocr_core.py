"""Logika inti OCR aksara Jawa tanpa dependensi model.

Modul ini hanya memakai pustaka standar Python. Tujuannya supaya urutan
deteksi dan konsistensi kelas bisa dites tanpa ultralytics, torch, atau
bobot YOLO. detect_yolo.py memakai fungsi di sini untuk mengubah keluaran
mentah model menjadi daftar deteksi yang terurut kiri ke kanan.
"""

# Urutan kelas hanacaraka. Indeks daftar ini adalah class id YOLO, jadi
# urutannya harus sama persis dengan javanese_dataset/classes.txt dan
# bagian names di javanese_dataset/hanacaraka.yaml.
HANACARAKA_CLASSES = [
    "ba", "ca", "da", "dha", "ga", "ha", "ja", "ka", "la", "ma",
    "na", "nga", "nya", "pa", "ra", "sa", "ta", "tha", "wa", "ya",
]

EXPECTED_CLASS_COUNT = 20


def build_detections(boxes, confidences, class_ids, class_names):
    """Ubah keluaran mentah model menjadi deteksi terurut kiri ke kanan.

    boxes: iterable kotak [x1, y1, x2, y2].
    confidences: iterable skor kepercayaan sejajar dengan boxes.
    class_ids: iterable class id sejajar dengan boxes.
    class_names: pemetaan class id ke nama kelas, misalnya result.names
        dari ultralytics.

    Urutan baca adalah x1 menaik. Sort Python stabil, jadi deteksi dengan
    x1 sama mempertahankan urutan keluaran model. Class id yang tidak ada
    di class_names memunculkan KeyError, sama seperti perilaku sebelumnya.
    """
    raw = list(zip(boxes, confidences, class_ids))
    raw.sort(key=lambda item: item[0][0])

    detections = []
    for box, confidence, class_id in raw:
        class_id = int(class_id)
        x1, y1, x2, y2 = (int(value) for value in box)
        detections.append({
            "class_id": class_id,
            "class_name": class_names[class_id],
            "confidence": float(confidence),
            "box": [x1, y1, x2, y2],
        })
    return detections


def character_sequence(detections):
    """Nama kelas dari deteksi, sesuai urutan baca."""
    return [det["class_name"] for det in detections]


def translated_text(detections):
    """Urutan kelas sebagai teks latin yang dipisah spasi."""
    return " ".join(character_sequence(detections))


def validate_class_names(names):
    """Periksa daftar nama kelas. Mengembalikan daftar masalah, kosong
    berarti valid: tepat 20 kelas, tidak ada yang kosong, tidak ada
    duplikat."""
    problems = []
    if len(names) != EXPECTED_CLASS_COUNT:
        problems.append(
            f"jumlah kelas {len(names)}, seharusnya {EXPECTED_CLASS_COUNT}"
        )
    seen = set()
    for name in names:
        if not name or not name.strip():
            problems.append("ada nama kelas kosong")
        elif name in seen:
            problems.append(f"kelas duplikat: {name}")
        seen.add(name)
    return problems
