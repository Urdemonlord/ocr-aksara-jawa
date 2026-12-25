"""Logika inti OCR aksara Jawa tanpa dependensi model.

Modul ini hanya memakai pustaka standar Python. Tujuannya supaya urutan
deteksi dan konsistensi kelas bisa dites tanpa ultralytics, torch, atau
bobot YOLO. detect_yolo.py memakai fungsi di sini untuk mengubah keluaran
mentah model menjadi daftar deteksi yang terurut kiri ke kanan.
"""

from numbers import Integral, Real

# Urutan kelas hanacaraka. Indeks daftar ini adalah class id YOLO, jadi
# urutannya harus sama persis dengan javanese_dataset/classes.txt dan
# bagian names di javanese_dataset/hanacaraka.yaml.
HANACARAKA_CLASSES = [
    "ba", "ca", "da", "dha", "ga", "ha", "ja", "ka", "la", "ma",
    "na", "nga", "nya", "pa", "ra", "sa", "ta", "tha", "wa", "ya",
]

EXPECTED_CLASS_COUNT = 20


def _strict_class_id(class_id):
    """Kembalikan class id sebagai int, atau tolak dengan TypeError.

    bool ditolak walau turunan int, karena True bukan class id 1.
    Bilangan bulat dari numpy diterima lewat numbers.Integral, dan
    float bulat diterima karena keluaran model bisa berbentuk float.
    """
    if isinstance(class_id, bool):
        raise TypeError(f"class id harus bilangan bulat, dapat {class_id!r}")
    if isinstance(class_id, Integral):
        return int(class_id)
    if isinstance(class_id, Real) and float(class_id).is_integer():
        return int(class_id)
    raise TypeError(f"class id harus bilangan bulat, dapat {class_id!r}")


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
    Class id harus bilangan bulat: float bulat seperti 7.0 diterima,
    float non-bulat seperti 7.9 dan string seperti "7" ditolak dengan
    TypeError, bukan dipotong diam-diam menjadi kelas lain.
    """
    raw = list(zip(boxes, confidences, class_ids))
    raw.sort(key=lambda item: item[0][0])

    detections = []
    for box, confidence, class_id in raw:
        class_id = _strict_class_id(class_id)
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


def check_model_class_names(names):
    """Periksa nama kelas model sama persis dengan HANACARAKA_CLASSES.

    names boleh pemetaan class id ke nama seperti result.names dari
    ultralytics, atau daftar nama berurutan class id. Urutan yang
    bergeser membuat class id menunjuk aksara yang salah tanpa error,
    jadi ketidakcocokan apa pun memunculkan ValueError dengan rincian
    id yang beda. Mengembalikan daftar nama terurut kalau cocok.
    """
    if isinstance(names, dict):
        problems = []
        for class_id in names:
            if isinstance(class_id, bool) or not isinstance(class_id, Integral):
                problems.append(f"class id model bukan bilangan bulat: {class_id!r}")
        ordered = [names.get(class_id) for class_id in range(EXPECTED_CLASS_COUNT)]
        extra = sorted(
            class_id for class_id in names
            if isinstance(class_id, Integral)
            and not isinstance(class_id, bool)
            and not 0 <= class_id < EXPECTED_CLASS_COUNT
        )
        if extra:
            problems.append(f"class id model di luar 0..{EXPECTED_CLASS_COUNT - 1}: {extra}")
        missing = [i for i, name in enumerate(ordered) if name is None]
        if missing:
            problems.append(f"class id model hilang: {missing}")
    elif isinstance(names, (list, tuple)):
        problems = []
        ordered = list(names)
    else:
        raise ValueError(
            "nama kelas model tidak cocok: bentuknya harus pemetaan "
            f"class id ke nama atau daftar nama, dapat {type(names).__name__}"
        )

    if any(not isinstance(name, str) for name in ordered if name is not None):
        problems.append("ada nama kelas model yang bukan teks")
    else:
        problems.extend(validate_class_names(
            [name for name in ordered if name is not None]
        ))
    for class_id, (actual, expected) in enumerate(
        zip(ordered, HANACARAKA_CLASSES)
    ):
        if actual is not None and actual != expected:
            problems.append(
                f"id {class_id}: model {actual!r}, seharusnya {expected!r}"
            )
    if problems:
        raise ValueError(
            "nama kelas model tidak cocok dengan urutan hanacaraka: "
            + "; ".join(problems)
        )
    return ordered
