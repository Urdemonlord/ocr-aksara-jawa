"""Konsistensi 20 kelas antara kode, classes.txt, hanacaraka.yaml, dan
label dataset. Kalau urutan kelas bergeser di satu tempat, class id YOLO
menunjuk aksara yang salah tanpa error apa pun. Tes ini menangkap itu."""

import re
from pathlib import Path

from ocr_core import HANACARAKA_CLASSES, validate_class_names

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "javanese_dataset"


def read_classes_txt():
    text = (DATASET / "classes.txt").read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def read_yaml_names():
    """Baca bagian names dan nc dari hanacaraka.yaml tanpa PyYAML, supaya
    CI tidak perlu dependensi tambahan. Format file ini tetap: baris
    '  <id>: <nama>' di bawah 'names:' dan satu baris 'nc: <angka>'."""
    names = {}
    nc = None
    in_names = False
    for line in (DATASET / "hanacaraka.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("names:"):
            in_names = True
            continue
        if in_names:
            match = re.match(r"\s+(\d+):\s*(\S+)\s*$", line)
            if match:
                names[int(match.group(1))] = match.group(2)
                continue
            in_names = False
        match = re.match(r"nc:\s*(\d+)\s*$", line)
        if match:
            nc = int(match.group(1))
    return names, nc


def test_classes_txt_matches_core_order():
    classes = read_classes_txt()
    assert classes == HANACARAKA_CLASSES
    assert validate_class_names(classes) == []


def test_yaml_names_match_classes_txt():
    names, nc = read_yaml_names()
    assert nc == 20
    assert [names[i] for i in range(20)] == read_classes_txt()


def test_every_label_class_id_is_known():
    seen_ids = set()
    label_files = sorted(DATASET.glob("labels/*/*.txt"))
    assert label_files, "tidak ada file label dataset"
    for path in label_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            assert len(parts) == 5, f"{path.name}: baris label bukan 5 kolom"
            class_id = int(parts[0])
            assert 0 <= class_id < 20, f"{path.name}: class id {class_id}"
            coords = [float(value) for value in parts[1:]]
            assert all(0.0 <= c <= 1.0 for c in coords), (
                f"{path.name}: koordinat di luar 0..1"
            )
            seen_ids.add(class_id)
    assert seen_ids == set(range(20)), "ada kelas tanpa contoh label"


def test_images_and_labels_pair_up():
    for split in ("train", "val"):
        images = {p.stem for p in (DATASET / "images" / split).iterdir()}
        labels = {p.stem for p in (DATASET / "labels" / split).iterdir()}
        assert images, f"split {split} tidak punya gambar"
        assert images == labels, f"split {split}: gambar dan label tidak pas"
