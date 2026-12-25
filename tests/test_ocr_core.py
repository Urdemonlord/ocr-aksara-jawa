"""Tes logika inti OCR. Tanpa ultralytics, torch, atau bobot YOLO."""

import pytest

from ocr_core import (
    EXPECTED_CLASS_COUNT,
    HANACARAKA_CLASSES,
    build_detections,
    character_sequence,
    translated_text,
    validate_class_names,
)

NAMES = dict(enumerate(HANACARAKA_CLASSES))


def test_hanacaraka_has_20_classes_in_order():
    assert EXPECTED_CLASS_COUNT == 20
    assert HANACARAKA_CLASSES == [
        "ba", "ca", "da", "dha", "ga", "ha", "ja", "ka", "la", "ma",
        "na", "nga", "nya", "pa", "ra", "sa", "ta", "tha", "wa", "ya",
    ]


def test_detections_sorted_left_to_right():
    boxes = [[300, 10, 340, 60], [50, 10, 90, 60], [180, 10, 220, 60]]
    confs = [0.9, 0.8, 0.7]
    cls_ids = [7, 0, 10]  # ka, ba, na dalam urutan keluaran model

    detections = build_detections(boxes, confs, cls_ids, NAMES)

    assert character_sequence(detections) == ["ba", "na", "ka"]
    assert [det["box"][0] for det in detections] == [50, 180, 300]
    # Skor kepercayaan ikut pindah bersama kotaknya.
    assert [det["confidence"] for det in detections] == [0.8, 0.7, 0.9]


def test_equal_x_keeps_model_order():
    boxes = [[100, 80, 140, 120], [100, 10, 140, 50]]
    detections = build_detections(boxes, [0.9, 0.9], [1, 2], NAMES)
    assert character_sequence(detections) == ["ca", "da"]


def test_detection_fields_and_types():
    detections = build_detections(
        [[10.9, 20.1, 60.5, 80.99]], [0.876], [11], NAMES
    )
    assert detections == [{
        "class_id": 11,
        "class_name": "nga",
        "confidence": 0.876,
        "box": [10, 20, 60, 80],
    }]
    assert isinstance(detections[0]["class_id"], int)
    assert isinstance(detections[0]["confidence"], float)
    assert all(isinstance(v, int) for v in detections[0]["box"])


def test_empty_detections():
    assert build_detections([], [], [], NAMES) == []
    assert character_sequence([]) == []
    assert translated_text([]) == ""


def test_unknown_class_id_raises():
    with pytest.raises(KeyError):
        build_detections([[0, 0, 10, 10]], [0.5], [20], NAMES)


def test_translated_text_joins_with_space():
    boxes = [[0, 0, 40, 50], [50, 0, 90, 50], [100, 0, 140, 50]]
    detections = build_detections(boxes, [0.9, 0.9, 0.9], [5, 14, 7], NAMES)
    assert translated_text(detections) == "ha ra ka"


def test_validate_accepts_hanacaraka():
    assert validate_class_names(HANACARAKA_CLASSES) == []


def test_validate_rejects_wrong_count():
    problems = validate_class_names(HANACARAKA_CLASSES[:-1])
    assert len(problems) == 1
    assert "19" in problems[0]


def test_validate_rejects_duplicate_and_empty():
    names = list(HANACARAKA_CLASSES)
    names[1] = names[0]
    names[2] = ""
    problems = validate_class_names(names)
    assert any("duplikat" in p for p in problems)
    assert any("kosong" in p for p in problems)
