"""Tes logika inti OCR. Tanpa ultralytics, torch, atau bobot YOLO."""

import pytest

from ocr_core import (
    EXPECTED_CLASS_COUNT,
    HANACARAKA_CLASSES,
    build_detections,
    character_sequence,
    check_model_class_names,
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


def test_non_integral_float_class_id_rejected():
    with pytest.raises(TypeError):
        build_detections([[0, 0, 10, 10]], [0.5], [7.9], NAMES)


def test_string_class_id_rejected():
    with pytest.raises(TypeError):
        build_detections([[0, 0, 10, 10]], [0.5], ["7"], NAMES)


def test_bool_class_id_rejected():
    with pytest.raises(TypeError):
        build_detections([[0, 0, 10, 10]], [0.5], [True], NAMES)


def test_integral_float_class_id_accepted():
    detections = build_detections([[0, 0, 10, 10]], [0.5], [7.0], NAMES)
    assert detections[0]["class_id"] == 7
    assert detections[0]["class_name"] == "ka"


def test_check_model_names_accepts_dict_and_list():
    assert check_model_class_names(NAMES) == HANACARAKA_CLASSES
    assert check_model_class_names(list(HANACARAKA_CLASSES)) == HANACARAKA_CLASSES


def test_check_model_names_rejects_shifted_order():
    shifted = dict(NAMES)
    shifted[0], shifted[1] = shifted[1], shifted[0]
    with pytest.raises(ValueError, match="tidak cocok"):
        check_model_class_names(shifted)


def test_check_model_names_rejects_missing_and_extra_id():
    missing = dict(NAMES)
    del missing[19]
    with pytest.raises(ValueError, match="hilang"):
        check_model_class_names(missing)
    extra = dict(NAMES)
    extra[20] = "extra"
    with pytest.raises(ValueError, match="di luar"):
        check_model_class_names(extra)


def test_check_model_names_rejects_wrong_count_list():
    with pytest.raises(ValueError, match="tidak cocok"):
        check_model_class_names(HANACARAKA_CLASSES[:-1])
