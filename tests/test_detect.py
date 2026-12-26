import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import detect  # noqa: E402

BUS = ROOT / "samples" / "bus.jpg"


@pytest.fixture(scope="module")
def model():
    return detect.load_model(str(ROOT / "yolov8n.pt"))


def test_finds_the_bus_and_the_people(model):
    dets = detect.detect(model, BUS, conf=0.5)
    counts = detect.count_by_label(dets)
    assert counts.get("bus") == 1
    assert counts.get("person", 0) >= 3


def test_higher_threshold_never_gives_more_detections(model):
    low = detect.detect(model, BUS, conf=0.1)
    high = detect.detect(model, BUS, conf=0.7)
    assert len(high) <= len(low)
    assert all(d["confidence"] >= 0.7 for d in high)


def test_detection_format_and_order(model):
    dets = detect.detect(model, BUS)
    assert dets, "expected at least one detection"
    d = dets[0]
    assert set(d) == {"label", "confidence", "box"} and len(d["box"]) == 4
    confs = [x["confidence"] for x in dets]
    assert confs == sorted(confs, reverse=True)


def test_count_by_label_is_plain_counting():
    dets = [{"label": "cat"}, {"label": "dog"}, {"label": "cat"}]
    assert detect.count_by_label(dets) == {"cat": 2, "dog": 1}


def test_bad_inputs_are_rejected(model, tmp_path):
    with pytest.raises(FileNotFoundError):
        detect.detect(model, tmp_path / "missing.jpg")
    with pytest.raises(ValueError):
        detect.detect(model, BUS, conf=1.5)


def test_annotated_image_is_saved(model, tmp_path):
    out = detect.save_annotated(model, BUS, tmp_path)
    assert out.is_file() and out.stat().st_size > 10_000
