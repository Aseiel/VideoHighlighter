"""Reading an RF-DETR export (detection_backend.RfDetrDetector).

The model here is a stand-in with a fixed answer, run by the real OpenVINO on
the CPU, borrowed through conftest's ``real_libs``.
"""
from __future__ import annotations

import numpy as np
import pytest

from modules.vision import detection_backend as db

NAMES = ["alpha", "beta"]
SIDE = 32


def _save(path, *outs):
    """A model that answers ``outs`` whatever it is shown."""
    import openvino as ov
    from openvino import opset13 as ops
    x = ops.parameter(ov.PartialShape([1, 3, SIDE, SIDE]), ov.Type.f32, name="images")
    zero = ops.multiply(ops.reduce_mean(x, ops.constant(np.array([0, 1, 2, 3])), False),
                        ops.constant(np.float32(0)))
    results = [ops.add(ops.constant(np.asarray(o, np.float32)), zero) for o in outs]
    xml = str(path / "fixed.xml")
    ov.save_model(ov.Model(results, [x], "fixed"), xml, compress_to_fp16=False)
    return xml


def _logit(p):
    return float(np.log(p / (1 - p)))


def _answer(*finds, slots=6):
    """``finds``: (cx, cy, w, h), [score per class..., score of the last column]."""
    boxes = np.zeros((1, slots, 4))
    logits = np.full((1, slots, len(NAMES) + 1), -9.0)
    for i, (box, scores) in enumerate(finds):
        boxes[0, i], logits[0, i] = box, [_logit(s) for s in scores]
    return boxes, logits


def _detect(tmp_path, *finds, thr=0.3, frame=(100, 400, 3)):
    det = db.create_detector(_save(tmp_path, *_answer(*finds)), NAMES, device="CPU", score_thr=thr)
    assert type(det) is db.RfDetrDetector and det.input_size == (SIDE, SIDE)
    return det.detect(np.zeros(frame, np.uint8))


def test_a_box_comes_back_in_the_pixels_of_a_wide_frame(real_libs, tmp_path):
    (d,) = _detect(tmp_path, ((0.5, 0.5, 0.25, 0.5), (0.01, 0.8, 0.01)))
    assert (d.class_id, d.class_name) == (1, "beta")
    assert d.confidence == pytest.approx(0.8, abs=1e-4)
    # Stretched to the model's square, so each side has its own scale.
    assert [d.x1, d.y1, d.x2, d.y2] == pytest.approx([150, 25, 250, 75], abs=1e-2)


def test_the_last_column_is_not_a_class(real_libs, tmp_path):
    assert _detect(tmp_path, ((0.5, 0.5, 0.2, 0.2), (0.01, 0.01, 0.99))) == []


def test_strongest_first_and_one_find_may_carry_two_classes(real_libs, tmp_path):
    got = _detect(tmp_path, ((0.2, 0.5, 0.1, 0.1), (0.6, 0.4, 0.01)),
                  ((0.7, 0.5, 0.1, 0.1), (0.9, 0.01, 0.01)))
    assert [(d.class_name, round(d.confidence, 2)) for d in got] == [
        ("alpha", 0.9), ("alpha", 0.6), ("beta", 0.4)]


def test_the_confidence_level_is_kept(real_libs, tmp_path):
    finds = ((0.2, 0.5, 0.1, 0.1), (0.6, 0.4, 0.01)),
    assert len(_detect(tmp_path, *finds, thr=0.5)) == 1


def test_the_picture_goes_in_as_scaled_rgb(real_libs, tmp_path):
    det = db.create_detector(_save(tmp_path, *_answer()), NAMES, device="CPU")
    frame = np.zeros((10, 20, 3), np.uint8)
    frame[..., 2] = 255                                   # red, in OpenCV's order
    blob = det._preprocess(frame)
    assert blob.shape == (1, 3, SIDE, SIDE) and blob.dtype == np.float32
    assert blob[0, :, 0, 0] == pytest.approx(
        [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225], abs=1e-5)


@pytest.mark.parametrize("shapes, cls", [
    ([(1, 84, 7)], "YoloxOpenVINODetector"),
    ([(1, 6, 84)], "ModernYoloOnnxDetector"),
    ([(1, 6, 84), (1, 32, 8)], "ModernYoloOnnxDetector"),     # a second, unrelated output
    ([(1, 300, 4), (1, 300, 6)], "RfDetrDetector"),
    ([(1, 300, 4), (1, 300, 4)], "RfDetrDetector"),           # three classes: both end in 4
])
def test_each_export_gets_its_own_reader(real_libs, tmp_path, shapes, cls):
    xml = _save(tmp_path, *(np.zeros(s) for s in shapes))
    assert type(db.create_detector(xml, NAMES, device="CPU")).__name__ == cls
