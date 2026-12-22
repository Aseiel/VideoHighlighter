"""Custom detections that count only on a person (detection_backend)."""
from __future__ import annotations

import pytest

from modules.vision import detection_backend as db


class Fake:
    def __init__(self, names, found):
        self.class_names, self.found, self.calls = names, found, 0

    def detect(self, frame):
        self.calls += 1
        return list(self.found)


def det(name, *box, conf=0.5):
    return db.Detection(0, name, conf, *box)


PERSON = det("person", 100, 0, 200, 300)
COUCH = det("couch", 300, 100, 600, 300)


def names(general, custom):
    return [d.class_name for d in db.OnPeopleDetector(
        Fake(["person", "couch"], general), Fake(["badge"], custom)).detect(None)]


def test_a_find_on_a_person_stays_and_one_on_the_furniture_goes():
    on, off = det("badge", 120, 50, 160, 90), det("badge", 400, 150, 440, 190, conf=0.95)
    got = db.OnPeopleDetector(Fake(["person", "couch"], [PERSON, COUCH]),
                              Fake(["badge"], [on, off])).detect(None)
    assert got == [PERSON, COUCH, on]


@pytest.mark.parametrize("x1, kept", [(150, True), (179, True), (181, False), (200, False)])
def test_half_of_the_box_has_to_be_on_one_person(x1, kept):
    assert ("badge" in names([PERSON], [det("badge", x1, 50, x1 + 40, 90)])) is kept


def test_two_people_do_not_add_up():
    left, right = det("person", 0, 0, 40, 100), det("person", 60, 0, 100, 100)
    assert "badge" not in names([left, right], [det("badge", 0, 10, 100, 50)])


def test_with_nobody_there_the_custom_model_is_not_even_run():
    custom = Fake(["badge"], [det("badge", 0, 0, 10, 10)])
    assert db.OnPeopleDetector(Fake(["person"], [COUCH]), custom).detect(None) == [COUCH]
    assert custom.calls == 0


def test_an_empty_box_is_not_on_anyone():
    assert "badge" not in names([PERSON], [det("badge", 120, 50, 120, 90)])


@pytest.fixture
def built(monkeypatch, tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(db, "names_from_model", lambda p: ["badge"])
    monkeypatch.setattr(db, "load_class_names", lambda p: ["person"])
    monkeypatch.setattr(db, "find_default_yolox_ir", lambda prefer="large": "coco.xml")
    monkeypatch.setattr(db, "create_detector", lambda xml, names, **k: Fake(names, []))
    return lambda mode, path=str(model): db.build_object_detector(mode, path, log=lambda *_: None)


def test_the_mode_builds_it_and_mixed_is_unchanged(built):
    detector, classes = built("on_people")
    assert type(detector) is db.OnPeopleDetector and classes == ["person", "badge"]
    assert detector.class_names == ["person", "badge"]
    assert type(built("mixed")[0]) is db.MixedDetector


def test_it_asks_for_the_large_model_even_live(built, monkeypatch):
    asked = []
    monkeypatch.setattr(db, "find_default_yolox_ir",
                        lambda prefer="large": asked.append(prefer) or "coco.xml")
    for mode in ("on_people", "mixed"):
        db.build_object_detector(mode, __file__, default_prefer="small", log=lambda *_: None)
    assert asked == ["large", "small"]


def test_without_the_custom_model_the_general_one_is_used(built):
    detector, classes = built("on_people", "missing.onnx")
    assert classes == ["person"] and isinstance(detector, Fake)
