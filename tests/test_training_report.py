"""The health check of a label set, the confusion matrix, and whole-video hold-out."""
from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from modules.vision.label_store import LabelledBox, segments, source_of, split_by_source
from modules.vision.training_report import (
    BAD, NOTHING, OK, Picture, findings, from_dataset, from_labeler_folder, health,
    summarise, tally, write_html,
)


def _names(result, level=None):
    return [c["name"] for c in result["checks"] if level in (None, c["level"])]


def _box(name, i, size=None):
    w = size or 0.1 + (i % 40) / 400
    return (name, 0.1, 0.1, w, w)


def _good():
    """Two classes, twelve videos, drawn boxes, empties, whole videos held back."""
    out = []
    for v in range(12):
        split = "val" if v < 2 else "train"
        for i in range(40):
            out.append(Picture(f"film{v}", [_box("cat" if i % 2 else "dog", i + v)], split))
        out += [Picture(f"film{v}", [], split) for _ in range(4)]
    return out


# ── health ───────────────────────────────────────────────────────────────

def test_a_good_set_passes():
    assert health(_good())["level"] == OK


def test_no_labels_is_said_not_crashed_on():
    assert health([])["level"] == BAD


def test_no_empty_pictures_is_a_fault():
    assert "No empty pictures" in _names(health([p for p in _good() if p.boxes]), BAD)


def test_clicks_turned_into_boxes_are_noticed():
    pictures = [Picture(f"f{i % 12}", [_box("cat", i, size=0.12)]) for i in range(60)]
    assert "Boxes are all one size" in _names(health(pictures), BAD)


def test_classes_always_marked_together_are_noticed():
    pictures = [Picture(f"f{i % 12}", [_box("cat", i), _box("dog", i)]) for i in range(60)]
    assert "cat and dog are nearly always marked together" in _names(health(pictures))
    assert not any("together" in n for n in _names(health(_good())))


def test_checking_on_videos_it_trained_on_is_noticed():
    pictures = _good()
    for p in pictures:
        p.source = "one film"
    assert "The check is too easy" in _names(health(pictures), BAD)


# ── confusion ────────────────────────────────────────────────────────────

def test_a_wrong_name_is_a_mix_up_not_a_miss_and_a_false_find():
    assert tally([("dog", 0, 0, 10, 10)], [("cat", 0, 0, 10, 10)]) == [("dog", "cat")]


def test_finds_on_nothing_and_misses():
    got = tally([("cat", 0, 0, 10, 10)], [("cat", 50, 50, 60, 60)])
    assert sorted(got) == [("cat", NOTHING), (NOTHING, "cat")]


def test_each_marked_thing_is_claimed_once():
    twice = [("cat", 0, 0, 10, 10), ("cat", 0, 0, 10, 9)]
    assert Counter(tally(twice, [("cat", 0, 0, 10, 10)])) == {("cat", "cat"): 1,
                                                             ("cat", NOTHING): 1}


def test_the_right_name_wins_a_tie():
    found = [("dog", 0, 0, 10, 10), ("cat", 0, 0, 10, 10)]
    assert ("cat", "cat") in tally(found, [("cat", 0, 0, 10, 10)])


def test_summary_and_sentences():
    conf = summarise(Counter({("cat", "cat"): 6, ("dog", "cat"): 2, (NOTHING, "cat"): 2,
                              ("cat", NOTHING): 6}), ["cat", "dog"], pictures=5)
    cat, dog = conf["classes"]
    assert (cat["recall"], cat["precision"]) == (0.6, 0.5)
    assert dog["recall"] is None and dog["precision"] == 0
    text = findings(conf)
    assert text[0].startswith("Found 6 things where nothing was marked")
    assert any("Called cat" in t for t in text)


def test_the_page_escapes_what_the_user_typed(tmp_path):
    name = "<script>x"
    conf = summarise(Counter({(name, name): 1}), [name], pictures=1)
    path = write_html(str(tmp_path / "r.html"),
                      health([Picture("f", [_box(name, 1)])]), conf)
    assert "<script>" not in open(path, encoding="utf-8").read()


# ── reading ──────────────────────────────────────────────────────────────

def test_a_dataset_folder_is_read_with_its_videos(tmp_path):
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "val.json").write_text(json.dumps({
        "images": [{"id": 1, "file_name": "v001__00005000_000001250.jpg",
                    "width": 200, "height": 100}],
        "annotations": [{"image_id": 1, "category_id": 1, "bbox": [20, 10, 40, 50]}],
        "categories": [{"id": 1, "name": "cat"}]}), encoding="utf-8")
    [picture] = from_dataset(str(tmp_path))
    assert (picture.source, picture.split) == ("v001", "val")
    assert picture.boxes == [("cat", 0.1, 0.1, 0.2, 0.5)]


def test_labeller_exports_are_read_and_other_json_skipped(tmp_path):
    export = {"video": "a_highlight_1.mp4", "fps": 30, "frame_width": 100,
              "frame_height": 100, "keyframes": [{"frame": 3, "points": {"cat": [50, 50]}}]}
    for name in ("one.json", "two.json"):           # the same frame, exported twice
        (tmp_path / name).write_text(json.dumps(export), encoding="utf-8")
    (tmp_path / "other.json").write_text("[1, 2]", encoding="utf-8")
    [picture] = from_labeler_folder(str(tmp_path))
    assert picture.source == "a" and len(picture.boxes) == 1


# ── holding back whole videos ────────────────────────────────────────────

def _labels(films, name="cat", per=10):
    return [LabelledBox(video=f"{f}_highlight_{i}.mp4", time=float(i), class_name=name,
                        box=(0, 0, .1, .1), verdict="accepted")
            for f in films for i in range(per)]


def test_source_of_a_clip_and_of_a_taught_sample():
    assert source_of("D:/x/holiday_highlight_temp_3.mp4") == "holiday"
    assert source_of("v012__00005000.mp4") == "v012"


def test_whole_videos_are_held_back():
    train, val = split_by_source(segments(_labels("abcdefghij")))
    side = [{source_of(b.video) for g in part for b in g} for part in (train, val)]
    assert side[1] and not side[0] & side[1]


def test_the_only_video_of_a_class_is_never_held_back():
    boxes = _labels("abcdefgh") + _labels("z", name="rare", per=3)
    for seed in range(20):
        _, val = split_by_source(segments(boxes), seed=seed)
        assert "rare" not in {b.class_name for g in val for b in g}


def test_few_videos_still_get_a_check_set():
    _, val = split_by_source(segments(_labels("ab")))
    assert val


# ── a finished run ───────────────────────────────────────────────────────

def test_a_run_leaves_a_report(tmp_path):
    np = pytest.importorskip("numpy")
    from modules.vision import training_report as tr
    (tmp_path / "annotations").mkdir()
    (tmp_path / "val").mkdir()
    (tmp_path / "annotations" / "val.json").write_text(json.dumps({
        "images": [{"id": i, "file_name": f"a_{i:09d}.jpg", "width": 100, "height": 100}
                   for i in (1, 2)],
        "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 50, 50]}],
        "categories": [{"id": 1, "name": "cat"}]}), encoding="utf-8")
    find = SimpleNamespace(class_name="cat", confidence=.9, x1=0, y1=0, x2=50, y2=50)
    detector = SimpleNamespace(detect=lambda image: [find])
    import cv2
    real, cv2.imread = cv2.imread, lambda path: np.zeros((100, 100, 3), "uint8")
    try:
        out = tr.report_run(detector, str(tmp_path), str(tmp_path), ["cat"])
    finally:
        cv2.imread = real
    assert out["confusion"]["matrix"] == [[1, 1], [0, 0]]
    assert out["confusion"]["empty_with_finds"] == 1
    assert (tmp_path / "report.html").exists() and (tmp_path / "report.json").exists()


# ── the buttons ──────────────────────────────────────────────────────────

def test_the_window_opens_the_check_and_the_report(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from modules.ui import label_fixer
    from modules.ui import training_panel as panel
    from modules.vision.label_store import LabelStore

    app = QApplication.instance() or QApplication([])
    assert app is not None
    opened = []
    services = SimpleNamespace(openUrl=lambda url: opened.append(url.toLocalFile()))
    monkeypatch.setattr(panel, "QDesktopServices", services)
    monkeypatch.setattr(label_fixer, "QDesktopServices", services)
    store = LabelStore(str(tmp_path / "labels.json"))
    store.extend(_labels("ab"))
    store.save()
    section = panel.ObjectTrainingSection()
    assert not section.health_btn.isEnabled()
    section._load_store(str(tmp_path / "labels.json"))
    assert section.health_btn.isEnabled()
    section._check_examples()
    assert section._fixer.isVisible()
    section._fixer.open_page()
    section._last_export = SimpleNamespace(report_path=str(tmp_path / "report.html"))
    section._open_report()
    assert [p.rsplit("/", 1)[-1] for p in opened] == ["examples.html", "report.html"]
    assert (tmp_path / "training_run" / "examples.html").exists()
    section._fixer.close()
    section.deleteLater()


def test_score_reads_the_class_names_beside_the_model(tmp_path, monkeypatch):
    from modules.vision import detection_backend
    from modules.vision import training_report as tr
    (tmp_path / "labels.json").write_text('["cat"]', encoding="utf-8")
    seen = []

    def create(model, names, score_thr):
        seen.append(list(names))
        return SimpleNamespace(class_names=list(names), detect=lambda image: [])
    monkeypatch.setattr(detection_backend, "create_detector", create)
    assert tr.main(["score", str(tmp_path / "m.xml"), str(tmp_path),
                    "--out", str(tmp_path / "r.html")]) == 0
    assert seen == [["cat"]]


def _dataset(tmp_path, monkeypatch, marked):
    np = pytest.importorskip("numpy")
    import cv2
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "val.json").write_text(json.dumps({
        "images": [{"id": i, "file_name": f"{i}.jpg"} for i in range(len(marked))],
        "annotations": [{"image_id": i, "category_id": 1, "bbox": b}
                        for i, b in enumerate(marked) if b],
        "categories": [{"id": 1, "name": "cat"}]}), encoding="utf-8")
    monkeypatch.setattr(cv2, "imread", lambda path: np.zeros((100, 100, 3), "uint8"))


def _finds(*boxes):
    return SimpleNamespace(detect=lambda image: [
        SimpleNamespace(class_name="cat", confidence=c, x1=x, y1=y, x2=x + w, y2=y + h)
        for c, x, y, w, h in boxes])


def test_average_precision(tmp_path, monkeypatch):
    from modules.vision.training_report import average_precision
    _dataset(tmp_path, monkeypatch, [[0, 0, 50, 50], [0, 0, 50, 50]])
    score = lambda *b: average_precision(_finds(*b), str(tmp_path), ["cat", "dog"])  # noqa: E731
    assert score((.9, 0, 0, 50, 50))["map"] == pytest.approx(1)
    assert score()["map50"] == 0
    # A wrong find below the right ones costs nothing; above them it does.
    assert score((.9, 0, 0, 50, 50), (.1, 60, 60, 9, 9))["map50"] == pytest.approx(1)
    assert score((.1, 0, 0, 50, 50), (.9, 60, 60, 9, 9))["map50"] == pytest.approx(.5)
    # The same thing found twice is right once.
    assert score((.9, 0, 0, 50, 50), (.8, 0, 0, 50, 49))["map50"] == pytest.approx(1)
    loose = score((.9, 0, 0, 50, 35))
    assert loose["map50"] == pytest.approx(1) and loose["map"] == pytest.approx(.5, abs=.11)


def test_no_check_set_means_no_score(tmp_path):
    from modules.vision.training_report import average_precision
    assert average_precision(_finds(), str(tmp_path), ["cat"]) is None
