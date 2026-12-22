"""Fixing labels one finding at a time, a test set that stays put, and one
training run against the next."""
from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from modules.vision import label_fixes as fixes
from modules.vision import training_report as report
from modules.vision.label_store import (
    LabelledBox, LabelStore, freeze_split, source_of, split_store,
)

KINDS = {report.EMPTY, report.EXAMPLES, report.REDRAW, report.IN_USE, report.TEST}


def _store(tmp_path, films="abcdefgh", per=6, classes=("cat", "dog")):
    store = LabelStore(str(tmp_path / "labels.json"))
    for f in films:
        for i in range(per):
            for name in classes:
                store.add(LabelledBox(video=f"{f}_highlight_1.mp4", time=float(i * 9),
                                      class_name=name, box=(.1, .1, .12, .12),
                                      source="labeler", verdict="accepted"))
    store.save()
    return store


def _load(store):
    return LabelStore(store.path).load()


# ── the test set ─────────────────────────────────────────────────────────

def _held(store):
    return {source_of(g[0].video) for g in split_store(store)[1]}


def test_the_test_set_does_not_move_when_labels_are_added(tmp_path):
    store = _store(tmp_path)
    freeze_split(store, *split_store(store))
    first = _held(_load(store))
    assert first
    grown = _load(store)
    grown.extend(LabelledBox(video=f"new{i}_highlight_1.mp4", time=1.0, class_name="cat",
                             box=(0, 0, .1, .1), verdict="accepted") for i in range(20))
    grown.save()
    assert _held(_load(store)) == first


def test_pieces_of_one_video_are_not_frozen_as_a_test_set(tmp_path):
    store = _store(tmp_path, films="a", per=20)
    freeze_split(store, *split_store(store))
    assert _load(store).held_out == []


def test_picked_test_videos_are_used(tmp_path):
    store = _store(tmp_path)
    fixes.set_test_videos(store.path, ["c"])
    assert _held(_load(store)) == {"c"}


def test_an_older_file_without_a_test_set_still_loads(tmp_path):
    path = tmp_path / "old.json"
    path.write_text('{"boxes": []}', encoding="utf-8")
    assert LabelStore(str(path)).load().held_out == []


# ── which pictures, and writing them back ────────────────────────────────

def test_a_redrawn_picture_is_not_asked_about_again(tmp_path):
    store = _store(tmp_path)
    keys = fixes.to_redraw(store, ["cat", "dog"])
    assert len(keys) == 48
    fixes.save_picture(store.path, keys[0], [((.2, .2, .3, .1), "cat")])
    after = _load(store)
    assert keys[0] not in fixes.to_redraw(after, ["cat", "dog"])
    [box] = fixes.pictures(after)[keys[0]]
    assert (box.class_name, box.box, box.source) == ("cat", (.2, .2, .3, .1), "hand")


def test_pictures_come_from_different_videos_in_turn(tmp_path):
    keys = fixes.to_redraw(_store(tmp_path), ["cat"])
    assert len({source_of(v) for v, _ in keys[:8]}) == 8


def test_nothing_here_makes_an_empty_picture(tmp_path):
    store = _store(tmp_path)
    key = fixes.with_all(store, ["cat", "dog"])[0]
    fixes.save_picture(store.path, key, [])
    after = _load(store)
    assert fixes.pictures(after)[key] == [] and len(after.negatives()) == 1


def test_empty_pictures_never_cover_a_labelled_one(tmp_path):
    store = _store(tmp_path)
    taken = (store.boxes[0].video, store.boxes[0].time)
    assert fixes.add_empty(store.path, [taken, ("z.mp4", 3.0)]) == 1


def test_leaving_a_class_out_keeps_its_examples(tmp_path):
    store = _store(tmp_path)
    assert fixes.leave_out(store.path, "dog") == 48
    after = _load(store)
    assert after.class_names() == ["cat"] and len(after.boxes) == 96
    assert not after.negatives()


def test_new_frames_stay_clear_of_labelled_ones(tmp_path):
    store = LabelStore(str(tmp_path / "x.json"))
    store.add(LabelledBox(video="a.mp4", time=50.0, class_name="cat", verdict="accepted"))
    keys = fixes.new_frames(store, ["a.mp4", "b.mp4", "gone.mp4"], 90,
                            seconds=lambda v: 0 if v == "gone.mp4" else 100.0, seed=1)
    assert {v for v, _ in keys} == {"a.mp4", "b.mp4"}
    assert all(abs(t - 50) >= 2 for v, t in keys if v == "a.mp4")
    assert all(0 <= t <= 100 for _, t in keys)


def test_a_folder_of_exports_becomes_one_set(tmp_path):
    def export(where, date, x):
        where.mkdir(parents=True, exist_ok=True)
        (where / "clip_labels.json").write_text(json.dumps({
            "video": "clip.mp4", "fps": 10, "frame_width": 100, "frame_height": 100,
            "export_date": date,
            "keyframes": [{"frame": 5, "points": {"cat": [x, 50]}}]}), encoding="utf-8")
    export(tmp_path / "labels" / "cat", "2026-01-02", 60)
    export(tmp_path / "cat", "2026-01-01", 20)
    export(tmp_path / "cat" / "_backup", "2026-01-09", 90)
    (tmp_path / "cat" / "clip.mp4").write_bytes(b"")
    path = str(tmp_path / "_mine" / "labels.json")
    done = fixes.import_labeler_folder(str(tmp_path), path)
    assert (done["boxes"], done["missing"]) == (1, [])
    [box] = LabelStore(path).load().boxes
    assert box.video == str(tmp_path / "cat" / "clip.mp4") and box.time == .5
    assert box.box[0] == pytest.approx(.54) and box.verdict == "accepted"
    with pytest.raises(FileExistsError):
        fixes.import_labeler_folder(str(tmp_path), path)


# ── one run against the one before ───────────────────────────────────────

def _conf(right, false, marked=100, names=("cat",)):
    return report.summarise(Counter({("cat", "cat"): right, ("cat", report.NOTHING): false,
                                     (report.NOTHING, "cat"): marked - right}), names, pictures=50)


@pytest.mark.parametrize("after,verdict", [
    ((90, 30), report.BETTER), ((62, 28), report.SAME), ((35, 30), report.WORSE),
    ((60, 5), report.BETTER), ((90, 80), report.MIXED)])
def test_only_a_difference_larger_than_chance_counts(after, verdict):
    got = report.compare(_conf(60, 30), _conf(*after))
    assert got["verdict"] == verdict
    assert f"60 \u2192 {after[0]} of 100" in report.verdict_text(got)


def test_models_with_other_classes_are_not_compared():
    assert report.compare(_conf(60, 30), _conf(60, 30, names=("cat", "dog"))) is None


def test_a_round_is_better_only_when_the_comparison_says_so():
    from modules.teach.train import is_better
    old = {"best_val_loss": 1.0}
    assert not is_better({"best_val_loss": .5, "against_previous": "same"}, old)
    assert is_better({"best_val_loss": 2.0, "against_previous": "better"}, old)
    assert is_better({"best_val_loss": .5, "against_previous": ""}, old)


# ── the windows ──────────────────────────────────────────────────────────

@pytest.fixture
def ui():
    pytest.importorskip("PySide6")
    pytest.importorskip("PIL")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from modules.ui import label_fixer
    yield label_fixer
    app.processEvents()


def _frame(*_key):
    import numpy as np
    return np.zeros((90, 160, 3), "uint8")


def test_every_finding_that_needs_one_has_a_button(ui, tmp_path):
    store = _store(tmp_path)
    window = ui.LabelFixer(store.path)
    wrong = [c for c in window.result["checks"] if c["level"] != report.OK]
    assert wrong and [c for c, _ in window.fix_buttons] == wrong
    assert {c["kind"] for c in wrong} <= KINDS
    window.deleteLater()


def test_a_button_starts_its_own_fix(ui, tmp_path, monkeypatch):
    window = ui.LabelFixer(_store(tmp_path).path)
    asked = []
    for name in ("fix_empty", "fix_test", "fix_examples", "fix_redraw", "fix_in_use"):
        monkeypatch.setattr(window, name, lambda *a, n=name: asked.append(n))
    for check, button in window.fix_buttons:
        asked.clear()
        button.click()
        assert asked == ["fix_" + check["kind"]]
    window.deleteLater()


def test_working_through_pictures_saves_each_answer(ui, tmp_path):
    store = _store(tmp_path)
    keys = fixes.to_redraw(store, ["cat"])[:3]
    queue = ui.PictureQueue(store.path, keys, ["cat", "dog"], "", read=_frame)
    queue.canvas.boxes[0] = (.3, .3, .4, .4)
    queue.save()
    queue.nothing()
    queue.next()
    done = fixes.pictures(_load(store))
    assert (.3, .3, .4, .4) in [b.box for b in done[keys[0]]]
    assert done[keys[1]] == [] and len(done[keys[2]]) == 2
    assert queue.saved == 2 and queue.result()
    queue.deleteLater()


def test_going_back_shows_what_was_saved(ui, tmp_path):
    store = _store(tmp_path, films="abcd", per=1)
    keys = fixes.with_all(store, ["cat", "dog"])
    unreadable = keys[1]
    queue = ui.PictureQueue(store.path, keys, ["cat", "dog"], "",
                            read=lambda *k: None if k == unreadable else _frame(*k))
    assert not queue.back_button.isEnabled()
    queue.nothing()                         # by mistake
    assert queue.at == 2 and queue.back_button.isEnabled()
    queue.back()                            # over the one that cannot be read
    assert queue.at == 0 and queue.canvas.items() == []
    queue.nothing()
    assert queue.saved == 1                 # one picture, answered twice
    queue.back()
    queue.back()                            # nothing before the first
    assert queue.at == 0


def test_enter_on_an_untouched_new_picture_does_not_call_it_empty(ui, tmp_path):
    store = _store(tmp_path)
    queue = ui.PictureQueue(store.path, [("new.mp4", 1.0)], ["cat"], "", read=_frame)
    queue.save()
    assert not _load(store).negatives() and queue.at == 0
    queue.deleteLater()


def test_clicked_pictures_are_not_saved_as_empty(ui, tmp_path):
    store = _store(tmp_path)
    keys = [("n.mp4", float(i)) for i in range(3)]
    page = ui.EmptyPictures(store.path, keys, read=_frame)
    page.tiles[1][1].click()
    page.save()
    assert {b.time for b in _load(store).negatives()} == {0.0, 2.0}
    page.deleteLater()


def test_first_guesses_wait_for_a_person(ui, tmp_path, monkeypatch):
    store = _store(tmp_path)
    for t in (100.0, 200.0):
        store.add(LabelledBox(video="a_highlight_1.mp4", time=t, class_name="bird",
                              box=(.2, .2, .1, .1), source="guess"))
    store.save()
    before = len(report.from_store(_load(store)))
    window = ui.LabelFixer(store.path)
    check, _ = window.fix_buttons[0]
    assert check["kind"] == report.TO_CHECK and check["name"].startswith("2 ")
    opened = []
    monkeypatch.setattr(window, "_queue", lambda *a: opened.append(a))
    window.fix(check)
    keys, names = opened[0][:2]
    assert len(keys) == 2 and names == ["bird", "cat", "dog"]

    queue = ui.PictureQueue(store.path, keys, names, "", read=_frame)
    assert [name for _, name in queue.canvas.items()] == ["bird"]
    queue.save()
    after = _load(store)
    assert len(fixes.to_check(after)) == 1
    assert len(report.from_store(after)) == before + 1
    assert [b.source for b in after.accepted() if b.class_name == "bird"] == ["hand"]


def test_the_check_opens_from_outside(ui, tmp_path, monkeypatch):
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtTest import QTest
    from modules.ui import training_panel as tp
    store = LabelStore(str(tmp_path / "labels.json"))
    store.add(LabelledBox(video="a.mp4", time=1.0, class_name="cat",
                          box=(.2, .2, .1, .1), source="guess"))
    store.save()
    fixed = []
    monkeypatch.setattr(ui.LabelFixer, "fix", lambda self, check: fixed.append(check["kind"]))
    panel = tp.TrainingPanel()
    out = panel.check_examples(store.path)
    assert out["started"] and out["findings"][0].startswith("1 ")
    assert panel.objects.health_btn.isEnabled()         # nothing accepted yet, still openable
    assert not panel.objects.train_btn.isEnabled()
    assert fixed == []                                  # answers first, opens after
    QTest.qWait(400)
    QCoreApplication.processEvents()
    assert fixed == [report.TO_CHECK]
    panel.objects._fixer.close()


def test_new_class_names_are_offered_first(ui, tmp_path, monkeypatch):
    store = _store(tmp_path)
    window = ui.LabelFixer(store.path)
    seen = []
    monkeypatch.setattr(window, "_queue", lambda *a: seen.append(a))
    window.start_in_use(store, ["cat", "dog"], "cat asleep, dog asleep, ")
    keys, listed, _, first = seen[0]
    assert len(keys) == 48 and listed == ["cat asleep", "dog asleep", "cat", "dog"]
    assert first == "cat asleep"
    window.deleteLater()


def test_test_videos_can_be_picked(ui, tmp_path):
    from PySide6.QtCore import Qt
    dialog = ui.TestVideos(_store(tmp_path))
    assert dialog.names() and dialog.ok.isEnabled()
    for i in range(dialog.list.count()):
        dialog.list.item(i).setCheckState(Qt.Unchecked)
    assert not dialog.ok.isEnabled()
    dialog.deleteLater()


def test_runs_are_kept_and_the_last_good_one_is_compared_with(tmp_path):
    pytest.importorskip("PySide6")
    from pathlib import Path
    from modules.ui.training_panel import keep_run, next_run
    first, previous = next_run(str(tmp_path))
    assert first.endswith("001") and previous == ""
    Path(first).mkdir()
    (Path(first) / "yolox_tiny.pth").write_bytes(b"")
    keep_run(first)
    second, previous = next_run(str(tmp_path))
    assert second.endswith("002") and previous.endswith("yolox_tiny.pth")
    Path(second).mkdir()                       # a worse run: not kept
    assert "001" in next_run(str(tmp_path))[1]


def test_history_reads_the_reports(tmp_path):
    conf = _conf(60, 30)
    for run, data in (("001", {"confusion": conf}),
                      ("002", {"confusion": conf, "comparison": report.compare(conf, conf)}),
                      ("003", {"confusion": None})):
        (tmp_path / run).mkdir()
        (tmp_path / run / "report.json").write_text(json.dumps(data), encoding="utf-8")
    runs = report.history(str(tmp_path))
    assert [(r["run"], r["right"], r["false"], r["verdict"]) for r in runs] == [
        ("001", 60, 30, ""), ("002", 60, 30, report.SAME)]
