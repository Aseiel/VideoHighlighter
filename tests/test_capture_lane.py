"""The CAPTURE lane on the signal timeline and the viewer's import row."""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from modules.capture import capture_spans as cs  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def _save(video, spans):
    cs.save(video, cs.make_record([cs.CapturedSpan(*s) for s in spans],
                                  "npu_live_1.jsonl", cs.LIVE, "matched by file name"))


def scene_for(video):
    from video_ai_editor.signal_timeline import SignalTimelineScene
    return SignalTimelineScene(cache_data={}, video_duration=60.0, video_path=video)


def test_a_video_with_captured_spans_gets_a_capture_lane(app, tmp_path):
    video = str(tmp_path / "clip.mp4")
    _save(video, [("alpha", 1.0, 4.0, 0.9, 6), ("beta", 10.0, 30.0, 0.6, 30),
                  ("alpha", 40.0, 41.0, 0.7, 2)])
    scene = scene_for(video)
    assert "CAPTURE" in [name for name, _y in scene.row_labels]
    assert scene.layer_has_data("capture")
    assert scene._nav_timestamps_capture() == [1.0, 10.0, 40.0]
    assert scene.capture_lane.labels() == ["beta", "alpha"]
    assert "3 spans, 2 classes" in scene.capture_lane.summary()


def test_without_a_capture_file_there_is_no_lane(app, tmp_path):
    scene = scene_for(str(tmp_path / "plain.mp4"))
    assert "CAPTURE" not in [name for name, _y in scene.row_labels]
    assert not scene.layer_has_data("capture")


def test_hiding_the_layer_hides_the_lane(app, tmp_path):
    video = str(tmp_path / "clip.mp4")
    _save(video, [("alpha", 1.0, 4.0, 0.9, 6)])
    scene = scene_for(video)
    scene.visible_layers["capture"] = False
    scene.build_timeline()
    assert "CAPTURE" not in [name for name, _y in scene.row_labels]


def test_set_capture_rereads_after_removal(app, tmp_path):
    video = str(tmp_path / "clip.mp4")
    _save(video, [("alpha", 1.0, 4.0, 0.9, 6)])
    scene = scene_for(video)
    cs.remove(video)
    scene.set_capture()
    assert not scene.capture_lane.has_spans()
    assert "CAPTURE" not in [name for name, _y in scene.row_labels]


def test_the_lane_draws_one_bar_per_span(app, tmp_path):
    from video_ai_editor.capture_lane import CaptureLane

    video = str(tmp_path / "clip.mp4")
    _save(video, [("alpha", 1.0, 4.0, 0.9, 6), ("alpha", 8.0, 9.0, 0.5, 2)])
    lane = CaptureLane(video)
    drawn = []

    class _Scene:
        row_labels: list = []
        layer_height, layer_spacing = 40, 5

        def _query_color(self, q):
            from PySide6.QtGui import QColor
            return QColor(10, 20, 30)

        def draw_bar(self, bar):
            drawn.append(bar)

    y = lane.draw(_Scene(), 100)
    assert y == 145
    assert [(b.start_time, b.end_time) for b in drawn] == [(1.0, 4.0), (8.0, 9.0)]
    assert drawn[0].metadata["type"] == "capture" and drawn[0].metadata["query"] == "alpha"


def test_import_row_status_follows_the_lane(app, tmp_path):
    from PySide6.QtWidgets import QWidget

    from modules.ui.capture_import import make_capture_row, update_capture_status

    video = str(tmp_path / "clip.mp4")
    host = QWidget()
    host.signal_scene = scene_for(video)
    row = make_capture_row(host)
    assert row.count() == 2 and host._capture_status.text() == ""
    _save(video, [("alpha", 1.0, 4.0, 0.9, 6)])
    host.signal_scene.set_capture(rebuild=False)
    update_capture_status(host)
    assert host._capture_status.text().startswith("✓ 1 spans")
