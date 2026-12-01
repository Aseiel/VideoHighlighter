"""Live object detection next to OBS: the session that places detector samples
on the recording (modules/capture/object_session.py), the runner thread
(modules/capture/object_runner.py) and the Live capture window that joins them
to OBS (modules/ui/capture_window.py)."""
from __future__ import annotations

import os
import time

import pytest

from modules.capture import capture_spans as cs
from modules.capture.object_session import ObjectSession
from tests.test_npu_detector import fake_obs, real_libs  # noqa: F401  (fixtures)


def _session(tmp_path, t0=1_000_000.0):
    clock = [t0]
    s = ObjectSession(str(tmp_path / "captures"), {"model": "yolox_tiny", "device": "NPU"},
                      min_hits=2, max_gap=1.0, clock=lambda: clock[0])
    return s, t0


# --- the session ---------------------------------------------------------------

def test_samples_outside_a_recording_are_counted_not_placed(tmp_path):
    s, t0 = _session(tmp_path)
    assert s.add(t0, {"a": 0.9}) is None              # no OBS poll yet
    s.obs_status(t0, False, False, 0)
    assert s.add(t0 + 0.5, {"a": 0.9}) is None        # OBS connected, not recording
    assert (s.samples, s.outside) == (2, 2)
    s.close()


def test_spans_are_in_recording_seconds(tmp_path):
    s, t0 = _session(tmp_path)
    # OBS was already 10 s into the file at the first poll.
    assert s.obs_status(t0, True, False, 10_000)[0] == "started"
    for i in range(4):                                  # 10.0, 10.5, 11.0, 11.5 s
        assert s.add(t0 + 0.5 * i, {"a": 0.5 + 0.1 * i}) == pytest.approx(10 + 0.5 * i)
    s.add(t0 + 2.0, {"b": 0.8})                       # one hit: never opens
    s.obs_status(t0 + 1.0, True, False, 11_000)
    change = s.obs_status(t0 + 4.0, False, False, 0)
    assert change[0] == "stopped"
    take = change[1]
    assert take.started == pytest.approx(t0 - 10)
    assert [(sp.label, sp.start, sp.end) for sp in take.spans] == [("a", 10.0, 11.5)]
    assert take.spans[0].peak == pytest.approx(0.8)
    s.close()


def test_paused_samples_are_not_placed(tmp_path):
    s, t0 = _session(tmp_path)
    s.obs_status(t0, True, False, 0)
    s.add(t0 + 0.1, {"a": 0.9})
    s.obs_status(t0 + 1, True, True, 1000)            # paused
    assert s.add(t0 + 1.5, {"a": 0.9}) is None
    take = s.obs_status(t0 + 2, False, False, 0)[1]
    assert take.paused_seen and take.samples == 1
    s.close()


def test_live_log_reads_back_into_the_same_recording(tmp_path):
    """The log is npu_obs live's format: Capture spans… must place it on the
    recording it came from, at the same seconds."""
    s, t0 = _session(tmp_path, t0=time.time())
    s.obs_status(t0, True, False, 30_000)
    for i in range(6):
        s.add(t0 + 0.5 * i, {"a": 0.9})
    s.obs_status(t0 + 5, False, False, 0)
    s.close()
    recordings, outside = cs.read_live_log(s.log_path)
    assert outside == 0 and len(recordings) == 1
    rec = recordings[0]
    assert abs(rec.started - (t0 - 30)) < 1.5         # wall times are whole seconds
    assert [(sp.label, sp.start, sp.end) for sp in rec.spans] == [("a", 30.0, 32.5)]


def test_save_take_writes_the_capture_sidecar(tmp_path):
    s, t0 = _session(tmp_path)
    s.obs_status(t0, True, False, 0)
    for i in range(3):
        s.add(t0 + 0.5 * i, {"a": 0.7})
    take = s.obs_status(t0 + 3, False, False, 0)[1]
    video = tmp_path / "2026-11-27 20-00-00.mkv"
    video.write_bytes(b"x")
    s.save_take(take, str(video))
    record = cs.load(str(video))
    assert record["kind"] == cs.LIVE and record["detector"]["device"] == "NPU"
    assert record["source"] == os.path.basename(s.log_path)     # never a path
    assert [(r["start"], r["end"]) for r in cs.rows_by_label(record)["a"]] == [(0.0, 1.0)]
    s.close()


def test_a_take_with_no_spans_is_not_saved(tmp_path):
    s, t0 = _session(tmp_path)
    s.obs_status(t0, True, False, 0)
    take = s.obs_status(t0 + 1, False, False, 0)[1]
    with pytest.raises(ValueError):
        s.save_take(take, str(tmp_path / "v.mkv"))
    s.close()


def test_a_session_that_never_saw_a_span_leaves_no_log(tmp_path):
    """Live run: Start failed on the OBS password and left an empty
    objects_*.jsonl behind in captures/."""
    s, _t0 = _session(tmp_path)
    path = s.log_path
    s.close()
    assert not os.path.exists(path)


# --- the runner ----------------------------------------------------------------

class _Det:
    """Stands in for the YOLOX detector: same attributes the runner reads."""
    input_size = (416, 416)
    device = "NPU"

    class _Box:
        def __init__(self, name, conf):
            self.class_name, self.confidence = name, conf

    def __init__(self):
        self.frames = []

    def detect(self, frame):
        self.frames.append(frame.shape)
        return [self._Box("a", 0.6), self._Box("a", 0.9), self._Box("b", 0.4)]


def test_runner_detects_obs_screenshots(real_libs, fake_obs):
    # real cv2: the fake OBS encodes a JPEG and the screenshot source decodes it
    from modules.capture.object_runner import ObjectRunner
    obs = fake_obs(password="pw")
    det = _Det()
    samples, status, errors = [], [], []
    r = ObjectRunner("127.0.0.1", obs.port, "pw", size="tiny", device="NPU",
                     interval=0.05, on_sample=lambda w, s, ms: samples.append((w, s)),
                     on_status=status.append, on_error=errors.append,
                     detector_factory=lambda: det)
    r.start()
    deadline = time.time() + 10
    while len(samples) < 3 and time.time() < deadline:
        time.sleep(0.05)
    r.stop()
    assert not errors
    assert samples and samples[0][1] == {"a": 0.9, "b": 0.4}    # best per label
    assert det.frames[0][1] == 416                                # OBS scaled it
    assert "GetSourceScreenshot" in obs.requests


def test_runner_says_when_obs_sends_black(real_libs, fake_obs):
    """Live run 2026-11-27: the OBS scene had no sources, so every frame was
    black and the detector quietly found nothing."""
    import base64

    import cv2
    import numpy as np

    from modules.capture.object_runner import ObjectRunner
    obs = fake_obs()
    answer = obs._answer

    def black(kind, data):
        if kind == "GetSourceScreenshot":
            w = int(data["imageWidth"])
            _ok, jpg = cv2.imencode(".jpg", np.zeros((w * 9 // 16, w, 3), np.uint8))
            return True, {"imageData": "data:image/jpg;base64," +
                          base64.b64encode(jpg.tobytes()).decode()}
        return answer(kind, data)

    obs._answer = black
    status, samples = [], []
    r = ObjectRunner("127.0.0.1", obs.port, "", size="tiny", device="GPU", interval=0.05,
                     on_sample=lambda *a: samples.append(a), on_status=status.append,
                     on_error=status.append, detector_factory=_Det)
    r.start()
    deadline = time.time() + 10
    while len(samples) < 2 and time.time() < deadline:
        time.sleep(0.05)
    r.stop()
    assert sum(" is black" in s for s in status) == 1     # said once, not per frame


def test_a_missing_password_is_answered_in_the_window_s_words():
    pytest.importorskip("PySide6")
    from modules.ui.capture_window import _in_app_words
    text = _in_app_words("OBS asks for a WebSocket password — pass --obs-password "
                         "or set OBS_WEBSOCKET_PASSWORD")
    assert "--obs-password" not in text and "Password below" in text
    assert _in_app_words("Connection refused") == "Connection refused"


def test_runner_reports_a_detector_that_will_not_load(fake_obs):
    from modules.capture.object_runner import ObjectRunner
    obs = fake_obs()
    errors = []

    def broken():
        raise RuntimeError("No device would compile the detector — NPU: nope")

    r = ObjectRunner("127.0.0.1", obs.port, "", size="tiny", device="NPU",
                     on_sample=lambda *a: None, on_status=lambda t: None,
                     on_error=errors.append, detector_factory=broken)
    r.start()
    r._thread.join(timeout=5)
    assert errors and "NPU" in errors[0]


def test_runner_refuses_a_remote_device_it_cannot_reach():
    from modules.capture.object_runner import ObjectRunner
    with pytest.raises(ValueError, match="no route"):
        ObjectRunner("h", 1, "", size="tiny", device="REMOTE:gpu-01",
                     on_sample=lambda *a: None, on_status=lambda t: None,
                     on_error=lambda t: None)


# --- the window ----------------------------------------------------------------

@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def _wait_for(app, cond, timeout=10.0):
    deadline = time.time() + timeout
    while not cond() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    return cond()


def test_the_window_starts_and_stops_obs_recording(app, tmp_path, monkeypatch, fake_obs):
    """The live run found no way to stop a recording from Live capture: OBS's
    own button is in another window. Record goes through the poller's socket."""
    from modules.ui import capture_window as cw
    monkeypatch.setattr(cw, "captures_dir", lambda: str(tmp_path / "captures"))
    obs = fake_obs(password="pw")
    answer = obs._answer

    def with_recording(kind, data):
        if kind == "StartRecord":
            if obs.record_ms is not None:
                return False, None                 # OBS: already recording
            obs.record_ms = 0
            return True, None
        if kind == "StopRecord":
            obs.record_ms = None
            return True, None
        return answer(kind, data)

    obs._answer = with_recording
    win = cw.CaptureWindow()
    win.obs_host.setText("127.0.0.1")
    win.obs_port.setValue(obs.port)
    win.obs_password.setText("pw")
    win.rec_btn.click()                          # connects, then starts
    assert not win.rec_btn.isEnabled()
    assert _wait_for(app, lambda: win.rec_btn.text() == "■ Stop recording")
    assert win.rec_btn.isEnabled()
    win.rec_btn.click()
    assert _wait_for(app, lambda: win.rec_btn.text() == "● Record")
    assert obs.requests.count("StartRecord") == 1 and "StopRecord" in obs.requests

    # A command OBS turns down is said, and the connection stays up.
    obs.record_ms = 0
    assert _wait_for(app, lambda: win.rec_btn.text() == "■ Stop recording")
    win._obs_recording = False                   # stale view: asks to start again
    win.rec_btn.click()
    texts = lambda: [win.log.item(i).text() for i in range(win.log.count())]  # noqa: E731
    assert _wait_for(app, lambda: any("refused StartRecord" in t for t in texts()))
    assert win.poller is not None
    assert _wait_for(app, lambda: win.rec_btn.text() == "■ Stop recording")
    win.close()


def test_window_with_objects_only_still_finds_the_file(app, tmp_path, monkeypatch):
    """No watch connected: the object spans alone are reason to save."""
    from modules.ui import capture_window as cw
    monkeypatch.setattr(cw, "captures_dir", lambda: str(tmp_path / "captures"))
    video = tmp_path / "rec" / "2026-11-27 21-00-00.mkv"
    video.parent.mkdir()
    win = cw.CaptureWindow()
    win.objects = ObjectSession(str(tmp_path / "captures"), {}, max_gap=1.0)
    win._on_obs_info("31.0.0", str(video.parent))
    t0 = time.time()
    win._on_obs_status(t0, True, False, 0)
    for i in range(3):
        win._on_object_sample(t0 + 0.5 * i, {"a": 0.8}, 4.0)
    video.write_bytes(b"x")
    os.utime(video, (t0 + 2, t0 + 2))
    win._on_obs_status(t0 + 2, False, False, 0)
    assert cs.load(str(video)) is not None
    texts = [win.log.item(i).text() for i in range(win.log.count())]
    assert any("3 object spans" in t or "object spans (a)" in t for t in texts)
    win.close()


def test_menu_entry_goes_under_the_debug_log_item(app):
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QMenuBar

    from modules.ui import capture_window as cw

    class _Gui:
        pass

    bar = QMenuBar()
    view = bar.addMenu("View")
    gui = _Gui()
    gui.debug_log_action = QAction("Debug log", view)
    view.addAction(gui.debug_log_action)
    view.addAction(QAction("Other", view))
    action = cw.install_menu_entry(bar, gui)
    assert [a.text() for a in view.actions()] == ["Debug log", "Live capture…", "Other"]
    assert action is not None


def test_obs_poller_against_a_real_websocket_server(app, fake_obs):
    """The poller's own thread and the obs-websocket client, against the fake
    OBS server the npu_obs tests use (an old obs-websocket without
    GetRecordDirectory, so the folder comes back empty)."""
    import time as _time

    from PySide6.QtWidgets import QApplication

    from modules.ui import capture_window as cw

    obs = fake_obs(password="pw", record_ms=42_000)
    bridge = cw._Bridge()
    info, status, errors = [], [], []
    bridge.obs_info.connect(lambda v, f: info.append((v, f)))
    bridge.obs_status.connect(lambda *a: status.append(a))
    bridge.obs_error.connect(errors.append)
    poller = cw._ObsPoller(bridge, "127.0.0.1", obs.port, "pw")
    poller.start()
    deadline = _time.time() + 10
    while len(status) < 2 and _time.time() < deadline:
        QApplication.processEvents()
        _time.sleep(0.05)
    poller.stop()
    assert not errors
    assert info == [("31.0.0", "")]
    assert status[0][1:] == (True, False, 42_000.0)
    assert "GetRecordStatus" in obs.requests


def test_obs_poller_reports_a_wrong_password(app, fake_obs):
    import time as _time

    from PySide6.QtWidgets import QApplication

    from modules.ui import capture_window as cw

    obs = fake_obs(password="right")
    bridge = cw._Bridge()
    errors = []
    bridge.obs_error.connect(errors.append)
    poller = cw._ObsPoller(bridge, "127.0.0.1", obs.port, "wrong")
    poller.start()
    deadline = _time.time() + 10
    while not errors and _time.time() < deadline:
        QApplication.processEvents()
        _time.sleep(0.05)
    poller.stop()
    assert errors and "password" in errors[0]
