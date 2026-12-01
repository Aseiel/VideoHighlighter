"""View > Live capture: live object detection recorded next to OBS, saved onto
the recording it belongs to.

The window holds an :class:`~modules.capture.object_session.ObjectSession` and
feeds it from two threads: the object detector
(``modules.capture.object_runner``, on the device ``modules.capture.placement``
chose) and an OBS poller (``npu_obs.obs_ws``, ``GetRecordStatus`` once a
second). Both hand their results to the Qt thread through signals; the session
itself is only touched here. When OBS stops recording, the video file is found
once and the spans are saved beside it as ``_capture.json``, which the CAPTURE
lane shows the next time the video is opened. Object spans always go to a live
log in the captures folder too, which Capture spans… imports.

Everything placed on a recording is a *part* (:meth:`CaptureWindow._parts`):
here only the objects. A subclass adds its own parts — another session with
the same ``obs_status`` / ``obs_lost`` / ``save_take`` shape — and the window
saves each onto the same recording.
"""
from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QMenu, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

from modules.capture.capture_spans import find_recording_file
from modules.capture.object_session import ObjectSession, default_max_gap

FIND_FILE_TRIES = 15          # x 2 s: OBS may still be remuxing after the stop
SETTINGS_GROUP = "live_capture"
OBJECTS = "objects"


def captures_dir() -> str:
    from modules.system.app_paths import user_data_dir
    return os.path.join(user_data_dir(), "captures")


def _fmt(seconds: float) -> str:
    m, s = divmod(int(max(0.0, seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


@dataclass
class _Stopped:
    """One OBS recording that ended, with what each part caught in it."""
    started: float
    stopped: float
    takes: dict = field(default_factory=dict)     # part name -> its take


def _in_app_words(text: str) -> str:
    """npu_obs's errors are written for its command line ("pass
    --obs-password"); here the answer is a field in this window."""
    if "password" in text.lower():
        return ("OBS asks for its WebSocket password: paste it into Password below "
                "(in OBS: Tools ▸ WebSocket Server Settings ▸ Show Connect Info).")
    return text


def local_obs_password(path: Optional[str] = None) -> str:
    """The password of the OBS on this PC, from obs-websocket's own settings
    file (what Tools > WebSocket Server Settings > Show Connect Info shows).
    Read, never stored: the field starts filled instead of empty every time."""
    path = path or os.path.join(os.environ.get("APPDATA", ""), "obs-studio", "plugin_config",
                                "obs-websocket", "config.json")
    try:
        import json
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        return str(cfg.get("server_password", "")) if cfg.get("auth_required", True) else ""
    except (OSError, ValueError, AttributeError):
        return ""


class _Bridge(QObject):
    obs_status = Signal(float, bool, bool, float)
    obs_info = Signal(str, str)          # version, record directory
    obs_error = Signal(str)
    obs_refused = Signal(str)            # a command OBS turned down; still connected
    obs_said = Signal(str)               # what a queued OBS job did
    object_sample = Signal(float, object, float)   # wall, {label: conf}, detect ms
    object_status = Signal(str)
    object_error = Signal(str)


class _ObsPoller:
    """GetRecordStatus once a second on a thread of its own. Commands
    (StartRecord, StopRecord) go through the same connection: the thread owns
    the socket, so the window queues them instead of sending from the UI."""

    def __init__(self, bridge: _Bridge, host: str, port: int, password: str):
        self.bridge = bridge
        self.args = (host, port, password)
        self._stop = threading.Event()
        self._commands: "queue.SimpleQueue" = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name="obs-poll", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def send(self, request) -> None:
        """Queued; runs once connected, within a tenth of a second after that.
        A request type ("StartRecord"), or a function of the client for a job
        of several requests; what the function returns is said in the window."""
        self._commands.put(request)

    def _run_commands(self, client) -> bool:
        ran = False
        while True:
            try:
                req = self._commands.get_nowait()
            except queue.Empty:
                return ran
            ran = True
            try:
                if callable(req):
                    said = req(client)
                    if said:
                        self.bridge.obs_said.emit(str(said))
                else:
                    client.request(req)
            except Exception as e:  # noqa: BLE001 - e.g. "not recording", no output set
                from npu_obs.obs_ws import ObsError
                if not isinstance(e, ObsError):
                    raise
                what = getattr(req, "__name__", "that") if callable(req) else req
                self.bridge.obs_refused.emit(f"OBS refused {what}: {e}")

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    def _run(self) -> None:
        from npu_obs.obs_ws import ObsClient
        try:
            client = ObsClient(*self.args).connect()
        except Exception as e:  # noqa: BLE001
            self.bridge.obs_error.emit(str(e))
            return
        try:
            version = client.request("GetVersion").get("obsVersion", "?")
            try:
                folder = client.request("GetRecordDirectory").get("recordDirectory", "")
            except Exception:  # noqa: BLE001 - older obs-websocket
                folder = ""
            self.bridge.obs_info.emit(version, folder)
            next_poll = 0.0
            while not self._stop.is_set():
                if self._run_commands(client):
                    next_poll = 0.0              # show the new state at once
                if time.monotonic() >= next_poll:
                    st = client.record_status()
                    self.bridge.obs_status.emit(time.time(), bool(st.get("outputActive")),
                                                bool(st.get("outputPaused")),
                                                float(st.get("outputDuration") or 0))
                    next_poll = time.monotonic() + 1.0
                self._stop.wait(0.1)
        except Exception as e:  # noqa: BLE001 - OBS closed
            self.bridge.obs_error.emit(f"Connection to OBS lost: {e}")
        finally:
            client.close()


class CaptureWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Live capture")
        self.bridge = _Bridge()
        self.objects: Optional[ObjectSession] = None
        self.runner = None
        self.poller: Optional[_ObsPoller] = None
        self.record_dir = ""
        self.unsaved: list[_Stopped] = []
        self._devices: Optional[list] = None
        self._obj_stats = (0, 0.0)           # samples, detect ms (last 10 s)
        self._obj_stat_t = time.time()
        self._obj_rate = ""
        self._obs_recording = False
        self._seen: dict = {}                # label -> [frames, best conf, last wall]
        self._device_ms: list = []           # detector time per frame on its device (last 10 s)
        self._remote_load: Optional[float] = None   # another PC's device load, when it runs ours
        self._init_parts()
        self._build()
        self.bridge.obs_status.connect(self._on_obs_status)
        self.bridge.obs_info.connect(self._on_obs_info)
        self.bridge.obs_error.connect(self._on_obs_error)
        self.bridge.obs_refused.connect(self._on_obs_refused)
        self.bridge.obs_said.connect(self._say)
        self.bridge.object_sample.connect(self._on_object_sample)
        self.bridge.object_status.connect(self._on_object_status)
        self.bridge.object_error.connect(self._on_object_error)
        self._tick = QTimer(self)
        self._tick.timeout.connect(self._refresh)
        self._tick.start(1000)

    def _init_parts(self) -> None:
        """State of a subclass's own parts, set before the layout is built."""

    # -- layout --------------------------------------------------------------
    def _build(self) -> None:
        lay = QVBoxLayout(self)

        objects = QGroupBox("Objects")
        obl = QVBoxLayout(objects)
        row = QHBoxLayout()
        row.addWidget(QLabel("Model"))
        self.obj_size = QComboBox()
        row.addWidget(self.obj_size)
        row.addWidget(QLabel("every"))
        self.obj_interval = QDoubleSpinBox()
        self.obj_interval.setRange(0.1, 5.0)
        self.obj_interval.setSingleStep(0.05)
        self.obj_interval.setDecimals(2)
        self.obj_interval.setSuffix(" s")
        self.obj_interval.setValue(float(self._setting("objects_interval", 0.25)))
        row.addWidget(self.obj_interval)
        row.addStretch(1)
        self.obj_btn = QPushButton("Start")
        self.obj_btn.clicked.connect(self._toggle_objects)
        row.addWidget(self.obj_btn)
        obl.addLayout(row)
        self.obj_options = QVBoxLayout()     # a subclass's own choices go here
        obl.addLayout(self.obj_options)
        self.obj_plan = QLabel("")
        self.obj_plan.setWordWrap(True)
        obl.addWidget(self.obj_plan)
        self.obj_line = QLabel("Watches OBS's program output; needs the OBS connection below.")
        self.obj_line.setWordWrap(True)
        obl.addWidget(self.obj_line)
        # How busy the device is: this detector's share of it (and, for
        # another PC's, Windows' own counter for the whole device).
        self.obj_load = QLabel("")
        self.obj_load.setWordWrap(True)
        obl.addWidget(self.obj_load)
        self.obj_seen = QLabel("")
        self.obj_seen.setTextFormat(Qt.RichText)
        self.obj_seen.setWordWrap(True)
        obl.addWidget(self.obj_seen)
        lay.addWidget(objects)
        self.obj_size.currentTextChanged.connect(lambda _t: self._refresh_plan())
        self.obj_interval.valueChanged.connect(lambda _v: self._refresh_plan())
        QTimer.singleShot(0, self._fill_sizes)   # globs models/ and asks OpenVINO: not on open

        obs = QGroupBox("OBS")
        ol = QVBoxLayout(obs)
        form = QFormLayout()
        self.obs_host = QLineEdit(self._setting("obs_host", "localhost"))
        self.obs_port = QSpinBox()
        self.obs_port.setRange(1, 65535)
        self.obs_port.setValue(int(self._setting("obs_port", 4455)))
        self.obs_password = QLineEdit(os.environ.get("OBS_WEBSOCKET_PASSWORD", "")
                                      or local_obs_password())
        self.obs_password.setEchoMode(QLineEdit.Password)
        self.obs_password.setPlaceholderText("Tools ▸ WebSocket Server Settings ▸ Show Connect Info")
        form.addRow("Host", self.obs_host)
        form.addRow("Port", self.obs_port)
        form.addRow("Password", self.obs_password)
        ol.addLayout(form)
        self.obs_row = QHBoxLayout()
        self.obs_row.addStretch(1)
        self.rec_btn = QPushButton("● Record")
        self.rec_btn.setToolTip("Starts and stops OBS's recording, as its own button does")
        self.rec_btn.clicked.connect(self._toggle_record)
        self.obs_row.addWidget(self.rec_btn)
        ol.addLayout(self.obs_row)
        self.obs_line = QLabel("")
        self.obs_line.setWordWrap(True)
        ol.addWidget(self.obs_line)
        lay.addWidget(obs)

        lay.addWidget(QLabel("Saved"))
        self.log = QListWidget()
        lay.addWidget(self.log, 1)
        row = QHBoxLayout()
        self.assign_btn = QPushButton("Choose the video for the last recording…")
        self.assign_btn.setVisible(False)
        self.assign_btn.clicked.connect(self._assign_by_hand)
        row.addWidget(self.assign_btn)
        row.addStretch(1)
        folder = QPushButton("Open captures folder")
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(captures_dir())))
        row.addWidget(folder)
        lay.addLayout(row)
        self.resize(540, 520)

    @staticmethod
    def _setting(key: str, default):
        try:
            from PySide6.QtCore import QSettings
            return QSettings().value(f"{SETTINGS_GROUP}/{key}", default)
        except Exception:  # noqa: BLE001
            return default

    @staticmethod
    def _remember(key: str, value) -> None:
        try:
            from PySide6.QtCore import QSettings
            QSettings().setValue(f"{SETTINGS_GROUP}/{key}", value)
        except Exception:  # noqa: BLE001
            pass

    # -- the parts placed on a recording --------------------------------------
    def _parts(self) -> list:
        """(name, session) for everything placed on OBS recordings, in the
        order it is reported."""
        return [(OBJECTS, self.objects)] if self.objects is not None else []

    def _caught(self, name: str, take) -> bool:
        """Did this part catch anything worth saving in the take?"""
        return name == OBJECTS and take is not None and bool(take.spans)

    def _caught_words(self, name: str, take) -> str:
        return f"{len(take.spans)} object spans" if name == OBJECTS else name

    def _nothing_words(self, name: str) -> str:
        return "object spans" if name == OBJECTS else name

    def _live_words(self, name: str, session) -> Optional[str]:
        """What a part has placed on the recording in progress, or None."""
        if name == OBJECTS and session.current is not None:
            return f"{len(session.current.spans)} object spans"
        return None

    def _save_part(self, name: str, take, path: str) -> None:
        if name != OBJECTS or self.objects is None:
            return
        file = os.path.basename(path)
        try:
            saved = self.objects.save_take(take, path)
        except (OSError, ValueError) as e:
            self._say(f"⚠️ Could not save the object spans for {file}: {e}")
            return
        labels = sorted({s.label for s in take.spans})
        shown = ", ".join(labels[:4]) + (" …" if len(labels) > 4 else "")
        self._say(f"🧠 {len(take.spans)} object spans ({shown}) → {file}")
        print(f"🧠 capture: object spans for {path} saved to {saved}")

    # -- objects -------------------------------------------------------------
    def _fill_sizes(self) -> None:
        from modules.capture.object_runner import installed_sizes
        try:
            sizes = installed_sizes()
        except Exception as e:  # noqa: BLE001
            print(f"capture: could not list YOLOX models: {e}")
            sizes = []
        self.obj_size.blockSignals(True)
        self.obj_size.clear()
        self.obj_size.addItems(sizes)
        want = str(self._setting("objects_size", "tiny"))
        if want in sizes:
            self.obj_size.setCurrentText(want)
        self.obj_size.blockSignals(False)
        if not sizes:
            self.obj_size.setEnabled(False)
            self.obj_btn.setEnabled(False)
            self.obj_plan.setText("No YOLOX model installed — python tools/get_yolox_model.py tiny")
            return
        self._refresh_plan()
        self._sizes_filled()

    def _sizes_filled(self) -> None:
        """The models are listed: a subclass may look for more devices now."""

    def _remote_npus(self) -> list:
        """Other PCs' NPU targets the planner may use (placement.remote_target)."""
        return []

    def _detector_factory(self, device: str, size: str):
        """A function making the detector for ``device``, or None for the
        runner's own (a device on this PC)."""
        return None

    def _lock_options(self, locked: bool) -> None:
        """The choices that cannot change while the detector runs."""
        self.obj_size.setEnabled(not locked)
        self.obj_interval.setEnabled(not locked)

    def _available(self) -> list:
        if self._devices is None:
            from modules.capture.placement import available_devices
            self._devices = available_devices()
        return self._devices

    def _plan_objects(self):
        from modules.capture import placement as pl
        remote = self._remote_npus()
        sig = pl.object_signal(self.obj_size.currentText() or "tiny",
                               self.obj_interval.value(), remote=bool(remote))
        return sig, pl.plan([sig], self._available(), remote=remote)

    def _refresh_plan(self) -> None:
        if not self.obj_size.currentText():
            return
        sig, plan = self._plan_objects()
        place = plan.on(sig.name)
        if place is None or not place.device:
            self.obj_plan.setText(f"✖ Cannot run here: {place.reason if place else '?'}")
            return
        from modules.capture import placement as pl
        # The reason already says why it is not on the NPU; say what that costs.
        if place.device.startswith(pl.REMOTE):
            note = "  — OBS's small preview goes over the network to it"
        elif place.device == "NPU":
            note = ""
        else:
            note = "  — so it takes processor/graphics time from OBS and the game"
        self.obj_plan.setText(f"Runs on {pl.describe_device(place.device)}: about "
                              f"{place.share * 100:.0f}% of it ({place.reason}; estimated){note}")

    def _start_objects_when_ready(self) -> None:
        """Start detection now, or once a subclass has what it waits for."""
        self._toggle_objects()

    def _toggle_objects(self) -> None:
        if self.runner is not None:
            self._stop_objects("Stopped.")
            return
        from modules.capture.object_runner import ObjectRunner
        sig, plan = self._plan_objects()
        place = plan.on(sig.name)
        if place is None or not place.device:
            self.obj_line.setText(f"⚠️ {place.reason if place else 'nothing to run'}")
            return
        size = self.obj_size.currentText()
        interval = self.obj_interval.value()
        self._remember("objects_size", size)
        self._remember("objects_interval", interval)
        from modules.capture import placement as pl
        factory = self._detector_factory(place.device, size)
        detector = {"model": f"yolox_{size}", "device": pl.describe_device(place.device),
                    "every": interval}
        if self.objects is None:
            self.objects = ObjectSession(captures_dir(), detector,
                                         max_gap=default_max_gap(interval))
            self._say(f"Objects → {self.objects.log_path}")
        else:
            self.objects.detector = detector
        try:
            self.runner = ObjectRunner(
                self.obs_host.text().strip() or "localhost", self.obs_port.value(),
                self.obs_password.text(), size=size, device=place.device,
                interval=interval,
                on_sample=lambda w, s, ms: self.bridge.object_sample.emit(w, s, ms),
                on_status=lambda t: self.bridge.object_status.emit(t),
                on_error=lambda t: self.bridge.object_error.emit(t),
                detector_factory=factory)
        except ValueError as e:
            self.obj_line.setText(f"⚠️ {e}")
            return
        self.runner.start()
        self._seen.clear()
        self._device_ms.clear()
        self._watch_load(place.device)
        self.obj_btn.setText("Stop")
        self._lock_options(True)
        self._ensure_obs()

    def _stop_objects(self, text: str) -> None:
        if self.runner is not None:
            self.runner.stop()
            self.runner = None
        self._watch_load("")
        self.obj_btn.setText("Start")
        self._lock_options(False)
        self.obj_line.setText(text)

    def _watch_load(self, device: str) -> None:
        """Start (or, with "", stop) reading the whole device's load while our
        detector runs on it; sets :attr:`_remote_load`. Nothing to read here."""
        self._remote_load = None

    def _show_load(self) -> None:
        if self.runner is None:
            self.obj_load.setText("")
            return
        from modules.capture import placement as pl
        where = pl.describe_device(self.runner.device)
        now = time.time()
        self._device_ms = [(w, m) for w, m in self._device_ms if w >= now - 10]
        ms = sorted(m for _w, m in self._device_ms)
        parts = []
        if self._remote_load is not None:
            parts.append(f"{where}: {self._remote_load:.0f}% busy now (Windows' counter, "
                         "everything running on it)")
        elif self.runner.device.startswith(pl.REMOTE):
            parts.append(f"{where}: load not reported (its node predates NPU counters)")
        if ms:
            per = ms[len(ms) // 2]
            span = now - self._device_ms[0][0]
            rate = (len(ms) / span if len(ms) >= 5 and span > 1
                    else 1.0 / max(self.obj_interval.value(), 1e-3))
            parts.append(f"our detector: {per:.1f} ms a frame × {rate:.1f}/s ≈ "
                         f"{per * rate / 10:.1f}% of it")
        self.obj_load.setText("\n".join(parts))

    def _show_seen(self) -> None:
        if not self._seen:
            self.obj_seen.setText("" if self.runner is None else "<i>Nothing detected yet.</i>")
            return
        now = time.time()
        rows = sorted(self._seen.items(), key=lambda kv: -kv[1][2])
        cells = []
        for label, (frames, best, last) in rows[:12]:
            ago = now - last
            when = "<b>now</b>" if ago < 1.5 else f"{_fmt(ago)} ago"
            cells.append(f"<tr><td><b>{label}</b></td><td>&nbsp;{frames} frames</td>"
                         f"<td>&nbsp;best {best:.2f}</td><td>&nbsp;{when}</td></tr>")
        more = f"<br><i>+{len(rows) - 12} more</i>" if len(rows) > 12 else ""
        self.obj_seen.setText(f"Detected since Start:<table>{''.join(cells)}</table>{more}")

    def _on_object_sample(self, wall: float, seen: dict, ms: float) -> None:
        if self.objects is None:
            return
        for label, conf in seen.items():
            row = self._seen.setdefault(label, [0, 0.0, wall])
            row[0] += 1
            row[1] = max(row[1], float(conf))
            row[2] = wall
        det = getattr(self.runner, "detector", None) if self.runner is not None else None
        on_device = getattr(det, "remote_ms", None)
        self._device_ms.append((wall, float(on_device) if on_device else float(ms)))
        at = self.objects.add(wall, seen)
        n, total = self._obj_stats
        self._obj_stats = (n + 1, total + ms)
        take = self.objects.current
        where = (f" · rec {_fmt(at)} · {len(take.spans)} spans, {take.open_spans} open"
                 if at is not None and take is not None else " · not recording")
        labels = ", ".join(sorted(seen)[:4]) or "nothing"
        self.obj_line.setText(f"{self.objects.samples} samples{self._obj_rate}{where}\n"
                              f"now: {labels}")

    def _on_object_status(self, text: str) -> None:
        print(f"🧠 {text}")
        self.obj_line.setText(text)
        if " is black" in text:              # samples overwrite the line; keep it
            self._say(f"⚠️ {text}")

    def _on_object_error(self, text: str) -> None:
        print(f"🧠 {text}")
        self._stop_objects(f"⚠️ {_in_app_words(text)}")

    # -- OBS -----------------------------------------------------------------
    def _ensure_obs(self) -> None:
        if self.poller is None:
            self._start_obs()

    def _start_obs(self) -> None:
        self._remember("obs_host", self.obs_host.text().strip() or "localhost")
        self._remember("obs_port", self.obs_port.value())
        self.obs_line.setText("Connecting to OBS…")
        self.poller = _ObsPoller(self.bridge, self.obs_host.text().strip() or "localhost",
                                 self.obs_port.value(), self.obs_password.text())
        self.poller.start()

    def _stop_obs(self) -> None:
        if self.poller is not None:
            self.poller.stop()
            self.poller = None
        self._show_record_state(False)
        self._obs_gone()
        self.obs_line.setText("")

    def _obs_gone(self) -> None:
        """OBS is no longer polled: any recording in progress ends here."""
        takes = {}
        for name, session in self._parts():
            take = session.obs_lost()
            if take is not None:
                takes[name] = take
        if takes:
            first = next(iter(takes.values()))
            self._recording_stopped(_Stopped(first.started, first.stopped or time.time(), takes))

    def _toggle_record(self) -> None:
        """OBS's own Start/Stop Recording, from here. Connects first if needed;
        the command waits in the poller's queue until the connection is up."""
        self._ensure_obs()
        stop = self._obs_recording
        self.poller.send("StopRecord" if stop else "StartRecord")
        self.rec_btn.setEnabled(False)       # until OBS reports the new state
        self.rec_btn.setText("Stopping…" if stop else "Starting…")

    def _show_record_state(self, active: Optional[bool]) -> None:
        self._obs_recording = bool(active)
        self.rec_btn.setEnabled(True)
        self.rec_btn.setText("■ Stop recording" if active else "● Record")

    def _on_obs_refused(self, text: str) -> None:
        self._show_record_state(self._obs_recording)
        self._say(f"⚠️ {text}")

    def _on_obs_info(self, version: str, folder: str) -> None:
        self.record_dir = folder
        self.obs_line.setText(f"OBS {version} — recordings in {folder or '(unknown folder)'}")

    def _on_obs_error(self, text: str) -> None:
        self.poller = None
        print(f"OBS: {text}")
        self.obs_line.setText(f"⚠️ {_in_app_words(text)}")
        self._show_record_state(False)
        self._obs_gone()

    def _on_obs_status(self, wall: float, active: bool, paused: bool, duration_ms: float) -> None:
        if active != self._obs_recording or not self.rec_btn.isEnabled():
            self._show_record_state(active)
        parts = self._parts()
        changes = [(name, session.obs_status(wall, active, paused, duration_ms))
                   for name, session in parts]
        if not parts:
            return
        if active:
            state = "paused" if paused else "recording"
            words = [w for w in (self._live_words(n, s) for n, s in parts) if w]
            placed = f" — {', '.join(words)} placed on this recording" if words else ""
            self.obs_line.setText(f"● {state} {_fmt(duration_ms / 1000)}{placed}")
        elif self.record_dir:
            self.obs_line.setText(f"Not recording — recordings in {self.record_dir}")
        started = [c[1] for _n, c in changes if c and c[0] == "started"]
        if started:
            at = time.strftime('%H:%M:%S', time.localtime(started[0].started))
            self._say(f"Recording started (OBS) at {at}")
        stopped = {n: c[1] for n, c in changes if c and c[0] == "stopped"}
        if stopped:
            first = next(iter(stopped.values()))
            self._recording_stopped(_Stopped(first.started, first.stopped or wall, stopped))

    # -- saving --------------------------------------------------------------
    def _recording_stopped(self, st: _Stopped) -> None:
        if not any(self._caught(n, t) for n, t in st.takes.items()):
            nothing = [self._nothing_words(n) for n in st.takes]
            self._say(f"Recording stopped — no {' or '.join(nothing) or 'captures'} fell inside it.")
            return
        self._find_file(st, FIND_FILE_TRIES)

    def _find_file(self, st: _Stopped, tries: int) -> None:
        path = find_recording_file(self.record_dir, st.stopped, st.started) if self.record_dir else None
        if path:
            self._save(st, path)
            return
        if tries > 0 and self.record_dir:
            QTimer.singleShot(2000, lambda: self._find_file(st, tries - 1))
            return
        self.unsaved.append(st)
        self.assign_btn.setVisible(True)
        what = [self._caught_words(n, t) for n, t in st.takes.items() if self._caught(n, t)]
        self._say(f"Recording stopped ({', '.join(what)}) — could not find its file; "
                  "choose it below. Everything is also in the captures folder.")

    def _assign_by_hand(self) -> None:
        if not self.unsaved:
            self.assign_btn.setVisible(False)
            return
        path, _ = QFileDialog.getOpenFileName(self, "Which video is this recording?",
                                              self.record_dir or "", "Videos (*.mp4 *.mkv *.mov *.flv *.ts *.m4v)")
        if path:
            self._save(self.unsaved.pop(), path)
        self.assign_btn.setVisible(bool(self.unsaved))

    def _save(self, st: _Stopped, path: str) -> None:
        for name, take in st.takes.items():
            if self._caught(name, take):
                self._save_part(name, take, path)

    # -- driven over the live link ---------------------------------------------
    def drive(self, args: dict) -> dict:
        """What the live link's ``capture`` command asks, as the user would do it
        here: ``objects`` (start detection). Answers with :meth:`state`."""
        if args.get("objects") and self.runner is None:
            if not self.obj_size.count():
                self._fill_sizes()
            self._start_objects_when_ready()
        return self.state()

    def state(self) -> dict:
        now = time.time()
        return {
            "objects_plan": self.obj_plan.text(), "objects": self.obj_line.text(),
            "load": self.obj_load.text(),
            "seen": {k: {"frames": v[0], "best": round(v[1], 2), "ago_s": round(now - v[2], 1)}
                     for k, v in self._seen.items()},
            "obs": self.obs_line.text(),
            "log": [self.log.item(i).text() for i in range(self.log.count())][-8:],
        }

    # -- misc ----------------------------------------------------------------
    def _say(self, text: str) -> None:
        self.log.addItem(f"{time.strftime('%H:%M:%S')}  {text}")
        self.log.scrollToBottom()

    def _refresh(self) -> None:
        self._show_load()
        self._show_seen()
        now = time.time()
        if now - self._obj_stat_t >= 10:
            n, total = self._obj_stats
            self._obj_rate = (f" · {n / (now - self._obj_stat_t):.1f}/s, "
                              f"{total / n:.1f} ms each" if n else "")
            self._obj_stats, self._obj_stat_t = (0, 0.0), now

    def _shut_down(self) -> None:
        """Everything this window started, stopped; what OBS recorded, saved."""
        self._watch_load("")
        if self.runner is not None:
            self.runner.stop()
            self.runner = None
        self._stop_obs()
        if self.objects is not None:
            self.objects.close()
            self.objects = None

    def closeEvent(self, event) -> None:
        self._shut_down()
        super().closeEvent(event)


_window: Optional[CaptureWindow] = None


def show_capture_window(parent=None, cls=None) -> CaptureWindow:
    """The one Live capture window, opened (or raised). ``cls`` is the window
    class an edition uses; the shared one by default."""
    global _window
    if _window is None or not _window.isVisible():
        _window = (cls or CaptureWindow)(parent)
    _window.show()
    _window.raise_()
    _window.activateWindow()
    return _window


def install_menu_entry(menu_bar, gui, show=None) -> Optional[QAction]:
    """View > Live capture…, under the Debug log item. ``show`` opens the
    window (:func:`show_capture_window` by default)."""
    show = show or show_capture_window
    anchor = getattr(gui, "debug_log_action", None)
    for menu in menu_bar.findChildren(QMenu):
        if anchor not in menu.actions():
            continue
        action = QAction("Live capture…", menu)
        action.triggered.connect(lambda: show(gui))
        items = menu.actions()
        after = items.index(anchor) + 1
        if after < len(items):
            menu.insertAction(items[after], action)
        else:
            menu.addAction(action)
        return action
    return None
