"""The viewer's "Capture spans…" row: bring an npu_obs capture onto this video.

Live capture's way back into the editor (capture -> cut), for a recording
the Live capture window could not place by itself or a capture made with
``npu_obs`` on its own. Kept out of ``signal_timeline_viewer.py`` so the viewer's
delta stays one call; the reading and matching is
``modules.capture.capture_spans``, the lane ``video_ai_editor.capture_lane``.
"""
from __future__ import annotations

import os

from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QInputDialog, QLabel,
                               QMessageBox, QPushButton)

from modules.capture import capture_spans as cs

FILE_FILTER = ("npu_obs captures (*.jsonl *.npu.json);;"
               "Live logs (*.jsonl);;Scans (*.npu.json *.json);;All files (*)")


def make_capture_row(window) -> QHBoxLayout:
    """The row for the Analyze panel of ``window`` (a SignalTimelineWindow)."""
    from modules.ui import icons as ui_icons
    from modules.ui.theme import DARK as THEME

    row = QHBoxLayout()
    btn = QPushButton("  Capture spans…")
    try:
        btn.setIcon(ui_icons.play())
    except Exception:  # noqa: BLE001 - an icon is a nicety
        pass
    btn.setToolTip(
        "Show what an npu_obs capture saw as a CAPTURE lane: a live log "
        "(npu_live_*.jsonl, taken while OBS recorded this file) or a scan "
        "(*.npu.json). Open it again to replace or remove it.")
    btn.clicked.connect(lambda: open_capture_import(window))
    row.addWidget(btn)
    status = QLabel("")
    status.setStyleSheet(f"color: {THEME.text_dim}; font-size: 10px;")
    row.addWidget(status, 1)
    window._capture_status = status
    update_capture_status(window)
    return row


def update_capture_status(window) -> None:
    label = getattr(window, "_capture_status", None)
    lane = getattr(getattr(window, "signal_scene", None), "capture_lane", None)
    if label is not None:
        label.setText(lane.summary() if lane is not None else "")


def open_capture_import(window) -> None:
    video = getattr(window, "video_path", None)
    if not video:
        window.statusBar().showMessage("No video loaded.", 3000)
        return
    title = "Capture spans"
    if cs.load(video) is not None:
        box = QMessageBox(window)
        box.setWindowTitle(title)
        box.setText("This video already has captured spans.")
        replace = box.addButton("Replace…", QMessageBox.AcceptRole)
        remove = box.addButton("Remove", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.exec()
        if box.clickedButton() is remove:
            cs.remove(video)
            print("🎯 capture: spans removed from this video")
            _refresh(window)
            return
        if box.clickedButton() is not replace:
            return
    path, _ = QFileDialog.getOpenFileName(window, "Open an npu_obs capture",
                                          os.path.dirname(video), FILE_FILTER)
    if not path:
        return
    duration = float(getattr(window, "video_duration", 0.0) or 0.0)
    try:
        record = cs.import_file(path, video, duration)
    except cs.NeedsChoice as need:
        record = _choose_recording(window, need, path, duration)
        if record is None:
            return
    except (OSError, ValueError) as exc:
        QMessageBox.warning(window, title, str(exc))
        return
    if not record["spans"]:
        QMessageBox.information(window, title,
                                f"{os.path.basename(path)} has no spans inside this video.")
        return
    try:
        saved = cs.save(video, record)
    except OSError as exc:
        QMessageBox.warning(window, title, f"Could not save the spans:\n{exc}")
        return
    print(f"🎯 capture: {len(record['spans'])} spans from {record['source']} "
          f"saved to {saved} ({record['method']})")
    _refresh(window)


def _choose_recording(window, need: "cs.NeedsChoice", path: str, duration: float):
    tried = "; ".join(f"{how} {cs._fmt_wall(t)}" for how, t in need.tried) or "nothing"
    items = [r.describe() for r in need.recordings]
    item, ok = QInputDialog.getItem(
        window, "Which recording is this video?",
        "No recording in this log starts when this video did\n"
        f"(this video: {tried}).\nPick the one it is:", items, 0, False)
    if not ok:
        return None
    rec = need.recordings[items.index(item)]
    return cs.import_recording(rec, path, duration)


def _refresh(window) -> None:
    scene = window.signal_scene
    scene.set_capture(rebuild=False)
    if scene.capture_lane.has_spans() and hasattr(window, "_enable_layer"):
        window._enable_layer("capture")
    else:
        scene.build_timeline()
    update_capture_status(window)
