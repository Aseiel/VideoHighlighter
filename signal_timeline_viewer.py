"""
Complete Signal Timeline Viewer with Filters and Edit Timeline
- Signal visualization with filtering
- Edit timeline with clip management
- Action/object filtering
- Exact time playback
"""

import sys
import os
import bisect
import time
import threading
from pathlib import Path
import json
import numpy as np
from collections import defaultdict
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QGraphicsView, QGraphicsScene, 
    QVBoxLayout, QHBoxLayout, QWidget, QPushButton, QLabel,
    QCheckBox, QSplitter, QScrollArea,
    QFrame, QLineEdit, QSlider, QGraphicsRectItem, QGraphicsTextItem,
    QMessageBox, QDockWidget, QMenu, QGraphicsLineItem,
    QComboBox, QListWidget, QListWidgetItem, QDialog,
    QDialogButtonBox, QFormLayout, QTabWidget, QToolButton
)
from PySide6.QtCore import Qt, QRect, QRectF, Signal, Slot, QPointF, QTimer, QPoint, QMimeData, QLoggingCategory, QUrl, QEvent
from PySide6.QtGui import (
    QColor, QPen, QBrush, QPainter, QFont, QPainterPath,
    QLinearGradient, QRadialGradient, QCursor, QAction,
    QPainterPath, QFontMetrics, QDrag, QPixmap, QIntValidator,
    QKeySequence, QShortcut
)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtMultimediaWidgets import QVideoWidget
QLoggingCategory.setFilterRules("qt.multimedia.ffmpeg=false")
import subprocess
import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
from datetime import datetime, timedelta


# modules
from modules import i18n
from modules.ui.collapsible import CollapsibleSection
from modules.ui import fit
from modules.ui.fit import fit_icon_button, fit_width
from modules.ui.flow_layout import FlowRow
from modules.ui.theme import DARK as THEME
from modules.ui import icons as ui_icons
# Building this window blocks the GUI thread for several seconds, so it reports
# what it is on. The calls are no-ops unless someone opened a splash first
# (modules/system/startup_splash.py), which keeps the window's own code free of any
# knowledge of who, if anyone, is watching.
from modules.system import startup_splash
from modules.media.audio_device import follow_system_default
from modules.media.timecode import clock
from video_ai_editor.clock_field import ClockField
from video_ai_editor.video_preview import TimelineWithPreview
from video_ai_editor.bbox_overlay import AnnotatedVideoManager
from video_ai_editor.timeline_export import (
    CAPCUT_FORMAT,
    RECORD_START_HOUR,
    RECORD_START_ZERO,
    ExportError,
    TimelineExporter,
    default_export_path,
    has_record_start,
    prepare_export,
    record_start_for_format,
    skipped_note,
)
from video_ai_editor.waveform import WaveformVisualizer, is_coarse as waveform_is_coarse
from video_ai_editor.timeline_bars import TimelineBar
from video_ai_editor.signal_timeline import SignalTimelineScene, SignalTimelineView
from video_ai_editor.edit_timeline import EditTimelineScene
from video_ai_editor.filter_dialogs import FilterDialog, ConfidenceFilterDialog
from video_ai_editor.transcript_panel import TranscriptPanel
from video_ai_editor.vr_video_view import VRVideoView


class SignalLabelPanel(QWidget):
    """Frozen label column that syncs vertically with the signal timeline.

    Each row shows  ◀ LABEL ▶  — clicking the arrows seeks to the
    previous / next event of that track type.

    The counter beside them ("3/17") is editable: click it, type a number, press
    Enter, and the playhead goes to that event. Stepping is fine for the next
    one and useless for the ninetieth, which on a track with hundreds of entries
    is most of them.
    """
    seek_requested = Signal(float)

    # Tracks that support prev/next navigation and how to pull timestamps
    _NAVIGABLE = {
        "AUDIO WAVEFORM": lambda scene: scene._nav_timestamps_waveform_peaks(),
        "ACTIONS":        lambda scene: scene._nav_timestamps_actions(),
        "OBJECTS":        lambda scene: scene._nav_timestamps_objects(),
        "SHOTS":          lambda scene: scene._nav_timestamps_scenes(),
        "MOTION EVENTS":  lambda scene: scene._nav_timestamps_motion_events(),
        "MOTION PEAKS":   lambda scene: scene._nav_timestamps_motion_peaks(),
        "AUDIO PEAKS":    lambda scene: scene._nav_timestamps_audio_peaks(),
        "HIGHLIGHTS":     lambda scene: scene._nav_timestamps_highlights(),
        "TRANSCRIPT":     lambda scene: scene._nav_timestamps_transcript(),
        "VISUAL SEARCH":  lambda scene: scene._nav_timestamps_visual_search(),
        "EXPRESSIONS":    lambda scene: scene._nav_timestamps_expressions(),
        "CAPTURE":        lambda scene: scene._nav_timestamps_capture(),
        "EVENTS":        lambda scene: scene._nav_timestamps_events(),
    }

    _ARROW_W = 14   # px reserved for each arrow
    _ROW_H   = 20   # hit-test height per label row
    # The column sizes itself to its content between these. A fixed width had
    # to be wide enough for the longest label and was then wasted on every
    # other row; adding the counters pushed "AUDIO WAVEFORM" into an ellipsis.
    _MIN_W   = 150
    # High enough that the measurement, not the clamp, decides on a normal
    # setup: "AUDIO WAVEFORM" beside a four-digit counter needs about 230px,
    # and font substitution can make that wider on someone else's machine.
    _MAX_W   = 280

    def __init__(self, signal_view, parent=None):
        super().__init__(parent)
        self.signal_view = signal_view
        self.setFixedWidth(self._MIN_W)
        self.setMinimumHeight(100)
        self.setCursor(Qt.ArrowCursor)
        self._labels = []        # [(name, scene_y), ...]
        self._hit_rows = []      # [(local_y_top, local_y_bot, name), ...] rebuilt in paintEvent
        self._navigable_active = set()  # nav tracks that currently have events
        # Sorted event times per navigable track, cached at refresh: paintEvent
        # runs on every scroll and playhead tick, and re-deriving these from the
        # scene each time would make scrubbing crawl.
        self._nav_timestamps = {}
        self._current_time_fn = None   # set by the window after construction
        # Where each row's counter was drawn, so a click can land on it.
        self._counter_rects = []       # [(QRect, name), ...] rebuilt in paintEvent
        self._jump_edit = None         # live QLineEdit while typing a number
        self._jump_track = None

        signal_view.verticalScrollBar().valueChanged.connect(self.update)
        # A scroll moves the row out from under the editor, which would leave it
        # floating over an unrelated track and applying to the one it was opened
        # on. Closing it is the honest response to the row having moved.
        signal_view.verticalScrollBar().valueChanged.connect(self._close_jump_editor)

    def refresh_labels(self):
        # The rows are about to be rebuilt, so an open editor is anchored to a
        # layout that no longer exists.
        self._close_jump_editor()
        scene = self.signal_view.scene()
        if scene and hasattr(scene, 'row_labels'):
            self._labels = list(scene.row_labels)
            # Only treat a track as navigable if it actually has events to jump
            # between — otherwise the ◀ ▶ arrows would do nothing.
            self._navigable_active = set()
            self._nav_timestamps = {}
            for name, fn in self._NAVIGABLE.items():
                try:
                    timestamps = fn(scene)
                    if timestamps:
                        self._navigable_active.add(name)
                        self._nav_timestamps[name] = sorted(timestamps)
                except Exception:
                    pass
        else:
            self._labels = []
            self._navigable_active = set()
            self._nav_timestamps = {}
        self._fit_width()
        self.update()
    def _fit_width(self):
        """Widen the column so the longest row reads in full, within limits.

        Sized against each track's *total*, not its live position: the counter
        grows to its widest as playback advances, and a column that resized
        under the cursor while you watched would be worse than one ellipsis.
        """
        font_lbl = QFont("Arial", 8, QFont.Weight.Bold)
        fm_lbl = QFontMetrics(font_lbl)
        fm_pos = QFontMetrics(QFont("Arial", 7))

        widest = 0
        for name, _scene_y in self._labels:
            needed = fm_lbl.horizontalAdvance(name) + 6
            if name in self._navigable_active:
                total = len(self._nav_timestamps.get(name, ()))
                counter = f"{total}/{total}"
                needed += self._ARROW_W * 2 + fm_pos.horizontalAdvance(counter) + 8
            widest = max(widest, needed)

        self.setFixedWidth(max(self._MIN_W, min(self._MAX_W, widest)))

    def _position_in_track(self, name):
        """"3/17" — which event of this track the playhead has reached.

        Stepping through a track with the arrows otherwise gives no sense of
        where you are in it or how much is left. Counts events at or before the
        playhead, so 0 means "before the first one" rather than a false 1.
        """
        timestamps = self._nav_timestamps.get(name)
        if not timestamps:
            return None
        current = self._current_time_fn() if self._current_time_fn else 0.0
        reached = bisect.bisect_right(timestamps, current + 0.1)
        return f"{reached}/{len(timestamps)}"

    @staticmethod
    def _draw_chevron(p, cx, cy, direction, color):
        """A thin ‹ / › chevron centred on (cx, cy). Stroked with a round
        join/cap so it reads as a light navigation affordance, not a heavy
        triangle glyph."""
        hw, hh = 3.0, 4.0
        path = QPainterPath()
        if direction == "left":
            path.moveTo(cx + hw, cy - hh)
            path.lineTo(cx - hw, cy)
            path.lineTo(cx + hw, cy + hh)
        else:
            path.moveTo(cx - hw, cy - hh)
            path.lineTo(cx + hw, cy)
            path.lineTo(cx - hw, cy + hh)
        pen = QPen(color, 1.6)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(18, 18, 18))

        self._hit_rows = []
        self._counter_rects = []

        if not self._labels:
            p.end()
            return

        view = self.signal_view
        font_lbl = QFont("Arial", 8, QFont.Weight.Bold)
        fm_lbl   = QFontMetrics(font_lbl)
        font_pos = QFont("Arial", 7)
        fm_pos   = QFontMetrics(font_pos)

        for name, scene_y in self._labels:
            view_pt = view.mapFromScene(0, scene_y)
            local_y = view_pt.y()
            mid_y   = local_y + 2   # baseline

            navigable = name in self._navigable_active
            top  = local_y - self._ROW_H // 2
            bot  = local_y + self._ROW_H // 2
            self._hit_rows.append((top, bot, name))

            if navigable:
                # ‹  label  ›  — thin stroked chevrons, not filled triangle
                # glyphs (those read dated and pulled in whatever Arial shipped).
                self._draw_chevron(p, 7, local_y, "left", QColor(THEME.accent))
                self._draw_chevron(p, self.width() - 7, local_y, "right", QColor(THEME.accent))

                # Position within the track, right-aligned against the next
                # chevron — the label elides to make room, since knowing there
                # are 17 of these matters more than the last few characters of
                # a name the row is already sorted under.
                counter = self._position_in_track(name)
                counter_w = 0
                if counter:
                    p.setFont(font_pos)
                    p.setPen(QColor(THEME.text_dim))
                    counter_w = fm_pos.horizontalAdvance(counter) + 4
                    counter_x = self.width() - self._ARROW_W - counter_w
                    p.drawText(counter_x, mid_y, counter)
                    # Recorded so a click can be matched to it. Padded a little
                    # vertically: the text is 7pt and the drawn glyphs alone are
                    # a smaller target than anyone can reliably hit.
                    self._counter_rects.append((
                        QRect(int(counter_x) - 2, int(top),
                              int(counter_w) + 4, int(bot - top)),
                        name))

                p.setFont(font_lbl)
                p.setPen(QColor(THEME.text))
                avail = self.width() - self._ARROW_W * 2 - 6 - counter_w
                # Painted, so the Qt hooks never see it. Translated for display
                # only: `name` stays the English key navigation is wired by.
                clipped = fm_lbl.elidedText(i18n.t(name), Qt.ElideRight, avail)
                p.drawText(self._ARROW_W + 3, mid_y, clipped)
            else:
                p.setFont(font_lbl)
                p.setPen(QColor(165, 165, 165))
                avail = self.width() - 8
                clipped = fm_lbl.elidedText(i18n.t(name), Qt.ElideRight, avail)
                p.drawText(6, mid_y, clipped)

        p.setPen(QColor(60, 60, 60))
        p.drawLine(self.width() - 1, 0, self.width() - 1, self.height())
        p.end()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)

        x, y = event.position().x(), event.position().y()

        # The counter first: it sits inside the row between the two arrows, so
        # testing arrows first would never let a click reach it.
        point = QPoint(int(x), int(y))
        for rect, name in self._counter_rects:
            if rect.contains(point):
                self._open_jump_editor(name, rect)
                return

        for top, bot, name in self._hit_rows:
            if top <= y <= bot and name in self._navigable_active:
                # Decide arrow side
                if x <= self._ARROW_W + 4:
                    direction = "prev"
                elif x >= self.width() - self._ARROW_W - 2:
                    direction = "next"
                else:
                    break

                scene = self.signal_view.scene()
                if not scene:
                    break
                timestamps = self._NAVIGABLE[name](scene)
                if not timestamps:
                    break

                current = self._current_time_fn() if self._current_time_fn else 0.0
                current = self._prev_origin(name, direction, current)
                target = self._find_target(timestamps, current, direction)
                if direction == "prev" and target is not None:
                    self._last_prev = (name, time.monotonic(), target)
                if target is not None:
                    self.seek_requested.emit(target)
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        x, y = event.position().x(), event.position().y()
        point = QPoint(int(x), int(y))
        if any(rect.contains(point) for rect, _ in self._counter_rects):
            # An I-beam is the only thing that says "this number is editable";
            # nothing else in the row distinguishes it from painted-on text.
            self.setCursor(Qt.IBeamCursor)
            return super().mouseMoveEvent(event)
        on_arrow = False
        for top, bot, name in self._hit_rows:
            if top <= y <= bot and name in self._navigable_active:
                if x <= self._ARROW_W + 4 or x >= self.width() - self._ARROW_W - 2:
                    on_arrow = True
                    break
        self.setCursor(Qt.PointingHandCursor if on_arrow else Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    # ---------------------------------------------------------- jump-to-index

    def _open_jump_editor(self, name, rect):
        """Inline box over the counter for typing an event number.

        Placed over the counter rather than in a dialog because the number being
        replaced is the answer to "which one am I on", and a dialog would cover
        the one piece of context that makes the question answerable.
        """
        self._close_jump_editor()
        total = len(self._nav_timestamps.get(name, ()))
        if total <= 0:
            return

        edit = QLineEdit(self)
        edit.setValidator(QIntValidator(1, total, edit))
        edit.setPlaceholderText(f"1-{total}")
        edit.setAlignment(Qt.AlignRight)
        edit.setStyleSheet(
            f"QLineEdit {{ background: {THEME.surface}; color: {THEME.text}; "
            f"border: 1px solid {THEME.accent}; border-radius: 2px; "
            f"padding: 0px 2px; font-size: 8pt; }}")
        # Widened past the counter: "3/17" is narrower than the four digits a
        # user may type into it, and a box that cannot show what was typed is
        # worse than one that overlaps the label for a moment.
        width = max(rect.width() + 18, 46)
        edit.setGeometry(QRect(max(0, rect.right() - width + 2), rect.top() + 1,
                               width, max(16, rect.height() - 2)))
        edit.returnPressed.connect(lambda: self._commit_jump(name))
        edit.editingFinished.connect(self._close_jump_editor)
        edit.installEventFilter(self)
        edit.show()
        edit.setFocus(Qt.MouseFocusReason)
        self._jump_edit = edit
        self._jump_track = name

    def eventFilter(self, obj, event):
        # Escape abandons the edit. Without it the only ways out are Enter,
        # which seeks, and clicking away, and neither is "I changed my mind".
        if (obj is self._jump_edit and event.type() == QEvent.KeyPress
                and event.key() == Qt.Key_Escape):
            self._close_jump_editor()
            return True
        return super().eventFilter(obj, event)

    def _commit_jump(self, name):
        edit = self._jump_edit
        if edit is None:
            return
        text = edit.text().strip()
        timestamps = self._nav_timestamps.get(name) or []
        self._close_jump_editor()
        if not text or not timestamps:
            return
        try:
            index = int(text)
        except ValueError:
            return
        # The counter reads "how many are at or before the playhead", so its
        # numbers are 1-based and the Nth event is timestamps[N-1]. Clamped
        # rather than ignored: a number past the end plainly means "the last
        # one", and refusing it would only make the user retype it.
        index = max(1, min(index, len(timestamps)))
        self.seek_requested.emit(float(timestamps[index - 1]))

    def _close_jump_editor(self):
        if self._jump_edit is not None:
            edit, self._jump_edit = self._jump_edit, None
            self._jump_track = None
            edit.removeEventFilter(self)
            edit.hide()
            edit.deleteLater()

    def _prev_origin(self, name, direction, current):
        """Where ◀ measures "previous" from.

        One click returns to the start of the group the playhead is in, so a
        group can be watched again and again with the arrow. A double-click
        steps to the group before: the second click measures from where the
        first one landed. Measuring from the playhead instead found it already
        past that start during playback, so the second click restarted the same
        group, and stepping back further needed a pause.
        """
        last = getattr(self, "_last_prev", None)
        if direction != "prev" or not last or last[0] != name:
            return current
        interval_s = QApplication.styleHints().mouseDoubleClickInterval() / 1000.0
        if time.monotonic() - last[1] <= interval_s:
            return last[2]
        return current

    @staticmethod
    def _find_target(timestamps, current, direction):
        ts = sorted(timestamps)
        if direction == "next":
            for t in ts:
                if t > current + 0.1:
                    return t
        else:
            for t in reversed(ts):
                if t < current - 0.1:
                    return t
        return None

class SignalTimelineWindow(QMainWindow):
    """Main window for signal timeline viewer with edit timeline and filters"""
    waveform_ready = Signal(object)
    render_finished = Signal(bool, str)
    render_progress = Signal(int)
    # On-demand analysis (Analyze section) — emitted from a worker thread, so
    # the connected slots run on the GUI thread via Qt's queued connection.
    analysis_progress = Signal(str, float, str)   # kind, fraction 0..1, message
    analysis_finished = Signal(str, object)       # kind, result dict | Exception
    # Detection frames for the live preview window, which the main window owns.
    # Emitted from the analysis worker thread; the queued connection to that
    # window's slot is what gets them onto the GUI thread. `preview_enabled`
    # below is the gate, set by whoever opened this viewer.
    preview_frame = Signal(object, object, int)   # frame_bgr, boxes, sec
    preview_enabled = False

    def __init__(self, video_path, cache_data=None):
        debug_log(f"SignalTimelineWindow.__init__ CALLED with video_path={video_path}")
        debug_log(f"  cache_data provided: {cache_data is not None}")
        debug_log(f"\n{'='*60}")
        debug_log(f"🔍 [TIMELINE] SignalTimelineWindow.__init__ START")
        debug_log(f"{'='*60}")
        debug_log(f"  - video_path: {video_path}")
        debug_log(f"  - cache_data provided: {cache_data is not None}")
        debug_log(f"  - cache_data type: {type(cache_data)}")
        
        if cache_data is not None:
            debug_log(f"  - cache_data keys: {list(cache_data.keys()) if cache_data else 'None'}")
        
        super().__init__()
        self.video_path = video_path
        
        # If cache_data was provided, use it directly
        if cache_data is not None:
            debug_log(f"  ✓ Using provided cache_data")
            self.cache_data = cache_data
        else:
            debug_log(f"  ⚠️ No cache_data provided, attempting to load...")
            self.cache_data = self.load_cache_data()
            
            # If still no cache_data, create minimal structure
            if not self.cache_data:
                debug_log(f"  ⚠️ Creating minimal cache data structure")
                self.cache_data = {
                    "video_metadata": {"duration": 0, "fps": 30},
                    "transcript": {"segments": []},
                    "objects": [],
                    "actions": [],
                    "scenes": [],
                    "motion_events": [],
                    "motion_peaks": [],
                    "audio_peaks": []
                }
        
        debug_log(f"\n  📊 FINAL CACHE DATA STATE:")
        debug_log(f"  - self.cache_data is None? {self.cache_data is None}")
        if self.cache_data:
            debug_log(f"  - self.cache_data keys: {list(self.cache_data.keys())}")
            # Check for motion data specifically
            debug_log(f"    - 'motion_events' present: {'motion_events' in self.cache_data}")
            debug_log(f"    - 'motion_peaks' present: {'motion_peaks' in self.cache_data}")
            debug_log(f"    - 'scenes' present: {'scenes' in self.cache_data}")
            debug_log(f"    - 'video_metadata' present: {'video_metadata' in self.cache_data}")
            
            if 'video_metadata' in self.cache_data:
                debug_log(f"      - duration: {self.cache_data['video_metadata'].get('duration', 'N/A')}")
        
        # Get video duration from cache or fallback
        self.video_duration = self.cache_data.get('video_metadata', {}).get('duration', 0) if self.cache_data else 0
        debug_log(f"  - video_duration from cache: {self.video_duration}")
        
        # If we still don't have duration, try to get it from the video file
        if self.video_duration == 0 and os.path.exists(video_path):
            try:
                import cv2
                debug_log(f"  - Attempting to get duration from video file...")
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.video_duration = total_frames / fps if fps else 0
                cap.release()
                debug_log(f"  - Got video duration from file: {self.video_duration:.1f}s")
            except Exception as e:
                debug_log(f"  ⚠️ Could not get video duration: {e}")
                self.video_duration = 60  # fallback
        
        self.cache = self.get_cache_instance()
        debug_log(f"  - cache instance: {self.cache is not None}")
        
        self.current_time = 0
        self._block_position_updates = False
        
        # Track clip removals for batch updates
        self.pending_clip_removals = []
        self.removal_timer = QTimer()
        self.removal_timer.setSingleShot(True)
        self.removal_timer.timeout.connect(self.process_pending_removals)
        
        # Extract info for display
        self.action_types = self._extract_action_types()
        self.object_classes = self._extract_object_classes()
        
        debug_log(f"\n  📊 EXTRACTED INFO:")
        debug_log(f"  - action_types: {self.action_types}")
        debug_log(f"  - object_classes: {self.object_classes}")
        
        self.setWindowTitle(f"Signal Timeline - {os.path.basename(video_path)}")
        screen = QApplication.primaryScreen().availableGeometry()
        w = min(1600, screen.width() - 20)
        h = min(1000, screen.height() - 20)
        self.resize(w, h)
        self.move(screen.x() + (screen.width() - w) // 2, screen.y())

        # Load waveform from cache - store it in instance variable
        self.waveform = self.load_waveform_from_cache()
        debug_log(f"  - waveform loaded: {self.waveform is not None}, length: {len(self.waveform) if self.waveform else 0}")
        
        # Initialize UI - PASS waveform to constructor
        debug_log(f"\n  🎨 Initializing UI...")
        self.init_ui()
        
        # bbox_manager is created inside create_video_preview_dock()
        # — no need to create it again here

        # Deliver extracted waveforms to the GUI thread (cross-thread queued
        # signal). Without this connection the extraction thread's result was
        # silently dropped and the waveform never appeared.
        self.waveform_ready.connect(self._on_waveform_ready)

        # Start background extraction if we don't have cached waveform, or
        # the cached one is too coarse to line up with the playhead (a cache
        # from before video_ai_editor.waveform.BINS_PER_SECOND; it stays on
        # screen until the finer one replaces it).
        if not self.waveform or len(self.waveform) == 0:
            debug_log(f"  ⚠️ No cached waveform or empty waveform, starting extraction...")
            self.init_waveform()
        elif waveform_is_coarse(self.waveform, self.video_duration):
            debug_log(f"  ⚠️ Cached waveform is coarse ({len(self.waveform)} points over "
                      f"{self.video_duration:.0f}s), extracting a finer one...")
            self.init_waveform()
        else:
            debug_log(f"  ✅ Using cached waveform ({len(self.waveform)} points)")
        
        debug_log(f"\n{'='*60}")
        debug_log(f"✅ [TIMELINE] SignalTimelineWindow.__init__ COMPLETE")
        debug_log(f"{'='*60}\n")

    def launch_preview(self):
        """Launch video preview window"""
        chat = getattr(self, 'llm_chat', None)
        self.preview_window = TimelineWithPreview.launch_preview(self, chat_widget=chat)

    def closeEvent(self, event):
            """Close preview when timeline closes.

            Important: we deliberately do NOT stop()/destroy the QMediaPlayers
            here. On a 4K FFmpeg-backed player, stop()/setSource()/destruction
            synchronously wait on the decoder thread and freeze the main thread
            for ~30s. Instead we pause decoding + mute audio (both instant). The
            window is kept alive and reused on the next open (see main.py); the
            decoders are reaped by the hard-exit at app close.
            """
            # ── stop the true-live face worker thread cleanly ──
            # Do this FIRST, before the player/sink it taps is paused.
            try:
                if hasattr(self, 'realtime_preview') and self.realtime_preview:
                    self.realtime_preview.shutdown_live_face()
                    self.realtime_preview.shutdown_outlines()
            except Exception:
                pass

            # Mute audio (instant) so nothing is audible after close.
            audio_outputs = []
            if hasattr(self, 'audio_output') and self.audio_output is not None:
                audio_outputs.append(self.audio_output)
            if (hasattr(self, 'realtime_preview') and self.realtime_preview
                    and getattr(self.realtime_preview, '_audio', None) is not None):
                audio_outputs.append(self.realtime_preview._audio)
            for ao in audio_outputs:
                try:
                    ao.setMuted(True)
                except Exception:
                    pass

            # PAUSE (not stop) each player so paused-but-alive players don't keep
            # burning CPU on 4K software decode.
            players = []
            if hasattr(self, 'video_player'):
                players.append(self.video_player)
            if hasattr(self, 'realtime_preview') and self.realtime_preview:
                players.append(self.realtime_preview.player)
            for p in players:
                try:
                    p.pause()
                except Exception:
                    pass

            # Stop edit playback timers
            try:
                if hasattr(self, '_edit_clip_timer'):
                    self._edit_clip_timer.stop()
                if hasattr(self, '_edit_progress_timer'):
                    self._edit_progress_timer.stop()
            except Exception:
                pass

            # Stop the realtime preview's periodic memory-logging timer
            try:
                if (hasattr(self, 'realtime_preview') and self.realtime_preview
                        and hasattr(self.realtime_preview, '_memory_timer')):
                    self.realtime_preview._memory_timer.stop()
            except Exception:
                pass

            # Auto-save the edit timeline so manual clip edits aren't lost on
            # close. Only writes when the user actually changed the clips.
            try:
                if (hasattr(self, 'edit_scene') and self.edit_scene is not None
                        and self.edit_scene.clips
                        and self.edit_scene.has_unsaved_edits()):
                    if self.edit_scene.save_clips_to_cache():
                        print(f"💾 Auto-saved {len(self.edit_scene.clips)} edit "
                              f"clips on close")
            except Exception as e:
                print(f"⚠️ Edit autosave on close failed: {e}")

            # Tear down the thumbnail worker + hover popup
            try:
                if hasattr(self, 'edit_scene') and self.edit_scene is not None:
                    self.edit_scene.cleanup()
            except Exception:
                pass

            if hasattr(self, 'preview_window') and self.preview_window:
                self.preview_window.close()

            super().closeEvent(event)

    def _on_bbox_toggled(self, label: str):
        """Visual feedback when overlay is toggled."""
        is_original = (label == "🎥 Original")
        state = "Original" if is_original else f"Overlay: {label}"
        self.statusBar().showMessage(f"Video source: {state}", 3000)

        # Hide detection panel when viewing annotated video (avoids double info)
        if hasattr(self, 'detection_panel'):
            self.detection_panel.setVisible(is_original)

    def create_video_preview_dock(self):
        """
        Create video preview dock with dual overlay modes:
          - Off:     Plain video (QVideoWidget)
          - Live:    Real-time bbox overlay from cache (QGraphicsVideoItem + scene)
          - Precomp: Pre-rendered annotated video swap (bbox_overlay.py)
        """
        from PySide6.QtCore import Qt, QUrl
        from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
        from PySide6.QtMultimediaWidgets import QVideoWidget
        from PySide6.QtWidgets import QStackedWidget

        dock = QDockWidget("Video Preview", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)

        preview_widget = QWidget()
        layout = QVBoxLayout(preview_widget)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # ──────────────────────────────────────────────────────────
        # Mode selector row
        # ──────────────────────────────────────────────────────────
        mode_row = QHBoxLayout()

        mode_label = QLabel("Overlay:")
        mode_label.setStyleSheet("color: #cccccc; font-weight: bold;")
        mode_row.addWidget(mode_label)

        self.overlay_mode_combo = QComboBox()
        self.overlay_mode_combo.addItems([
            "Off",
            "Live (cache)",
            "Live (real-time)",
            "Precomp (swap video)",
        ])
        self.overlay_mode_combo.setToolTip(
            "Off — plain video, no overlays\n"
            "Live — real-time bboxes from cache (needs bbox data)\n"
            "Precomp — swap to pre-rendered annotated video"
        )
        self.overlay_mode_combo.setStyleSheet("""
            QComboBox {
                background-color: #141414; color: #ddd;
                border: 1px solid #3a3a3a; border-radius: 4px;
                padding: 4px 8px; min-width: 160px;
            }
            QComboBox:hover { border-color: #5a5a5a; }
            QComboBox::drop-down { border: none; }
            QComboBox QAbstractItemView {
                background-color: #141414; color: #ddd;
                selection-background-color: #2f81f7;
            }
        """)
        mode_row.addWidget(self.overlay_mode_combo)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        # ──────────────────────────────────────────────────────────
        # Stacked video area: page 0 = QVideoWidget, page 1 = Live overlay
        # ──────────────────────────────────────────────────────────
        video_and_info = QSplitter(Qt.Orientation.Horizontal)
        self._video_info_splitter = video_and_info

        # -- Left: stacked video widget --
        self.preview_stack = QStackedWidget()

        # Page 0: single persistent GPU video surface (QML VideoOutput) used for
        # BOTH normal and VR (Off + Precomp modes). VR is just a left-eye crop
        # toggled on this same surface (video_view.set_vr_mode) — no surface is
        # ever created or destroyed. That's deliberate: a QQuickWidget owns a D3D
        # swapchain that RTSS/MSI-Afterburner paints its OSD onto, and it does NOT
        # release that swapchain promptly, so any second surface (or a
        # create/destroy per VR toggle) makes the OSD appear twice. One persistent
        # surface == one swapchain == one OSD, on the video.
        self.video_view = VRVideoView()
        # Small floor so the left dock can shrink in a non-maximized window
        # (it shares the vertical band with the timeline; a tall floor here
        # pushes the bottom LLM dock off-screen). The splitter still gives it a
        # comfortable size by default.
        self.video_view.setMinimumSize(240, 135)
        self.video_view.set_vr_mode(False)   # full-frame until VR is enabled
        self.preview_stack.addWidget(self.video_view)  # index 0

        # Page 1: Live real-time overlay
        self.realtime_preview = None
        try:
            from video_ai_editor.realtime_overlay import RealtimeOverlayPreview
            self.realtime_preview = RealtimeOverlayPreview(
                video_path=self.video_path,
                cache_data=self.cache_data,
            )
            self.preview_stack.addWidget(self.realtime_preview)  # index 1
            print(f"✅ Live overlay loaded ({self.realtime_preview.get_detection_count()} detections)")
        except ImportError as e:
            print(f"⚠️ realtime_overlay not available: {e}")
        except Exception as e:
            print(f"⚠️ realtime_overlay init failed: {e}")
            import traceback; traceback.print_exc()

        self.preview_stack.setCurrentIndex(0)
        video_and_info.addWidget(self.preview_stack)

        # -- Right: Detection info panel --
        self.detection_panel = QLabel("No detections")
        self.detection_panel.setWordWrap(True)
        self.detection_panel.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.detection_panel.setMinimumWidth(180)
        self.detection_panel.setMaximumWidth(280)
        self.detection_panel.setStyleSheet("""
            QLabel {
                background-color: #0a0a0a;
                color: #d4d4d4;
                border: 1px solid #3a3a3a;
                border-radius: 4px;
                padding: 8px;
                font-family: 'Consolas', monospace;
                font-size: 11px;
            }
        """)
        video_and_info.addWidget(self.detection_panel)
        video_and_info.setSizes([500, 200])

        layout.addWidget(video_and_info, 1)

        # ──────────────────────────────────────────────────────────
        # Media player (shared — used in Off + Precomp modes)
        # ──────────────────────────────────────────────────────────
        self.video_player = QMediaPlayer()
        self.audio_output = follow_system_default(QAudioOutput())
        self.video_player.setAudioOutput(self.audio_output)
        self.video_player.setVideoOutput(self.video_view.video_output)
        self.video_view.attach_player(self.video_player)  # crop tracks real resolution
        # Right-click on the plain video: what the Live overlay's right-click
        # offers, without switching the overlay on.
        self._pending_box_name = None
        self.video_view.context_requested.connect(self._on_plain_video_context)
        self.video_view.region_drawn.connect(self._on_plain_video_region)
        self.video_player.setSource(QUrl.fromLocalFile(self.video_path))
        self.audio_output.setVolume(0.8)

        # Active player pointer — switches between shared and live
        self._active_player = self.video_player

        # ──────────────────────────────────────────────────────────
        # Transport controls
        # ──────────────────────────────────────────────────────────
        # A row that wraps. As one unbreakable line it was 848px wide, and a
        # dock cannot be narrower than its widest row — so the preview alone
        # claimed most of a laptop screen before the timeline got any.
        controls_widget = FlowRow(spacing=6, margins=(0, 4, 0, 0))
        controls_layout = controls_widget.flow

        # Play button
        self.play_btn = QPushButton("▶ Play")
        self.play_btn.clicked.connect(self.toggle_video_playback)
        self.play_btn.setStyleSheet("""
            QPushButton {
                background-color: #2f81f7; color: white; font-weight: bold;
                padding: 4px 8px; border-radius: 4px; min-width: 80px;
            }
            QPushButton:hover { background-color: #4a90f5; }
        """)
        controls_layout.addWidget(self.play_btn)

        # Time slider, in milliseconds rather than 0-100 percent. At 100 steps
        # one step is 1% of the file — 36 seconds of an hour-long video — so
        # asking for a spot near where the playhead already was landed on the
        # value the slider already had, no valueChanged was emitted, and the
        # seek never happened. The real range is set once the duration is known.
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.setSingleStep(1000)     # arrow keys: a second
        self.time_slider.setPageStep(10000)      # page keys: ten seconds
        self.time_slider.sliderPressed.connect(self._on_slider_pressed)
        self.time_slider.sliderReleased.connect(self._on_slider_released)
        self.time_slider.valueChanged.connect(self.seek_video)
        # It takes whatever its line has spare; this is the least it is any
        # use at, and so the point at which it moves to a line with more.
        self.time_slider.setMinimumWidth(120)
        controls_layout.addWidget(self.time_slider)

        # The clock, which a click turns into "go to time" (video_ai_editor/clock_field.py).
        self.preview_time_label = ClockField()
        self.preview_time_label.jumpRequested.connect(self._jump_to_time)
        controls_layout.addWidget(self.preview_time_label)
        go_to_time = QShortcut(QKeySequence("Ctrl+G"), self)
        go_to_time.activated.connect(self.preview_time_label.start_editing)

        # Show detections checkbox
        self.show_detections_checkbox = QCheckBox("Show Detections")
        self.show_detections_checkbox.setChecked(True)
        self.show_detections_checkbox.stateChanged.connect(self._toggle_detection_panel)
        controls_layout.addWidget(self.show_detections_checkbox)

        # VR half-frame checkbox
        self.vr_mode_checkbox = QCheckBox("VR Half-Frame")
        self.vr_mode_checkbox.setToolTip(
            "Show only the left half of the frame (side-by-side 3D / 180° VR videos)"
        )
        self.vr_mode_checkbox.stateChanged.connect(self._toggle_vr_mode)
        controls_layout.addWidget(self.vr_mode_checkbox)

        controls_layout.addStretch()

        # Volume
        volume_layout = QHBoxLayout()
        self.mute_btn = QPushButton("🔊")
        self.mute_btn.setFixedWidth(36)
        self.mute_btn.setCheckable(True)
        self.mute_btn.setToolTip("Mute / Unmute")
        self.mute_btn.setStyleSheet("""
            QPushButton { background: transparent; border: none; font-size: 16px; }
            QPushButton:checked { color: #ff4444; }
        """)
        self.mute_btn.toggled.connect(self.toggle_mute)
        volume_layout.addWidget(self.mute_btn)
        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(80)
        self.volume_slider.valueChanged.connect(self.set_volume)
        self.volume_slider.setFixedWidth(80)
        volume_layout.addWidget(self.volume_slider)
        controls_layout.addLayout(volume_layout)

        layout.addWidget(controls_widget)

        # ──────────────────────────────────────────────────────────
        # Precomp overlay controls (bbox_overlay.py)
        # ──────────────────────────────────────────────────────────
        self.bbox_manager = None
        try:
            from video_ai_editor.bbox_overlay import AnnotatedVideoManager
            self.bbox_manager = AnnotatedVideoManager(
                video_path=self.video_path,
                cache_data=self.cache_data,
                player=self.video_player,
                parent=self,
            )

            # Create widget but start hidden (only shown in Precomp mode)
            self._precomp_widget = self.bbox_manager.create_toggle_widget()
            self._precomp_widget.setVisible(False)
            layout.addWidget(self._precomp_widget)

            # Connect source change signal
            self.bbox_manager.source_changed.connect(self._on_bbox_toggled)

            print(f"✅ Precomp overlay manager ready")
        except ImportError as e:
            print(f"⚠️ bbox_overlay not available: {e}")
            self._precomp_widget = None
        except Exception as e:
            print(f"⚠️ bbox_overlay init failed: {e}")
            import traceback; traceback.print_exc()
            self._precomp_widget = None

        # ──────────────────────────────────────────────────────────
        # Connect shared player signals
        # ──────────────────────────────────────────────────────────
        self.video_player.durationChanged.connect(self.update_video_duration)
        self.video_player.positionChanged.connect(self._on_shared_player_position)
        self.video_player.playbackStateChanged.connect(self.update_play_button)

        # Connect live player signals (if available)
        if self.realtime_preview is not None:
            live_player = self.realtime_preview.player
            live_player.durationChanged.connect(self.update_video_duration)
            live_player.positionChanged.connect(self._on_live_player_position)
            live_player.playbackStateChanged.connect(self.update_play_button)

        # ──────────────────────────────────────────────────────────
        # Connect mode selector (after everything is built)
        # ──────────────────────────────────────────────────────────
        self.overlay_mode_combo.currentTextChanged.connect(self._on_overlay_mode_changed)

        # avoid-set: identities the render should exclude
        self.avoided_identity_ids = set()
        if self.realtime_preview is not None:
            self.realtime_preview.avoid_person_requested.connect(self._on_avoid_person)
            self.realtime_preview.more_like_requested.connect(
                self._on_more_like_requested)

        # The live preview built its own audio output before the volume controls
        # existed — line them all up with the slider now.
        self._apply_audio_state()

        dock.setWidget(preview_widget)
        return dock

    def _on_plain_video_context(self, global_pos):
        """Right-click on the plain video (Off / Precomp): teach a model from a
        box drawn on the paused frame (video_ai_editor.teach_from_box)."""
        from PySide6.QtWidgets import QMenu

        from llm.more_like_these import MENU_TEXT as MORE_LIKE_MENU_TEXT
        from video_ai_editor import teach_from_box

        if not getattr(self, "video_path", ""):
            return
        menu = QMenu(self)
        a_model = menu.addAction(teach_from_box.MENU_TEXT)
        a_like = menu.addAction(MORE_LIKE_MENU_TEXT)
        chosen = menu.exec(global_pos)
        if chosen is a_like:
            self._on_more_like_requested(self.video_player.position() / 1000.0)
            return
        if chosen is not a_model:
            return
        name = teach_from_box.ask_model_name(self)
        if name is None:
            return
        self._pending_box_name = name
        # The box is taken from the frame on screen, so hold that frame still.
        self.video_player.pause()
        self.video_view.begin_region_draw()

    def _on_more_like_requested(self, seconds):
        """Right-click on the video, "More like this moment": the frame on
        screen is right, so rank the whole video by likeness to it. The search
        panel does it (llm.more_like_these) and owns the examples, so each
        further moment confirmed this way adds to them until a new search."""
        chat = getattr(self, "llm_chat", None)
        if chat is None or not hasattr(chat, "more_like_moment"):
            self.statusBar().showMessage(
                "⚠️ Open the assistant panel first: it holds the search.", 5000)
            return
        done, message = chat.more_like_moment(float(seconds))
        if done:
            self.statusBar().showMessage(message, 8000)
        else:
            # Nobody is looking at the chat after a right-click on the video.
            QMessageBox.information(self, "More like this", message)

    def _on_plain_video_region(self, roi):
        """A box was drawn on the plain video after "Teach a model…"."""
        from video_ai_editor import teach_from_box

        name, self._pending_box_name = self._pending_box_name, None
        if not name:
            return
        seconds = self.video_player.position() / 1000.0
        teach_from_box.teach(self, self.video_path, roi, seconds, name)

    def _on_overlay_mode_changed(self, text):
        """Switch between Off / Live / Precomp overlay modes."""

        # Capture current position from whichever player is active
        current_pos = self._active_player.position()
        was_playing = (
            self._active_player.playbackState() == QMediaPlayer.PlayingState
        )

        # Pause the outgoing player
        self._active_player.pause()

        # The incoming player has its own audio output — make sure it starts on
        # the volume/mute the user set, not on whatever it was left at.
        self._apply_audio_state()

        if "Live" in text:
            # ── Switch to Live real-time overlay ──
            if self.realtime_preview is None:
                self.statusBar().showMessage(
                    "⚠️ Live overlay not available — module not loaded", 3000
                )
                self.overlay_mode_combo.blockSignals(True)
                self.overlay_mode_combo.setCurrentText("Off")
                self.overlay_mode_combo.blockSignals(False)
                return

            self.preview_stack.setCurrentIndex(1)
            self._active_player = self.realtime_preview.player

            # Hide precomp controls
            if self._precomp_widget:
                self._precomp_widget.setVisible(False)

            # Sync position only — do NOT play+pause to force a frame.
            # On 4K video a 100ms play burst decodes ~6 frames through QGraphicsScene,
            # which hangs the main thread. A stopped player shows nothing on a
            # seek, though (the overlay's player has never played when it is
            # first switched to): _seek_showing pauses it first, which decodes
            # the one frame and nothing more.
            self._seek_showing(self._active_player, current_pos)
            if was_playing:
                self._active_player.play()

            # Refit view after video dimensions are known
            QTimer.singleShot(200, self.realtime_preview._view._fit_video)

            # only the "real-time" variant runs face recognition
            is_realtime = ("real-time" in text)
            self.realtime_preview.set_live_face_enabled(is_realtime)

            if is_realtime:
                self.statusBar().showMessage(
                    "🟢 Live (real-time) — recognising faces on the current frame", 3000
                )
            else:
                count = self.realtime_preview.get_detection_count()
                self.statusBar().showMessage(
                    f"🎯 Live (cache) — {count} detections from cache", 3000
                )

            count = self.realtime_preview.get_detection_count()
            self.statusBar().showMessage(
                f"🎯 Live overlay mode — {count} detections from cache", 3000
            )
            
        elif "Precomp" in text:
            # leaving Live → stop real-time face recognition
            if self.realtime_preview is not None:
                self.realtime_preview.set_live_face_enabled(False)

            # ── Switch to Precomp (annotated video swap) ──
            self._active_player = self.video_player

            # Single persistent surface — just route the player to it and set the
            # crop from the VR checkbox. No surface swap → RTSS keeps one OSD.
            self.video_player.setVideoOutput(self.video_view.video_output)
            self.preview_stack.setCurrentIndex(0)
            vr_on = hasattr(self, 'vr_mode_checkbox') and self.vr_mode_checkbox.isChecked()
            self.video_view.set_vr_mode(vr_on)

            # Show precomp controls
            if self._precomp_widget:
                self._precomp_widget.setVisible(True)

            # Sync position
            self._seek_showing(self._active_player, current_pos)
            if was_playing:
                self._active_player.play()

            self.statusBar().showMessage(
                "🎬 Precomp mode — select annotated video from dropdown", 3000
            )

        else:
            # ── leaving Live → stop real-time face recognition ──
            if self.realtime_preview is not None:
                self.realtime_preview.set_live_face_enabled(False)

            # ── Off mode ──
            self.preview_stack.setCurrentIndex(0)
            self._active_player = self.video_player

            # Single persistent surface — route the player to it and set the crop
            # from the VR checkbox. No surface swap → RTSS keeps one OSD.
            self.video_player.setVideoOutput(self.video_view.video_output)
            vr_on = hasattr(self, 'vr_mode_checkbox') and self.vr_mode_checkbox.isChecked()
            self.video_view.set_vr_mode(vr_on)

            # Reset to original video if bbox_manager swapped it
            if self.bbox_manager and self.bbox_manager._current_source != "🎥 Original":
                self.bbox_manager._switch_to("🎥 Original")

            # Hide precomp controls
            if self._precomp_widget:
                self._precomp_widget.setVisible(False)

            # Sync position
            self._seek_showing(self._active_player, current_pos)
            if was_playing:
                self._active_player.play()

            self.statusBar().showMessage("Video overlay off", 3000)

    def _on_shared_player_position(self, position):
        """Position updates from shared player (Off + Precomp modes)."""
        if self._active_player is not self.video_player:
            return  # Ignore if live mode is active
        self._handle_position_update(position)

    def _on_live_player_position(self, position):
        """Position updates from live overlay player."""
        if self.realtime_preview is None:
            return
        if self._active_player is not self.realtime_preview.player:
            return  # Ignore if not in live mode
        self._handle_position_update(position)

    def _handle_position_update(self, position):
        """Shared logic for any player position update."""
        if self._block_position_updates:
            return
        duration = self._active_player.duration()
        if duration <= 0:
            return

        # Update slider (same milliseconds the player reports)
        self.time_slider.blockSignals(True)
        if self.time_slider.maximum() != duration:
            self.time_slider.setRange(0, int(duration))
        self.time_slider.setValue(int(position))
        self.time_slider.blockSignals(False)

        # Update time display
        self.update_time_display(position)

        # Update detection panel
        time_seconds = position / 1000.0
        self._update_detection_panel(time_seconds)

        # Update signal timeline playhead during playback
        if self._active_player.playbackState() == QMediaPlayer.PlayingState:
            self.current_time = time_seconds
            self.signal_scene.set_current_time(self.current_time)
            if hasattr(self, 'signal_view'):
                self.signal_view.ensure_time_visible(self.current_time,
                                                     during_playback=True)
        
        # Sync transcript panel
        if hasattr(self, 'transcript_panel'):
            self.transcript_panel.update_current_time(self.current_time)

    def _toggle_detection_panel(self, state):
        """Show/hide detection panel"""
        if not hasattr(self, 'detection_panel'):
            return
        if not hasattr(self, '_video_info_splitter'):
            return
        
        splitter = self._video_info_splitter
        
        if state:
            # Save didn't exist yet? Use defaults
            saved = getattr(self, '_det_panel_saved_sizes', [500, 200])
            self.detection_panel.setVisible(True)
            self.detection_panel.setMinimumWidth(180)
            # Force splitter to give it space
            QTimer.singleShot(50, lambda: splitter.setSizes(saved))
            self._update_detection_panel(self.current_time)
        else:
            # Save current sizes before hiding
            self._det_panel_saved_sizes = splitter.sizes()
            self.detection_panel.setVisible(False)

    def _detect_vr_layout(self):
        """Tick the VR box ourselves when the footage is side-by-side.

        The box was always there, and every view already knew how to crop —
        what was missing was anyone noticing. Left untouched on VR footage the
        filmstrip is the worst offender, because a thumbnail slot centre-crops
        onto the seam between the eyes and shows the one strip of the frame
        with nothing in it.

        Ticking the real checkbox rather than setting a flag is deliberate: it
        runs the same path as a click, so nothing can be reached by the
        detector that a person cannot reach by unticking it. Never overrides a
        box already ticked, and says on the status bar what it did.
        """
        checkbox = getattr(self, 'vr_mode_checkbox', None)
        if checkbox is None or checkbox.isChecked():
            return
        try:
            from modules.media.vr_detect import probe
            layout = probe(self.video_path)
        except Exception as e:
            print(f"⚠️ Could not check the frame layout: {e}")
            return

        print(f"🥽 Frame layout: {layout.reason}")
        if not layout.side_by_side:
            return
        checkbox.setChecked(True)          # fires _toggle_vr_mode, as a click would
        self.statusBar().showMessage(
            "🥽 Side-by-side VR — showing the left eye. "
            "Untick “VR Half-Frame” for the whole frame.", 10000)

    @Slot(int)
    def _toggle_vr_mode(self, state):
        enabled = bool(state)

        # Off / Precomp play through the single persistent surface, so VR is just
        # a crop toggle on that same surface — no widget/stack/swapchain change,
        # which is what keeps RTSS drawing exactly one OSD. In Live mode the
        # realtime widget has its own surface; setting the crop on the (hidden)
        # main surface too is harmless.
        self.video_view.set_vr_mode(enabled)

        # Thumbnails + live overlay view + face controller follow the same flag.
        if hasattr(self, 'edit_scene') and self.edit_scene is not None:
            self.edit_scene.set_vr_mode(enabled)
        # The signal timeline's filmstrip lane draws from a cache of its own,
        # and used to be the one view left showing both eyes with the seam
        # down the middle of every thumbnail.
        if getattr(self, 'signal_scene', None) is not None:
            self.signal_scene.set_vr_mode(enabled)
        if hasattr(self, 'realtime_preview') and self.realtime_preview is not None:
            self.realtime_preview._view.set_vr_mode(enabled)
            if self.realtime_preview._live_face is not None:
                self.realtime_preview._live_face.set_vr_mode(enabled)
            if self.realtime_preview._live_overlay is not None:
                self.realtime_preview._live_overlay.set_vr_mode(enabled)

    def _update_detection_panel(self, time_seconds):
        """Update detection info panel with actions/objects at current time"""
        if not hasattr(self, 'detection_panel') or not self.detection_panel.isVisible():
            return
        if not self.cache_data:
            return
        
        time_window = 1.0
        lines = []
        
        # ── Actions ──
        actions = []
        for act in self.cache_data.get('actions', []):
            ts = act.get('timestamp', -999)
            if abs(ts - time_seconds) > time_window:
                continue
            name = act.get('action_name') or act.get('action', '?')
            conf = act.get('confidence', 0)
            model = act.get('model_type', '')
            actions.append((name, conf, model))
        
        actions.sort(key=lambda x: x[1], reverse=True)
        
        if actions:
            lines.append('<b style="color: #cccccc;">━━ ACTIONS ━━</b>')
            for name, conf, model in actions[:5]:
                # Confidence bar using block chars
                bar_len = int(conf * 12)
                bar = '█' * bar_len + '░' * (12 - bar_len)
                
                if 'custom' in model:
                    color = '#00ff00'
                elif 'siglip' in model:
                    color = '#0080ff'
                else:
                    color = '#00a5ff'
                
                tag = f' <span style="color:#888;">[{model}]</span>' if model else ''
                lines.append(
                    f'<span style="color:{color};">{bar} {conf:.0%}</span><br>'
                    f'  <b>{name}</b>{tag}'
                )
            lines.append('')
        
        # ── Objects ──
        objects = []
        for obj_entry in self.cache_data.get('objects', []):
            ts = obj_entry.get('timestamp', -999)
            if abs(ts - time_seconds) > time_window:
                continue
            for obj_name in obj_entry.get('objects', []):
                if isinstance(obj_name, str) and obj_name not in objects:
                    objects.append(obj_name)
        
        if objects:
            lines.append('<b style="color: #80ff80;">━━ OBJECTS ━━</b>')
            for obj in objects[:8]:
                lines.append(f'  • {obj}')
            lines.append('')
        
        # ── Timestamp ──
        lines.insert(0, f'<b style="color: #00ffff; font-size: 13px;">{clock(time_seconds, 2)}</b>')
        
        if not actions and not objects:
            lines.append('<span style="color: #666;">No detections</span>')
        
        self.detection_panel.setText('<br>'.join(lines))

    def toggle_video_playback(self):
        self._space_plays_edit = False
        if self._active_player.playbackState() == QMediaPlayer.PlayingState:
            self._active_player.pause()
            self.play_btn.setText("▶ Play")
        else:
            self._active_player.play()
            self.play_btn.setText("⏸ Pause")
        self._log_audio_state("play/pause")

    def _log_audio_state(self, reason):
        """One debug-log line on where the sound is going, at each jump and
        play/pause. Sound was reported lost after jumping between scenes with
        nothing in the log to say why; this is what tells the next one apart:
        a muted output, a zero volume, a device that moved, a player with no
        audio track left, or the live player active instead of the shared one.
        """
        try:
            player = self._active_player
            ao = player.audioOutput()
            which = "live" if player is not getattr(self, 'video_player', None) else "shared"
            states = {QMediaPlayer.PlayingState: "playing", QMediaPlayer.PausedState: "paused",
                      QMediaPlayer.StoppedState: "stopped"}
            if ao is None:
                out = "NO audio output"
            else:
                out = (f"muted={ao.isMuted()} volume={ao.volume():.2f} "
                       f"device={ao.device().description()!r}")
            print(f"🔊 audio [{reason}] t={self.current_time:.2f}s player={which} "
                  f"{states.get(player.playbackState(), player.playbackState())} "
                  f"hasAudio={player.hasAudio()} track={player.activeAudioTrack()} "
                  f"{out} mute_btn={getattr(self, 'mute_btn', None) is not None and self.mute_btn.isChecked()} "
                  f"slider={getattr(self, 'volume_slider', None) and self.volume_slider.value()}")
        except Exception as e:  # noqa: BLE001 - a diagnostic never breaks playback
            print(f"🔊 audio [{reason}] state unreadable: {type(e).__name__}: {e}")

    def _on_slider_pressed(self):
        """Hold off position updates while the handle is held."""
        self._block_position_updates = True

    def _on_slider_released(self):
        """Let go of the handle: seek there, and always lift the hold.

        The hold used to be lifted only inside `seek_video`, which runs on
        valueChanged — so grabbing the handle and letting go without moving it
        far enough to change the value left updates blocked *for good*. The
        slider, the clock and the timeline playhead all froze while the video
        carried on playing, which read as playback having stopped.
        """
        self.seek_video(self.time_slider.value())

    @staticmethod
    def _seek_showing(player, position_ms):
        """Seek so the frame appears while paused.

        A QMediaPlayer in StoppedState accepts the position but renders
        nothing: the overlay's own player has never played when the viewer
        switches to it, and any player is stopped again after the end of the
        video, so the picture stayed black until a play/pause. Pausing first
        puts it in PausedState, where a seek decodes and shows exactly that
        frame (measured: 0 frames after a stopped seek, 1 after pause+seek).
        """
        if player.playbackState() == QMediaPlayer.StoppedState:
            player.pause()
        player.setPosition(position_ms)

    def seek_video(self, position_ms):
        """Seek the video to a slider position, in milliseconds."""
        duration = self._active_player.duration()
        if duration <= 0:
            # Nothing to seek within — but never leave the hold behind us.
            self._block_position_updates = False
            return

        self._block_position_updates = True
        new_position_ms = max(0, min(int(position_ms), duration))
        self._seek_showing(self._active_player, new_position_ms)

        # Update everything immediately — don't wait for positionChanged,
        # which won't fire reliably while the player is paused.
        self.update_time_display(new_position_ms)

        seconds = new_position_ms / 1000.0
        self.current_time = seconds
        self._update_detection_panel(seconds)

        if hasattr(self, 'signal_scene'):
            self.signal_scene.set_current_time(seconds)
        if hasattr(self, 'signal_view'):
            self.signal_view.ensure_time_visible(seconds)

        QTimer.singleShot(200, lambda: setattr(self, '_block_position_updates', False))

    def _audio_outputs(self):
        """Every QAudioOutput the preview can play through.

        The live overlay owns its own player and audio output, so the volume
        slider and the mute button have to drive both — otherwise they do
        nothing in Live mode (cache or real-time) and the live player just
        keeps whatever volume it was constructed with.
        """
        outs = [getattr(self, 'audio_output', None)]
        if getattr(self, 'realtime_preview', None) is not None:
            outs.append(getattr(self.realtime_preview, 'audio_output', None))
        return [ao for ao in outs if ao is not None]

    def _apply_audio_state(self):
        """Push the current slider + mute state onto every audio output."""
        muted = hasattr(self, 'mute_btn') and self.mute_btn.isChecked()
        volume = 0.0 if muted else self.volume_slider.value() / 100.0
        for ao in self._audio_outputs():
            ao.setVolume(volume)

    def set_volume(self, value):
        """Set video volume"""
        self._apply_audio_state()

    def toggle_mute(self, muted):
        """Toggle audio mute"""
        # The slider keeps its value while muted, so it is the pre-mute volume.
        self.mute_btn.setText("🔇" if muted else "🔊")
        self.volume_slider.setEnabled(not muted)
        self._apply_audio_state()

    def update_video_duration(self, duration):
        """Update video duration display"""
        if duration > 0:
            # Signals blocked: growing the range moves the handle, and a seek
            # to wherever it happens to land is not what loading a file means.
            self.time_slider.blockSignals(True)
            self.time_slider.setRange(0, int(duration))
            self.time_slider.blockSignals(False)
            self.total_duration_str = clock(duration // 1000)
            self.update_time_display(self.video_player.position())

            # --- SYNC DIAGNOSTIC ---------------------------------------------
            # The waveform/actions are laid out on a scene of width
            # (self.video_duration * pixels_per_second), but the playhead tracks
            # the QMediaPlayer clock. If the player's real duration disagrees with
            # the cache duration, signals desync. Log both so we can see the gap.
            if not getattr(self, "_logged_duration_sync", False):
                self._logged_duration_sync = True
                player_dur = duration / 1000.0
                cache_dur = float(getattr(self, "video_duration", 0) or 0)
                wf_len = len(self.waveform) if getattr(self, "waveform", None) else 0
                delta = player_dur - cache_dur
                debug_log(
                    f"⏱ SYNC: player_duration={player_dur:.3f}s "
                    f"cache/scene video_duration={cache_dur:.3f}s "
                    f"delta(player-cache)={delta:+.3f}s waveform_points={wf_len}"
                )
                if abs(delta) > 0.3:
                    debug_log(
                        f"⚠️ SYNC: duration mismatch {delta:+.3f}s — waveform is "
                        f"stretched over cache duration while the playhead uses the "
                        f"player clock, so they will drift by ~{abs(delta):.2f}s by the end."
                    )

    def update_time_display(self, position):
        current_time_str = clock(position // 1000)
        # The status bar's precise time follows playback too; it used to move
        # only on a click or a seek and sat frozen while the video played.
        if hasattr(self, 'time_label'):
            self.time_label.setText(clock(position / 1000.0, 3))
        if hasattr(self, 'total_duration_str'):
            self.preview_time_label.show_time(f"{current_time_str} / {self.total_duration_str}")
        else:
            self.preview_time_label.show_time(current_time_str)

    def update_play_button(self, state):
        """Update play button based on playback state"""
        if state == QMediaPlayer.PlayingState:
            self.play_btn.setText("⏸ Pause")
        else:
            self.play_btn.setText("▶ Play")

    def _apply_pending_waveform(self):
        if hasattr(self, '_pending_waveform_data'):
            data = self._pending_waveform_data
            delattr(self, '_pending_waveform_data')

            if not hasattr(self, 'signal_scene') or self.signal_scene is None:
                print("⚠️ No signal_scene yet, cannot apply waveform")
                return

            self.update_waveform_data(data)

    def load_waveform_from_cache(self):
        """Try to load waveform from cache data"""
        try:
            if not self.cache_data:
                return None

            # Check under audio key (where it gets saved)
            audio = self.cache_data.get('audio', {})
            if isinstance(audio, dict):
                waveform_data = audio.get('waveform')
                if waveform_data and len(waveform_data) > 0:
                    print(f"✅ Loaded waveform from cache audio key ({len(waveform_data)} points)")
                    return waveform_data

            # Fallback: check legacy locations
            waveform_data = self.cache_data.get('waveform_data')
            if waveform_data and len(waveform_data) > 0:
                print(f"✅ Loaded waveform from cache waveform_data ({len(waveform_data)} points)")
                return waveform_data

            print("⚠️ No waveform found in cache")
        except Exception as e:
            print(f"⚠️ Could not load cached waveform: {e}")

        return None

    def init_waveform(self):
        """Initialize waveform visualization in background with better debugging"""
        # First check if video even has audio
        try:
            from modules.media.ffmpeg_tools import probe
            streams = probe(self.video_path, timeout=8).get("streams") or []

            if not any(s.get("codec_type") == "audio" for s in streams):
                print("⚠️ Video has NO AUDIO STREAM → no waveform possible")
                self.statusBar().showMessage("Video has no audio track", 5000)
                return
            else:
                print("✓ Video contains audio stream")
        except Exception as e:
            print(f"⚠️ Could not check audio stream: {e}")

        # Start extraction in background
        import threading

        def extract_waveform():
            print("🎵 [thread] Starting waveform extraction...")
            visualizer = WaveformVisualizer(self.video_path)
            data = visualizer.extract_waveform()

            if data is None:
                print("❌ [thread] extract_waveform() returned None")
                self.waveform_ready.emit(None)
            else:
                print(f"✅ [thread] extract_waveform() returned list len={len(data)} first={data[0] if data else None}")
                self.waveform_ready.emit(data)
            # NOTE: do NOT use QTimer.singleShot here — this runs in a plain
            # Python thread with no Qt event loop, so the timer never fires.
            # Delivery happens via the waveform_ready queued connection.

        thread = threading.Thread(target=extract_waveform, daemon=True)
        thread.start()

    def _on_waveform_ready(self, data):
        """GUI-thread slot for waveform_ready (queued from the worker thread)."""
        print(f"🧵 [ui] waveform_ready received ({len(data) if data else 0} points)")
        if data is None:
            self.statusBar().showMessage("Failed to extract waveform (None)", 6000)
        else:
            self.update_waveform_data(data)

    def update_waveform_data(self, waveform_data):
        print(f"🧩 update_waveform_data() called with {len(waveform_data) if waveform_data else 0} points")
        
        if not waveform_data or len(waveform_data) == 0:
            print("❌ No waveform data received → skipping update")
            return
        
        print(f"✅ update_waveform_data received: {len(waveform_data)} points")
        
        self.waveform = waveform_data
        self.save_waveform_to_cache(waveform_data)
        
        if hasattr(self, 'signal_scene') and self.signal_scene is not None:
            # Update scene with new waveform data — set_waveform_data also
            # updates visible_layers['waveform'] and triggers build_timeline,
            # so the layer checkbox in Visible Layers picks up the change.
            self.signal_scene.set_waveform_data(waveform_data)

            # Force a view update
            QTimer.singleShot(150, lambda: self.signal_view.viewport().update())
            
            self.statusBar().showMessage(
                f"✅ Waveform loaded ({len(waveform_data)} points)", 5000
            )
        else:
            print(f"Scene not ready yet, storing waveform data")
            self._pending_waveform_data = waveform_data

    def refresh_visual_query_checkboxes(self):
        """One checkbox per searched object, under the Visual Search layer.

        The scene already filters both the bars and the ◀ ▶ navigation by
        visible_visual_queries (see SignalTimelineScene._nav_timestamps_visual_search),
        and set_visual_query_filter already drives it — this is the control that
        was missing, which is why the arrows walked every object at once.
        """
        box = getattr(self, '_visual_query_box', None)
        scene = getattr(self, 'signal_scene', None)
        if box is None or scene is None:
            return

        layout = box.layout()
        while layout.count():                       # drop the previous rows
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
        self.visual_query_checkboxes = {}

        queries = list(getattr(scene, 'visual_queries', []) or [])
        if queries:
            layout.addWidget(self._build_visual_query_header())

        for query in queries:
            count = len(scene.get_visual_findings(query))
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)

            checkbox = QCheckBox(f"{query} ({count})")
            checkbox.setChecked(scene.visible_visual_queries.get(query, True))
            checkbox.setToolTip(f"Show '{query}' bars, and let ◀ ▶ stop on them")
            # setChecked above runs before this connect, so it can't fire the toggle.
            checkbox.stateChanged.connect(
                lambda state, q=query: self._toggle_visual_query(q, state)
            )
            row_layout.addWidget(checkbox)
            row_layout.addStretch()

            remove = self._mini_button("✕", f"Remove all '{query}' findings")
            remove.clicked.connect(lambda _=False, q=query: self._remove_visual_query(q))
            row_layout.addWidget(remove)

            layout.addWidget(row)
            self.visual_query_checkboxes[query] = checkbox

        self._apply_visual_query_fold()

    def refresh_event_checkboxes(self):
        """One checkbox per composed event, nested under the EVENTS layer.

        The scene already filters bars and ◀ ▶ navigation by visible_events; this
        is the control for it in the Layers panel, alongside the Advanced
        dialog's Events tab (both drive the same scene state).
        """
        box = getattr(self, '_event_box', None)
        scene = getattr(self, 'signal_scene', None)
        if box is None or scene is None:
            return

        layout = box.layout()
        while layout.count():                       # drop the previous rows
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
        self.event_checkboxes = {}

        events = list(getattr(scene, 'event_types', []) or [])
        if events:
            layout.addWidget(self._build_event_header())

        # Counted from the cache rather than from the drawn bars — a hidden
        # event still needs its count shown.
        #
        # Moments, not seconds. This used to report seconds, which disagreed
        # with the ◀ ▶ counter beside the row for the same event: 119 against
        # 15, both describing the same thing. The number a person acts on is how
        # many places there are to go, so that is the one on the label; the
        # total length is real but secondary, and lives in the tooltip.
        times = {}
        for item in (scene.cache_data.get('objects') or []):
            for name in (item.get('objects') or []):
                if isinstance(name, str):
                    n = name.strip().title()
                    if n in events:
                        times.setdefault(n, []).append(
                            float(item.get('timestamp', 0)))

        gap = getattr(scene, 'EVENT_RUN_GAP', 2.0)
        for event in events:
            seconds = len(times.get(event, ()))
            moments = len(scene._run_starts(times.get(event, ()), gap))
            checkbox = QCheckBox(
                f"{event.replace('_', ' ')} ({moments})")
            checkbox.setChecked(scene.visible_events.get(event, True))
            checkbox.setToolTip(
                chr(10).join([
                    f"{moments} moment(s), {seconds}s in total.",
                    f"Show the '{event}' row, and let ◀ ▶ stop on it",
                ]))
            # setChecked runs before this connect, so it can't fire the toggle.
            checkbox.stateChanged.connect(
                lambda state, e=event: self._toggle_event(e, state)
            )
            layout.addWidget(checkbox)
            self.event_checkboxes[event] = checkbox

        self._apply_event_fold()

    def refresh_action_checkboxes(self):
        """One checkbox per action category, nested under the ACTIONS layer.

        The objects list below, for actions: a category is a row on the
        timeline, so this panel is where it gets shown and hidden. Drives the
        same scene state as the Advanced dialog, so the two cannot disagree.
        """
        box = getattr(self, '_action_box', None)
        scene = getattr(self, 'signal_scene', None)
        if box is None or scene is None:
            return

        layout = box.layout()
        while layout.count():                       # drop the previous rows
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
        self.action_checkboxes = {}

        names = [a for a in (getattr(scene, 'action_types', []) or [])
                 if a and a != 'Unknown']
        if names:
            layout.addWidget(self._build_action_header())

        # Bars as the ACTIONS row draws them at the current merge gap, so the
        # number moves with the Merge Signals slider and matches the timeline.
        counts = scene.action_bar_counts()

        for name in names:
            n = counts.get(name, 0)
            checkbox = QCheckBox(f"{name} ({n})")
            checkbox.setChecked(scene.visible_actions.get(name, True))
            checkbox.setToolTip(
                f"Show the '{name}' row ({n} bar{'s' if n != 1 else ''} at the "
                f"current merge gap), and let ◀ ▶ stop on it")
            # setChecked runs before this connect, so it can't fire the toggle.
            checkbox.stateChanged.connect(
                lambda state, a=name: self._toggle_action(a, state)
            )
            layout.addWidget(checkbox)
            self.action_checkboxes[name] = checkbox

        self._apply_action_fold()

    def _build_action_header(self) -> QWidget:
        """'Show: all / none' quick toggles above the action list."""
        header = QWidget()
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 2)
        hl.setSpacing(6)
        label = QLabel("Show:")
        label.setStyleSheet("color:#888;font-size:8pt;")
        hl.addWidget(label)
        all_btn = self._mini_button("all", "Show every action")
        all_btn.setFixedSize(24, 16)
        all_btn.clicked.connect(lambda: self._set_all_action_rows(True))
        hl.addWidget(all_btn)
        none_btn = self._mini_button("none", "Hide every action")
        none_btn.setFixedSize(30, 16)
        none_btn.clicked.connect(lambda: self._set_all_action_rows(False))
        hl.addWidget(none_btn)
        hl.addStretch()
        return header

    def _apply_action_fold(self):
        """Show/hide the action list; folded, the caret carries the count."""
        box = getattr(self, '_action_box', None)
        fold = getattr(self, '_action_fold', None)
        if box is None or fold is None:
            return
        boxes = getattr(self, 'action_checkboxes', {})
        expanded = getattr(self, '_action_rows_expanded', True)

        box.setVisible(bool(boxes) and expanded)
        fold.setVisible(bool(boxes))
        shown = sum(1 for cb in boxes.values() if cb.isChecked())
        total = len(boxes)
        if expanded:
            fold.setText("▾")
            fold.setToolTip("Hide the action list")
        else:
            fold.setText("▸" if shown == total else f"▸ {shown}/{total}")
            fold.setToolTip(f"Show the action list ({shown}/{total} visible)")

    def _toggle_action_fold(self):
        self._action_rows_expanded = not getattr(self, '_action_rows_expanded', True)
        self._apply_action_fold()

    def _toggle_action(self, name: str, state):
        visible = (state == Qt.CheckState.Checked.value)
        self.signal_scene.set_action_filter(name, visible)
        self._apply_action_fold()     # the collapsed caret tracks the count
        self.statusBar().showMessage(
            f"Showing '{name}'" if visible
            else f"Hiding '{name}' — ◀ ▶ now skip it",
            2000,
        )

    def _set_all_action_rows(self, visible: bool):
        """Show or hide every action at once — one rebuild, not one per action."""
        self.signal_scene.set_all_actions_visible(visible)
        self.refresh_action_checkboxes()
        self.statusBar().showMessage(
            "Showing all actions" if visible
            else "Hid all actions — ◀ ▶ have nothing to step",
            2000,
        )

    def refresh_object_checkboxes(self):
        """One checkbox per detected class, nested under the OBJECTS layer.

        The same shape the EVENTS group has had since composed events arrived,
        and the reason for it is the same: these are rows on the timeline, and
        the Layers panel is where rows get shown and hidden. Until now the only
        way to hide one class was the Advanced dialog — two clicks and a modal
        to do what its neighbour does inline, which reads as the objects group
        being broken rather than as a control living somewhere else.

        Both this and the dialog drive the same scene state, so neither can
        become the authority and they cannot disagree.
        """
        box = getattr(self, '_object_box', None)
        scene = getattr(self, 'signal_scene', None)
        if box is None or scene is None:
            return

        layout = box.layout()
        while layout.count():                       # drop the previous rows
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
        self.object_checkboxes = {}

        # `object_classes` already excludes composed events — they are their own
        # group, and listing them twice would make hiding one from here look
        # like it had done nothing.
        classes = list(getattr(scene, 'object_classes', []) or [])
        classes = [c for c in classes if c and c != 'Unknown']
        if classes:
            layout.addWidget(self._build_object_header())

        counts = {}
        for item in (scene.cache_data.get('objects') or []):
            for name in (item.get('objects') or []):
                if isinstance(name, str):
                    n = name.strip().title()
                    if n in classes:
                        counts[n] = counts.get(n, 0) + 1

        for name in classes:
            checkbox = QCheckBox(f"{name.replace('_', ' ')} ({counts.get(name, 0)}s)")
            checkbox.setChecked(scene.visible_objects.get(name, True))
            checkbox.setToolTip(f"Show the '{name}' row, and let ◀ ▶ stop on it")
            # setChecked runs before this connect, so it can't fire the toggle.
            checkbox.stateChanged.connect(
                lambda state, o=name: self._toggle_object(o, state)
            )
            layout.addWidget(checkbox)
            self.object_checkboxes[name] = checkbox

        self._apply_object_fold()

    def _build_object_header(self) -> QWidget:
        """'Show: all / none' quick toggles above the object list."""
        header = QWidget()
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 2)
        hl.setSpacing(6)
        label = QLabel("Show:")
        label.setStyleSheet("color:#888;font-size:8pt;")
        hl.addWidget(label)
        all_btn = self._mini_button("all", "Show every object class")
        all_btn.setFixedSize(24, 16)
        all_btn.clicked.connect(lambda: self._set_all_object_rows(True))
        hl.addWidget(all_btn)
        none_btn = self._mini_button("none", "Hide every object class")
        none_btn.setFixedSize(30, 16)
        none_btn.clicked.connect(lambda: self._set_all_object_rows(False))
        hl.addWidget(none_btn)
        hl.addStretch()
        return header

    def _apply_object_fold(self):
        """Show/hide the object list, keeping the collapsed row honest — the
        caret carries the count whenever something is hidden, so a folded group
        never looks the same as a complete one."""
        box = getattr(self, '_object_box', None)
        fold = getattr(self, '_object_fold', None)
        if box is None or fold is None:
            return
        boxes = getattr(self, 'object_checkboxes', {})
        expanded = getattr(self, '_object_rows_expanded', True)

        box.setVisible(bool(boxes) and expanded)
        fold.setVisible(bool(boxes))
        shown = sum(1 for cb in boxes.values() if cb.isChecked())
        total = len(boxes)
        if expanded:
            fold.setText("▾")
            fold.setToolTip("Hide the object list")
        else:
            fold.setText("▸" if shown == total else f"▸ {shown}/{total}")
            fold.setToolTip(f"Show the object list ({shown}/{total} visible)")

    def _toggle_object_fold(self):
        self._object_rows_expanded = not getattr(self, '_object_rows_expanded', True)
        self._apply_object_fold()

    def _toggle_object(self, name: str, state):
        visible = (state == Qt.CheckState.Checked.value)
        self.signal_scene.set_object_filter(name, visible)
        self._apply_object_fold()     # the collapsed caret tracks the count
        pretty = name.replace('_', ' ')
        self.statusBar().showMessage(
            f"Showing '{pretty}'" if visible
            else f"Hiding '{pretty}' — ◀ ▶ now skip it",
            2000,
        )

    def _set_all_object_rows(self, visible: bool):
        """Show or hide every class at once — one rebuild, not one per class."""
        self.signal_scene.set_all_objects_visible(visible)
        self.refresh_object_checkboxes()
        self.statusBar().showMessage(
            "Showing all objects" if visible
            else "Hid all objects — ◀ ▶ have nothing to step",
            2000,
        )

    def refresh_expression_checkboxes(self):
        """One checkbox per expression class, nested under EXPRESSIONS - the
        objects group's shape, for the same reason: each class is its own row
        on the timeline, and this panel is where rows are shown and hidden."""
        box = getattr(self, '_expression_box', None)
        scene = getattr(self, 'signal_scene', None)
        if box is None or scene is None:
            return
        layout = box.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
        self.expression_checkboxes = {}
        counts = scene.expression_moments()
        seconds = scene.expression_seconds()
        if counts:
            header = QWidget()
            hl = QHBoxLayout(header)
            hl.setContentsMargins(0, 0, 0, 2)
            hl.setSpacing(6)
            label = QLabel("Show:")
            label.setStyleSheet("color:#888;font-size:8pt;")
            hl.addWidget(label)
            all_btn = self._mini_button("all", "Show every expression")
            all_btn.setFixedSize(24, 16)
            all_btn.clicked.connect(lambda: self._set_all_expression_rows(True))
            hl.addWidget(all_btn)
            none_btn = self._mini_button("none", "Hide every expression")
            none_btn.setFixedSize(30, 16)
            none_btn.clicked.connect(lambda: self._set_all_expression_rows(False))
            hl.addWidget(none_btn)
            hl.addStretch()
            layout.addWidget(header)
        for name, moments in counts.items():
            # The moments ◀ ▶ step through, so the two numbers agree.
            checkbox = QCheckBox(f"{name} ({moments})")
            checkbox.setChecked(scene.visible_expressions.get(name, True))
            checkbox.setToolTip(
                f"Show the '{name}' row, and let ◀ ▶ stop on it - "
                f"{moments} moments, {seconds.get(name, 0)} s read in all")
            checkbox.stateChanged.connect(
                lambda state, e=name: self._toggle_expression(e, state))
            layout.addWidget(checkbox)
            self.expression_checkboxes[name] = checkbox
        self._apply_expression_fold()

    def _apply_expression_fold(self):
        box = getattr(self, '_expression_box', None)
        fold = getattr(self, '_expression_fold', None)
        if box is None or fold is None:
            return
        boxes = getattr(self, 'expression_checkboxes', {})
        expanded = getattr(self, '_expression_rows_expanded', True)
        box.setVisible(bool(boxes) and expanded)
        fold.setVisible(bool(boxes))
        shown = sum(1 for cb in boxes.values() if cb.isChecked())
        total = len(boxes)
        if expanded:
            fold.setText("▾")
            fold.setToolTip("Hide the expression list")
        else:
            fold.setText("▸" if shown == total else f"▸ {shown}/{total}")
            fold.setToolTip(f"Show the expression list ({shown}/{total} visible)")

    def _toggle_expression_fold(self):
        self._expression_rows_expanded = not getattr(self, '_expression_rows_expanded', True)
        self._apply_expression_fold()

    def _toggle_expression(self, name: str, state):
        visible = (state == Qt.CheckState.Checked.value)
        self.signal_scene.set_expression_filter(name, visible)
        self._apply_expression_fold()
        self.statusBar().showMessage(
            f"Showing '{name}'" if visible else f"Hiding '{name}' — ◀ ▶ now skip it", 2000)

    def _set_all_expression_rows(self, visible: bool):
        self.signal_scene.set_all_expressions_visible(visible)
        self.refresh_expression_checkboxes()
        self.statusBar().showMessage(
            "Showing all expressions" if visible else "Hid all expressions", 2000)

    def _build_event_header(self) -> QWidget:
        """'Show: all / none' quick toggles above the event list."""
        header = QWidget()
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 2)
        hl.setSpacing(6)
        label = QLabel("Show:")
        label.setStyleSheet("color:#888;font-size:8pt;")
        hl.addWidget(label)
        all_btn = self._mini_button("all", "Show every event")
        all_btn.setFixedSize(24, 16)
        all_btn.clicked.connect(lambda: self._set_all_event_rows(True))
        hl.addWidget(all_btn)
        none_btn = self._mini_button("none", "Hide every event")
        none_btn.setFixedSize(30, 16)
        none_btn.clicked.connect(lambda: self._set_all_event_rows(False))
        hl.addWidget(none_btn)
        hl.addStretch()
        return header

    def _apply_event_fold(self):
        """Show/hide the event list, keeping the collapsed row honest — a hidden
        event with the list folded would otherwise look like a broken panel, so
        the caret carries the count whenever something is hidden."""
        box = getattr(self, '_event_box', None)
        fold = getattr(self, '_event_fold', None)
        if box is None or fold is None:
            return
        boxes = getattr(self, 'event_checkboxes', {})
        expanded = getattr(self, '_event_rows_expanded', True)

        box.setVisible(bool(boxes) and expanded)
        fold.setVisible(bool(boxes))
        shown = sum(1 for cb in boxes.values() if cb.isChecked())
        total = len(boxes)
        if expanded:
            fold.setText("▾")
            fold.setToolTip("Hide the event list")
        else:
            fold.setText("▸" if shown == total else f"▸ {shown}/{total}")
            fold.setToolTip(f"Show the event list ({shown}/{total} visible)")

    def _toggle_event_fold(self):
        self._event_rows_expanded = not getattr(self, '_event_rows_expanded', True)
        self._apply_event_fold()

    def _toggle_event(self, event: str, state):
        visible = (state == Qt.CheckState.Checked.value)
        self.signal_scene.set_event_filter(event, visible)
        self._apply_event_fold()      # the collapsed caret tracks the count
        pretty = event.replace('_', ' ')
        self.statusBar().showMessage(
            f"Showing '{pretty}'" if visible
            else f"Hiding '{pretty}' — ◀ ▶ now skip it",
            2000,
        )

    def _set_all_event_rows(self, visible: bool):
        """Show or hide every event at once — one rebuild, not one per event."""
        self.signal_scene.set_all_events_visible(visible)
        self.refresh_event_checkboxes()
        self.statusBar().showMessage(
            "Showing all events" if visible
            else "Hid all events — ◀ ▶ have nothing to step",
            2000,
        )

    def _mini_button(self, text: str, tooltip: str) -> QPushButton:
        """A bare, caret-sized button — the app theme's QPushButton is too heavy
        for an inline control (see the fold caret)."""
        btn = QPushButton(text)
        btn.setStyleSheet(
            "QPushButton{border:none;background:transparent;color:#888;"
            "padding:0px;margin:0px;font-size:9pt;}"
            "QPushButton:hover{color:#fff;}"
        )
        btn.setFixedSize(18, 16)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(tooltip)
        return btn

    def _build_visual_query_header(self) -> QWidget:
        """The 'Show: all / none' quick toggles above the object list — the fast
        path to 'walk only this one object' (none, then tick it)."""
        header = QWidget()
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 2)
        hl.setSpacing(6)
        label = QLabel("Show:")
        label.setStyleSheet("color:#888;font-size:8pt;")
        hl.addWidget(label)
        all_btn = self._mini_button("all", "Show every object")
        all_btn.setFixedSize(24, 16)
        all_btn.clicked.connect(lambda: self._set_all_visual_queries(True))
        hl.addWidget(all_btn)
        none_btn = self._mini_button("none", "Hide every object")
        none_btn.setFixedSize(30, 16)
        none_btn.clicked.connect(lambda: self._set_all_visual_queries(False))
        hl.addWidget(none_btn)
        hl.addStretch()
        return header

    def _apply_visual_query_fold(self):
        """Show/hide the object list, and keep the collapsed row honest.

        Folding would otherwise hide the filter: with 'dog' unticked and the
        list collapsed, ◀ ▶ silently skip it and the panel looks broken. So the
        caret carries the count whenever anything is hidden.
        """
        box = getattr(self, '_visual_query_box', None)
        fold = getattr(self, '_visual_query_fold', None)
        if box is None or fold is None:
            return
        boxes = getattr(self, 'visual_query_checkboxes', {})
        expanded = getattr(self, '_visual_queries_expanded', True)

        box.setVisible(bool(boxes) and expanded)
        fold.setVisible(bool(boxes))
        shown = sum(1 for cb in boxes.values() if cb.isChecked())
        total = len(boxes)
        if expanded:
            fold.setText("▾")
            fold.setToolTip("Hide the object list")
        else:
            # Only advertise a number when it's news — "3/3" is just noise.
            fold.setText("▸" if shown == total else f"▸ {shown}/{total}")
            fold.setToolTip(
                f"Show the object list ({shown} of {total} objects visible)"
                if shown != total else "Show the object list"
            )

    def _toggle_visual_query_fold(self):
        self._visual_queries_expanded = not getattr(self, '_visual_queries_expanded', True)
        self._apply_visual_query_fold()

    def _toggle_visual_query(self, query: str, state):
        visible = (state == Qt.CheckState.Checked.value)
        self.signal_scene.set_visual_query_filter(query, visible)
        self._apply_visual_query_fold()   # the collapsed caret tracks the count
        self.statusBar().showMessage(
            f"Showing '{query}'" if visible else f"Hiding '{query}' — ◀ ▶ now skip it",
            2000,
        )

    def _set_all_visual_queries(self, visible: bool):
        """Show or hide every object at once. One rebuild, not one per query."""
        scene = self.signal_scene
        for query in list(getattr(scene, 'visual_queries', []) or []):
            scene.set_visual_query_filter(query, visible, rebuild=False)
        scene.build_timeline()
        self.refresh_visual_query_checkboxes()   # reflect the new state in the boxes
        self.statusBar().showMessage(
            "Showing all objects" if visible else "Hid all objects — ◀ ▶ have nothing to step",
            2000,
        )

    def _remove_visual_query(self, query: str):
        """Delete one object's findings from the timeline and the cache.

        Preserves the other objects' show/hide state (see
        SignalTimelineScene.clear_visual_findings). Re-searching '{query}'
        brings it back.
        """
        scene = self.signal_scene
        removed = len(scene.get_visual_findings(query))
        scene.clear_visual_findings(query=query)      # rebuilds the timeline
        if hasattr(self, 'save_visual_findings_to_cache'):
            self.save_visual_findings_to_cache()      # else it returns on reopen
        self.refresh_visual_query_checkboxes()
        self.statusBar().showMessage(
            f"Removed '{query}' ({removed} finding(s)) — re-search to bring it back",
            3000,
        )

    def add_visual_findings(self, findings: list, save: bool = True):
            """
            Public entry point for any scanner (Visual Search panel, LLM bridge, etc.)
            to push findings onto the signal timeline.

            Each finding is a dict:
                {
                    'timestamp': float,      # required, seconds
                    'query':     str,        # required, e.g. 'explosion'
                    'confidence': float,     # 0.0-1.0, default 1.0
                    'model':     str,        # optional, e.g. 'llava-llama3:8b'
                    'scan_id':   str,        # optional, groups one scan session
                }
            """
            if not findings or not hasattr(self, 'signal_scene'):
                return
            self.signal_scene.add_visual_findings(findings)
            # Auto-enable the Visual Search signal now that it has data. Its
            # checkbox starts unchecked/hidden when the UI was built before any
            # findings existed, so surface the freshly-added results.
            # rebuild=False: add_visual_findings already scheduled a (debounced)
            # rebuild that will pick up this visibility flag — a second
            # synchronous rebuild here would defeat the coalescing and repaint
            # the whole waveform again on every streamed hit.
            self._enable_layer('visual_search', rebuild=False)
            self.refresh_visual_query_checkboxes()   # a new object may have appeared
            if save:
                self.save_visual_findings_to_cache()
            if hasattr(self, 'label_panel'):
                self.label_panel.refresh_labels()
            self.statusBar().showMessage(
                f"🔍 Added {len(findings)} visual finding(s) to timeline", 3000
            )

    def _resolve_video_hash(self):
        """Return the video hash for the current video, caching it into
        cache_data. Falls back to computing it from the video file when the
        loaded/provided cache_data lacks a 'video_hash' key (e.g. minimal or
        caller-supplied cache_data). Returns None if it can't be determined."""
        video_hash = self.cache_data.get('video_hash') if self.cache_data else None
        if video_hash:
            return video_hash
        try:
            if self.video_path and os.path.exists(self.video_path):
                from modules.media.video_cache import VideoAnalysisCache
                cache = self.cache or VideoAnalysisCache()
                video_hash = cache._get_video_hash(self.video_path)
                if self.cache_data is None:
                    self.cache_data = {}
                self.cache_data['video_hash'] = video_hash
                return video_hash
        except Exception as e:
            print(f"⚠️ Could not compute video_hash from file: {e}")
        return None

    def save_visual_findings_to_cache(self):
        """Persist visual_findings to the on-disk cache file."""
        try:
            from pathlib import Path
            import json

            from modules.media.video_cache import atomic_write_json

            if not self.cache_data:
                self.cache_data = {}
            findings = (self.signal_scene.visual_findings
                        if hasattr(self, 'signal_scene') else [])
            self.cache_data['visual_findings'] = findings

            cache_dir = Path("./cache")
            if not cache_dir.exists():
                print("⚠️ Cache directory not found, findings not persisted")
                return False

            video_hash = self._resolve_video_hash()
            if not video_hash:
                print("⚠️ No video_hash in cache_data, cannot save findings")
                return False

            matching = list(cache_dir.glob(f"{video_hash}*.cache.json"))
            if matching:
                cache_file = matching[0]
                with open(cache_file, 'r', encoding='utf-8') as f:
                    disk_data = json.load(f)
            else:
                # No analysis cache exists yet (e.g. visual search run without a
                # prior full analysis). Seed a legacy <hash>.cache.json so the
                # findings survive a restart; load_cache_data() will pick it up.
                print(f"ℹ️ No cache file for hash {video_hash[:16]}..., creating one")
                cache_file = cache_dir / f"{video_hash}.cache.json"
                disk_data = dict(self.cache_data)
                disk_data.setdefault('video_path', str(self.video_path))
                disk_data['video_hash'] = video_hash
                # Only claim completeness if what we are about to write really
                # is an analysis. A findings-only file that says otherwise gets
                # handed to the pipeline as a finished run, which then skips the
                # stages it believes are cached. load_cache_data() below reads
                # this file directly and ignores the flag, so the findings
                # survive a restart regardless.
                from modules.media.video_cache import holds_analysis
                disk_data['cache_complete'] = holds_analysis(disk_data)

            disk_data['visual_findings'] = findings
            # Never a plain open(..., "w"): that truncates a cache which can be
            # several MB before a byte of the new content lands, so anything
            # killing the process inside that window -- a crash in the repaint
            # this write races with, a cancel, power loss -- leaves a mangled
            # file where the full analysis used to be, and the run is gone. The
            # findings being saved here are cheap; the transcript and boxes
            # sharing the file took hours. Same rule as merge_into_cache().
            atomic_write_json(Path(cache_file), disk_data)

            print(f"💾 Saved {len(findings)} visual findings → {cache_file.name}")
            return True
        except Exception as e:
            print(f"⚠️ Could not save visual findings: {e}")
            return False

    def save_waveform_to_cache(self, waveform_data):
        """Save waveform to cache file on disk"""
        try:
            # Update in-memory cache_data
            if not self.cache_data:
                self.cache_data = {}
            if 'audio' not in self.cache_data or not isinstance(self.cache_data['audio'], dict):
                self.cache_data['audio'] = {}
            self.cache_data['audio']['waveform'] = waveform_data

            # Find and update the actual cache file on disk
            from pathlib import Path
            import json

            from modules.media.video_cache import atomic_write_json

            cache_dir = Path("./cache")
            if not cache_dir.exists():
                print("⚠️ Cache directory not found, waveform not persisted")
                return

            video_hash = self._resolve_video_hash()
            if not video_hash:
                print("⚠️ No video_hash in cache_data, cannot save waveform to disk")
                return

            # Find the matching cache file
            matching = list(cache_dir.glob(f"{video_hash}*.cache.json"))
            if not matching:
                print(f"⚠️ No cache file found for hash {video_hash[:16]}...")
                return

            cache_file = matching[0]

            # Load, update, write back
            with open(cache_file, 'r', encoding='utf-8') as f:
                disk_data = json.load(f)

            if 'audio' not in disk_data or not isinstance(disk_data['audio'], dict):
                disk_data['audio'] = {}
            disk_data['audio']['waveform'] = waveform_data

            # Atomic for the same reason as the findings write above: this
            # rewrites the whole analysis entry to add one key.
            atomic_write_json(Path(cache_file), disk_data)

            print(f"💾 Saved waveform to disk ({len(waveform_data)} points) → {cache_file.name}")

        except Exception as e:
            print(f"⚠️ Could not save waveform to cache: {e}")

    def get_cache_instance(self):
        """Get cache instance for highlight loading"""
        print(f"\n🔍 [TIMELINE] get_cache_instance")
        try:
            from modules.media.video_cache import VideoAnalysisCache
            cache = VideoAnalysisCache()
            
            # List all cache files
            cache_dir = Path("./cache")
            if cache_dir.exists():
                cache_files = list(cache_dir.glob("*.cache.json"))
                print(f"  - Cache directory contains {len(cache_files)} cache files:")
                for f in cache_files:
                    size_kb = f.stat().st_size / 1024
                    print(f"    - {f.name} ({size_kb:.1f} KB)")
                    
                    # Try to peek inside
                    try:
                        with open(f, 'r', encoding='utf-8') as fh:
                            data = json.load(fh)
                            print(f"      Keys: {data.keys()}")
                            if 'video_path' in data:
                                print(f"      Video: {data['video_path']}")
                    except:
                        print(f"      Could not read file")
            
            return cache
        except Exception as e:
            print(f"  ❌ Could not initialize cache: {e}")
            return None

    def load_cache_data(self):
        """Load cache data for the video with extensive debugging"""
        print(f"\n{'='*60}")
        print(f"🔍 [TIMELINE] load_cache_data START")
        print(f"{'='*60}")
        print(f"  - video_path: {self.video_path}")
        
        try:
            from modules.media.video_cache import VideoAnalysisCache
            cache = VideoAnalysisCache()
            print(f"  ✓ Created VideoAnalysisCache instance")
            
            # Get video hash for debugging
            video_hash = cache._get_video_hash(self.video_path)
            print(f"  - Video hash: {video_hash}")
            
            # List all cache files first
            cache_dir = Path("./cache")
            all_cache_files = list(cache_dir.glob("*.cache.json"))
            print(f"\n  📁 All cache files in directory ({len(all_cache_files)}):")
            for f in all_cache_files:
                size_kb = f.stat().st_size / 1024
                print(f"    - {f.name} ({size_kb:.1f} KB)")
            
            # Look for any cache file with this video hash (wildcard match)
            matching_files = list(cache_dir.glob(f"{video_hash}*.cache.json"))
            print(f"\n  🔍 Files matching video hash ({len(matching_files)}):")
            
            for cache_file in matching_files:
                print(f"    - {cache_file.name}")
                try:
                    # Try to load it directly
                    with open(cache_file, 'r', encoding='utf-8') as f:
                        cache_data = json.load(f)
                    from modules.segments.motion_curve import upgrade as _upgrade_motion
                    _upgrade_motion(cache_data)
                    
                    # Verify it's for this video
                    if cache_data.get("video_hash") == video_hash:
                        print(f"      ✓ Successfully loaded cache file")
                        print(f"      ✓ Contains keys: {list(cache_data.keys())}")
                        
                        # Check for motion data specifically
                        print(f"      - motion_events present: {'motion_events' in cache_data}")
                        print(f"      - motion_peaks present: {'motion_peaks' in cache_data}")
                        print(f"      - scenes present: {'scenes' in cache_data}")
                        
                        if 'motion_events' in cache_data:
                            print(f"      - motion_events count: {len(cache_data['motion_events'])}")
                        if 'motion_peaks' in cache_data:
                            print(f"      - motion_peaks count: {len(cache_data['motion_peaks'])}")
                        if 'scenes' in cache_data:
                            print(f"      - scenes count: {len(cache_data['scenes'])}")
                        
                        print(f"\n  ✅ Successfully loaded cache data from direct file read")
                        print(f"{'='*60}\n")
                        return cache_data
                except Exception as e:
                    print(f"      ✗ Failed to load: {e}")
                    continue
            
            # If we get here, try with default params as fallback
            print(f"\n  🔄 Attempting to load with default params...")
            default_params = {
                "analysis_cache_schema": "analysis_v2",
                "use_transcript": False,
                "transcript_model": "base",
                "search_keywords": [],
                "highlight_objects": [],
                "interesting_actions": [],
                "object_frame_skip": 10,
                "sample_rate": 5,
                "action_use_person_detection": True,
                "action_max_people": 2,
                "detector_type": "standard",
                "yolox_model_xml": "",
                "yolox_class_names_file": "yolo_objects_labels.json",
                "yolox_device": "GPU",
                "use_time_range": False,
                "range_start": 0,
                "range_end": None,
                "scene_threshold": 70.0,
                "motion_threshold": 100.0,
                "spike_factor": 1.2,
                "freeze_seconds": 4,
                "freeze_factor": 0.8,
            }
            
            cache_data = cache.load(self.video_path, params=default_params)
            if cache_data:
                print(f"  ✓ Found param-based cache")
                print(f"  ✓ Contains keys: {list(cache_data.keys())}")
                print(f"\n{'-'*40}")
                return cache_data
            
            # Try legacy load (no params)
            print(f"\n  🔄 Attempting legacy load (no params)...")
            cache_data = cache.load(self.video_path)
            if cache_data:
                print(f"  ✓ Found legacy cache")
                print(f"  ✓ Contains keys: {list(cache_data.keys())}")
                return cache_data
            
            print(f"\n  ⚠️ No cache found in any format - creating empty dict")
            
        except Exception as e:
            print(f"  ❌ Error in load_cache_data: {e}")
            import traceback
            traceback.print_exc()
        
        print(f"\n{'='*60}\n")
        return {}
    
    def refresh_from_disk(self):
        """Re-read this video's cache from disk and rebuild the timeline, so a
        signal added on demand elsewhere (the main window's per-signal Run
        buttons fold straight into the cache file) shows up here — without
        tearing down this heavy window. Best-effort; a failed reload leaves the
        current view untouched.

        Reports stages like the initial build does: this is not the cheap path
        it sounds like — re-ingesting the signals and redrawing the timeline is
        seconds of blocked GUI thread on a long video, and reopening the viewer
        runs it (see main.open_timeline_viewer, which reuses the window). The
        calls are no-ops when nobody opened a splash, so the on-demand-analysis
        caller is unaffected."""
        startup_splash.stage("Re-reading the analysis cache…")
        try:
            fresh = self.load_cache_data()
        except Exception as e:
            print(f"⚠️ refresh_from_disk: cache reload failed: {e}")
            return
        if not fresh:
            return

        self.cache_data = fresh

        # Re-ingest signals (updates cache_data, action/object type lists, redraws).
        startup_splash.stage("Reloading signals…")
        self.signal_scene.reload_cache_data(self.cache_data)
        self.refresh_event_checkboxes()   # composed events may have just appeared
        self.refresh_action_checkboxes()
        self.refresh_object_checkboxes()  # and so may object classes
        self.refresh_expression_checkboxes()  # and the face scan's classes

        # Audio waveform may have just been added.
        try:
            wf = self.load_waveform_from_cache()
            if wf:
                self.waveform = wf
                self.signal_scene.set_waveform_data(wf)
        except Exception as e:
            print(f"⚠️ refresh_from_disk: waveform reload failed: {e}")

        # Layers hidden at open because they had no data (see create_controls)
        # get switched back on now that data exists — mirrors the Analyze panel's
        # _enable_layer_and_reload.
        for name, cb in getattr(self, 'layer_checkboxes', {}).items():
            try:
                if self.signal_scene.layer_has_data(name) and not cb.isChecked():
                    cb.blockSignals(True)
                    cb.setChecked(True)
                    cb.setToolTip("")
                    cb.blockSignals(False)
                    self.signal_scene.visible_layers[name] = True
            except Exception:
                continue

        startup_splash.stage("Redrawing the timeline…")
        self.signal_scene.build_timeline()

        # Refresh side panels + status line.
        startup_splash.stage("Refreshing the panels…")
        self.action_types = self.signal_scene.action_types
        self.object_classes = self.signal_scene.object_classes
        if hasattr(self, 'label_panel'):
            self.label_panel.refresh_labels()
        if hasattr(self, 'report_panel'):
            self.report_panel.refresh()       # a run may have written a report
        if hasattr(self, '_update_status'):
            self._update_status()
        print("🔄 Timeline refreshed from disk")

    def _extract_action_types(self):
        """Extract unique action names for info display"""
        actions = set()
        for item in self.cache_data.get('actions', []):
            name = item.get('action_name') or item.get('action') or 'Unknown'
            if isinstance(name, str):
                actions.add(name.strip().title())
        return sorted(list(actions))
    
    def _extract_object_classes(self):
        """Extract unique object classes for info display"""
        objs = set()
        for item in self.cache_data.get('objects', []):
            for obj in item.get('objects', []):
                if isinstance(obj, str):
                    objs.add(obj.strip().title())
        return sorted(list(objs))
    
    def init_ui(self):
        """Initialize the user interface with edit timeline"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        # A floor for the timeline itself. Now that its toolbar wraps, nothing
        # in here needs more than a few hundred pixels — and a main window
        # shrinks its centre to the minimum before it takes anything from the
        # docks. Left alone the timeline was squeezed to a sliver beside a
        # preview at full width, and the toolbar wrapped to ten lines.
        central_widget.setMinimumWidth(self.TIMELINE_MIN_WIDTH)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)
        
        # Stats + selected time go in the status bar (no info-bar row); the
        # interaction hints become the timeline's tooltip. Recovers that height
        # for the timeline itself.
        self._install_status_info()

        # Create splitter for main content
        splitter = QSplitter(Qt.Orientation.Vertical)
        # Neither timeline can be dragged out of sight. Collapsible, as a
        # QSplitter is by default, the handle taken to the bottom left the
        # edit timeline 0 px tall: every clip gone, and nothing but a thin
        # handle to say where they went.
        splitter.setChildrenCollapsible(False)
        
        # Create signal timeline view (top)
        signal_widget = QWidget()
        signal_layout = QVBoxLayout(signal_widget)
        
        # Always pass current waveform data (might be None initially)
        print(f"🎵 init_ui: Creating scene with waveform data ({len(self.waveform) if self.waveform else 0} points)")
        
        # Create scene with current waveform data (may be empty initially)
        startup_splash.stage("Drawing the signal timeline…")
        self.signal_scene = SignalTimelineScene(self.cache_data, self.video_duration, waveform=self.waveform,
                                                video_path=self.video_path)
        # Restore ranges marked in an earlier session (see modules.segments.manual_avoid).
        try:
            from modules.segments.manual_avoid import load_ranges
            saved = load_ranges(self.video_path)
            if saved:
                self.signal_scene.avoid_ranges = [tuple(r) for r in saved]
        except Exception as e:
            print(f"⚠️ could not load manual avoid ranges: {e}")
        self.signal_view = SignalTimelineView(self.signal_scene)
        # Lower floor so the whole top band (preview + timeline + controls) can
        # compress and leave room for the bottom LLM dock when not maximized.
        # The splitter default (500) keeps it roomy at normal sizes.
        self.signal_view.setMinimumHeight(240)
        self.signal_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.signal_view.setToolTip(self.TIMELINE_HINTS)
        
        # Enable drag and drop on the viewport
        self.signal_view.viewport().setAcceptDrops(True)
        
        # Connect signals
        self.signal_scene.time_clicked.connect(self.on_time_clicked)
        self.signal_scene.add_to_edit_requested.connect(self.on_add_to_edit_requested)
        self.signal_scene.add_clip_to_edit_requested.connect(self.on_add_clip_to_edit)
        self.signal_scene.add_clips_to_edit_requested.connect(self.on_add_clips_to_edit)
        self.signal_scene.swap_highlight_requested.connect(self.on_swap_highlight)
        self.signal_scene.undo_highlight_swap_requested.connect(self.on_undo_highlight_swap)
        self.signal_scene.filter_changed.connect(self.on_filter_changed)
        
        # Preview follows drag
        if hasattr(self.signal_scene, 'time_dragged'):
            self.signal_scene.time_dragged.connect(self.on_time_dragged)
        
        # Check if waveform clicked signal exists
        if hasattr(self.signal_scene, 'waveform_clicked'):
            self.signal_scene.waveform_clicked.connect(self.on_waveform_clicked)
        

        # Timeline with frozen label column
        timeline_row = QHBoxLayout()
        self.label_panel = SignalLabelPanel(self.signal_view)
        timeline_row.addWidget(self.label_panel)
        timeline_row.addWidget(self.signal_view)
        timeline_row.setSpacing(0)
        timeline_row.setContentsMargins(0, 0, 0, 0)
        signal_layout.addLayout(timeline_row)

        # Refresh frozen labels whenever the scene rebuilds
        self.signal_scene.timeline_rebuilt.connect(self.label_panel.refresh_labels)
        # Repaint, not rebuild: the per-track counters read the playhead, but
        # re-deriving every track's events on each tick would make playback
        # crawl. This fires for seeks too, which is what arrow navigation does.
        self.signal_scene.current_time_changed.connect(
            lambda _seconds: self.label_panel.update())

        # Wire navigation arrows
        # Read the playhead from the scene, not from self.current_time: the
        # scene is the one thing every seek path updates, whereas a caller can
        # move the playhead and forget the window's copy.
        self.label_panel._current_time_fn = lambda: getattr(
            self.signal_scene, 'current_time_seconds', self.current_time)
        self.label_panel.seek_requested.connect(self.on_time_clicked)

        # Initial label load
        self.label_panel.refresh_labels()
        
        splitter.addWidget(signal_widget)
       
        # Create edit timeline view (bottom)
        edit_widget = QWidget()
        edit_layout = QVBoxLayout(edit_widget)
        
        # Edit timeline
        startup_splash.stage("Building the edit timeline…")
        self.edit_scene = EditTimelineScene(self.video_path, self.video_duration, cache=self.cache, cache_data=self.cache_data)
        self.edit_view = QGraphicsView(self.edit_scene)
        self.edit_view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.edit_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.edit_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.edit_view.setFixedHeight(120)
        # An edit reads from its start: narrower than the view, it sits at
        # the left rather than floating in the middle.
        self.edit_view.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.edit_view.setAcceptDrops(True)
        self.edit_view.viewport().setAcceptDrops(True)
        self.edit_view.setStyleSheet(f"""
            QGraphicsView {{
                background-color: {THEME.surface};
                border: 1px solid {THEME.border_strong};
                border-radius: {THEME.radius}px;
            }}
        """)
        
        # --- LLM Chat Panel (in timeline) ---
        startup_splash.stage("Starting the assistant…")
        try:
            from llm.llm_chat_widget import LLMChatWidget
            self.llm_chat = LLMChatWidget(parent=self, compact=True, cache_dir="./cache")
            self.llm_chat.set_timeline_window(self)  # <-- THIS connects it!
            
            # If we have cache_data, feed it
            if self.cache_data:
                self.llm_chat.set_analysis_data(self.cache_data, self.video_path)
            
            # Add as a dock widget on the bottom
            llm_dock = QDockWidget("LLM Assistant", self)
            # In a scroll area, so the dock can be shorter than its contents.
            # Settings, search and a conversation stacked up need 484px, and a
            # dock's minimum is its contents' minimum — added to the timeline
            # above it, that asked for more height than a laptop screen has.
            # With room it fills the dock exactly as before; without, it
            # scrolls instead of pushing the window off the screen.
            llm_scroll = QScrollArea()
            llm_scroll.setWidgetResizable(True)
            llm_scroll.setFrameShape(QScrollArea.NoFrame)
            llm_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            llm_scroll.setWidget(self.llm_chat)
            llm_dock.setWidget(llm_scroll)
            self.addDockWidget(Qt.BottomDockWidgetArea, llm_dock)
            self._llm_dock = llm_dock
            llm_dock.topLevelChanged.connect(self._docks_moved_by_user)
            llm_dock.dockLocationChanged.connect(self._docks_moved_by_user)
        except ImportError:
            pass  # LLM modules not installed

        # Set focus policy to receive key events
        self.edit_view.setFocusPolicy(Qt.StrongFocus)
        
        # Connect edit timeline signals
        self.edit_scene.clip_double_clicked.connect(self.on_clip_double_clicked)
        self.edit_scene.clip_added.connect(self.on_clip_added)
        self.edit_scene.clip_removed.connect(self.on_clip_removed)
        self.edit_scene.clip_clicked.connect(self.on_edit_clip_clicked)
        self.edit_scene.clip_cut.connect(self.on_clip_cut)
        self.edit_scene.clip_trimmed.connect(self.on_clip_trimmed)
        self.edit_scene.clip_reordered.connect(self.on_clip_reordered)
        self.edit_scene.overlaps_found.connect(self._on_overlaps_found)
        self.edit_scene.clips_changed.connect(self._on_edit_clips_changed)

        # Re-prioritise thumbnail extraction toward whatever scrolls into view,
        # so the visible filmstrip fills first instead of waiting on off-screen clips.
        self.edit_view.horizontalScrollBar().valueChanged.connect(
            lambda _=None: self.edit_scene.prefetch_visible()
        )


        edit_layout.addWidget(self.edit_view)
        
        # Asks what to do when clips just added share footage with others.
        # A bar rather than a dialog: drag and drop is the fast path, and a
        # modal on every drop would stop it dead.
        self.overlap_notice = self._build_overlap_notice()
        edit_layout.addWidget(self.overlap_notice)

        # Add edit controls
        edit_controls = self.create_edit_controls()
        edit_layout.addWidget(edit_controls)
        self.update_edit_duration()
        
        splitter.addWidget(edit_widget)
        
        # Set splitter sizes (signal timeline gets more space)
        splitter.setSizes([500, 200])
        
        main_layout.addWidget(splitter)
        
        # Add controls panel
        controls_dock = self.create_controls_dock()
        self.addDockWidget(Qt.RightDockWidgetArea, controls_dock)

        # 🎬 ADD VIDEO PREVIEW DOCK
        startup_splash.stage("Starting the video preview…")
        try:
            preview_dock = self.create_video_preview_dock()
            self.addDockWidget(Qt.LeftDockWidgetArea, preview_dock)
            self._preview_dock = preview_dock
            preview_dock.topLevelChanged.connect(self._docks_moved_by_user)
            preview_dock.dockLocationChanged.connect(self._docks_moved_by_user)
        except Exception as e:
            print(f"⚠️ Could not create preview dock: {e}")
            # Continue without preview

        # Search + Transcript stack behind Controls as tabs of the same right
        # column (they used to be hidden docks behind toggle buttons, which
        # cost a second click and hid that they exist at all).
        self.setTabPosition(Qt.RightDockWidgetArea, QTabWidget.TabPosition.North)
        startup_splash.stage("Building the side panels…")
        try:
            search_dock = self.create_search_dock()
            self.addDockWidget(Qt.RightDockWidgetArea, search_dock)
            self.tabifyDockWidget(controls_dock, search_dock)
        except Exception as e:
            print(f"⚠️ Could not create search dock: {e}")

        try:
            transcript_dock = self.create_transcript_dock()
            self._transcript_dock = transcript_dock  # kept so a transcript run can refresh it
            self.addDockWidget(Qt.RightDockWidgetArea, transcript_dock)
            self.tabifyDockWidget(controls_dock, transcript_dock)
        except Exception as e:
            print(f"⚠️ Could not create transcript dock: {e}")

        try:
            report_dock = self.create_report_dock()
            self._report_dock = report_dock
            self.addDockWidget(Qt.RightDockWidgetArea, report_dock)
            self.tabifyDockWidget(controls_dock, report_dock)
        except Exception as e:
            print(f"⚠️ Could not create report dock: {e}")

        # Controls is the working tab; the others wait behind it.
        controls_dock.raise_()

        # Keep the dock controls accessible even after every dock is closed.
        panels_button = QToolButton(self)
        panels_button.setText("Panels")
        panels_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        panels_button.setMenu(self.createPopupMenu())
        self.statusBar().addPermanentWidget(panels_button)

        # Qt elides a tabified dock's title to make it fit, and in a narrow
        # right column it cut them past the point of reading: "Contr…", "Sea…",
        # "Transcr…". Elision is the wrong trade here — the titles are one word
        # each, so there is nothing to shorten to. Turned off, the bar keeps the
        # whole name and grows scroll arrows if the column is genuinely too
        # narrow, which at least leaves them legible one at a time.
        self._keep_dock_tab_titles_whole()

        # Connect render signals
        self.render_finished.connect(self.on_render_finished)
        self.render_progress.connect(self.on_render_progress)
        self.analysis_progress.connect(self._on_analysis_progress)
        self.analysis_finished.connect(self._on_analysis_finished)

        # Apply dark theme
        self.apply_dark_theme()

        # Status bar
        self._update_status()

        # Last, because it works by ticking the VR checkbox, and that has to
        # reach every view that was just built.
        startup_splash.stage("Checking how the frames are packed…")
        self._detect_vr_layout()
        
        # Install event filter to handle global key events
        QApplication.instance().installEventFilter(self)

    def showEvent(self, event):
        # Balance the LLM dock only once the window is actually shown, so
        # self.height() is the real size (a singleShot from __init__ fires before
        # the first show and reads the pre-layout height, which starved the dock).
        super().showEvent(event)
        if not getattr(self, "_dock_balanced", False):
            self._dock_balanced = True
            QTimer.singleShot(0, self._balance_docks)
            QTimer.singleShot(0, self._open_edit_at_start)

    def _open_edit_at_start(self):
        """Open the edit timeline on its first clip.

        A QGraphicsView shows a scene wider than itself centred. The edit
        scene is at least 1000 px however few clips it holds, so a short edit
        opened on the empty middle: with three clips the first was a 29 px
        sliver at the left edge, with one or two short ones none showed at all
        until the wheel scrolled them back.
        """
        view = getattr(self, "edit_view", None)
        if view is not None:
            bar = view.horizontalScrollBar()
            bar.setValue(bar.minimum())

    # The least width the timeline keeps, and the most of the window the
    # preview takes while the dock sizes are still the window's to choose.
    TIMELINE_MIN_WIDTH = 560
    PREVIEW_SHARE = 0.32

    def resizeEvent(self, event):
        # The dock sizes were chosen for the size the window opened at. A
        # window opened at 1600px and then maximized would otherwise keep a
        # preview sized for 1600 — wrapped controls on a 3440px screen.
        super().resizeEvent(event)
        if not getattr(self, "_dock_balanced", False):
            return
        timer = getattr(self, "_rebalance_timer", None)
        if timer is None:
            timer = self._rebalance_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(0)
            timer.timeout.connect(self._balance_docks)
        timer.start()

    def event(self, event):
        # The main window's own pixels are only the bars between its docks, so
        # a press that lands on no child is the user taking hold of one. From
        # then on the dock sizes are theirs and a resize leaves them alone.
        if (event.type() == QEvent.Type.MouseButtonPress
                and self.childAt(event.position().toPoint()) is None):
            self._docks_user_sized = True
        return super().event(event)

    def _docks_moved_by_user(self, *_args):
        self._docks_user_sized = True

    def _balance_docks(self):
        if getattr(self, "_docks_user_sized", False):
            return
        self._balance_preview_dock()
        self._balance_bottom_dock()

    def _balance_preview_dock(self):
        """Size the preview for the window: its controls on one line where
        there is room, and no more than its share of the width where not.

        On one line the controls want about 850px. On a wide window that is a
        quarter of it; on a 1080p screen it is nearly half, and the timeline —
        what this window is for — would get what was left. There the preview
        gives way and its controls wrap."""
        dock = getattr(self, "_preview_dock", None)
        if dock is None or not dock.isVisible() or dock.isFloating():
            return
        share = int(self.width() * self.PREVIEW_SHARE)
        natural = dock.sizeHint().width()
        target = max(dock.minimumSizeHint().width(), min(natural, share))
        if dock.width() == target:
            return
        try:
            self.resizeDocks([dock], [target], Qt.Orientation.Horizontal)
        except Exception as e:
            print(f"⚠️ Could not balance the preview dock: {e}")

    def _balance_bottom_dock(self):
        """Give the LLM dock enough height for a usable chat. Lowering the
        top-band floors lets it fit; this forces the split so the conversation
        area isn't crushed by the settings + search rows above it."""
        dock = getattr(self, "_llm_dock", None)
        if dock is None or not dock.isVisible():
            return
        target = max(360, int(self.height() * 0.40))
        try:
            self.resizeDocks([dock], [target], Qt.Orientation.Vertical)
        except Exception:
            pass

    def capture_current_frame_base64(self) -> str | None:
        """
        Capture current frame for LLM.
        
        Live mode:  scene.render() → video + bboxes = one image
        Other modes: cv2 grab from current source file + optional annotation
        """
        # ── Live mode: composited scene capture ──
        if (self.realtime_preview is not None
                and self.preview_stack.currentIndex() == 1):
            b64 = self.realtime_preview.capture_frame_base64()
            if b64:
                tag = " [live overlay]" if self.realtime_preview._overlay_enabled else ""
                print(f"📷 Captured frame at {self.current_time:.1f}s "
                      f"({len(b64) // 1024}KB){tag}")
                return b64

        # ── Precomp / Off mode: cv2 capture ──
        import cv2
        import base64

        try:
            # Determine which video file to read from
            source_path = self.video_path
            if (self.bbox_manager is not None
                    and hasattr(self.bbox_manager, '_sources')
                    and hasattr(self.bbox_manager, '_current_source')):
                source_path = self.bbox_manager._sources.get(
                    self.bbox_manager._current_source, self.video_path
                )

            cap = cv2.VideoCapture(source_path)
            cap.set(cv2.CAP_PROP_POS_MSEC, self.current_time * 1000)
            ret, frame = cap.read()
            cap.release()

            if not ret:
                print(f"❌ Could not read frame at {self.current_time:.1f}s")
                return None

            # Resize
            h, w = frame.shape[:2]
            max_dim = 1024
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

            _, buffer = cv2.imencode(
                '.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90]
            )
            b64 = base64.b64encode(buffer).decode('utf-8')

            tag = ""
            if source_path != self.video_path:
                tag = " [precomp annotated]"

            print(f"📷 Captured frame at {self.current_time:.1f}s "
                  f"({len(b64) // 1024}KB){tag}")
            return b64

        except Exception as e:
            print(f"❌ Frame capture failed: {e}")
            return None

    def eventFilter(self, obj, event):
        """Global event filter for delete, spacebar, and cut-mode exit"""
        if event.type() == event.Type.KeyPress:
            # The filter is app-wide, and several viewers can be alive (tabs of
            # one window, or closed and kept for reuse): only the one on screen
            # answers, or Space would play every video at once.
            if not self.isVisible():
                return False

            if event.key() == Qt.Key_Escape:
                if hasattr(self, 'cut_mode_btn') and self.cut_mode_btn.isChecked():
                    self.cut_mode_btn.setChecked(False)
                    return True

            if (event.key() in (Qt.Key_Z, Qt.Key_Y)
                    and event.modifiers() & Qt.ControlModifier
                    and self.isActiveWindow()):
                # Text boxes (the assistant's input, any line edit) keep their
                # own undo; everywhere else in this window it's the edit's.
                from PySide6.QtWidgets import (QLineEdit, QTextEdit,
                                               QPlainTextEdit, QAbstractSpinBox)
                focused = QApplication.focusWidget()
                if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit,
                                        QAbstractSpinBox)):
                    return False
                redo = (event.key() == Qt.Key_Y
                        or bool(event.modifiers() & Qt.ShiftModifier))
                self.redo_edit() if redo else self.undo_edit()
                return True

            if event.key() == Qt.Key_Space:
                # Don't steal Space from text inputs
                from PySide6.QtWidgets import QLineEdit, QTextEdit, QPlainTextEdit
                focused = QApplication.focusWidget()
                if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit)):
                    return False
                # Space plays whichever timeline you were last working in.
                # Only a *running* edit used to count, so clicking a clip in
                # the edit timeline and pressing Space played the source video.
                if (getattr(self, '_edit_playback_active', False)
                        or getattr(self, '_space_plays_edit', False)):
                    self.toggle_edit_playback()
                else:
                    self.toggle_video_playback()
                return True

            if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
                # A text box's Backspace is a character, not "delete the
                # selected clips" -- typing a time or a search would eat them.
                from PySide6.QtWidgets import QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox
                if isinstance(QApplication.focusWidget(),
                              (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
                    return False
                if (obj == self or
                    (hasattr(self, 'edit_view') and self.edit_view.hasFocus()) or
                    (hasattr(self, 'edit_scene') and len(self.edit_scene.selectedItems()) > 0)):
                    if hasattr(self, 'edit_scene'):
                        self.edit_scene.remove_selected_clips()
                        return True

            if event.key() in (Qt.Key_Left, Qt.Key_Right):
                from PySide6.QtWidgets import QLineEdit, QTextEdit, QPlainTextEdit, QComboBox
                focused = QApplication.focusWidget()
                if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QComboBox)):
                    return False
                step = 1.0 if not (event.modifiers() & Qt.ShiftModifier) else 5.0
                if event.key() == Qt.Key_Right:
                    self.on_time_clicked(self.current_time + step)
                else:
                    self.on_time_clicked(max(0, self.current_time - step))
                return True

        return super().eventFilter(obj, event)
    
    # Interaction hints, shown as the signal timeline's tooltip rather than a
    # permanent bar — they're learn-once, and the bar cost a row of height.
    TIMELINE_HINTS = (
        "Drag signal bars → edit timeline\n"
        "Left-drag background → highlight range, then drag range → edit timeline\n"
        "Ctrl+click / Shift+click / Ctrl+A to multi-select, then Delete to remove"
    )

    def _install_status_info(self):
        """Video stats + selected time live in the status bar.

        Replaces the old info bar: its duration already duplicated the status
        bar, its hints are now the timeline's tooltip, and its "Debug log" box
        was a synced duplicate of the main GUI's (modules.system.debug_console keeps
        them in step, so the one in the main window still drives it).
        """
        self.time_label = QLabel("No time selected")
        self.time_label.setStyleSheet("color: #ff8080; font-family: Consolas; font-weight: bold;")
        self.statusBar().addPermanentWidget(self.time_label)

    def _update_status(self):
        """One status line: video stats + current edit length. The old info bar
        and the existing status message each showed duration; this merges them
        so Actions/Objects aren't lost to whoever calls showMessage last."""
        try:
            edit_len = self.edit_scene.get_total_duration()
        except Exception:
            edit_len = 0.0
        self.statusBar().showMessage(
            f"Duration: {clock(self.video_duration)} • Actions: {len(self.action_types)} • "
            f"Objects: {len(self.object_classes)} | Edit: {edit_len:.1f}s"
        )


    def create_filter_controls(self):
        """Create filter controls for the dock widget"""
        filter_group = CollapsibleSection("Filters", settings_key="controls/filters")
        filter_layout = QVBoxLayout()
        
        # Filter summary
        self.filter_summary = QLabel("All actions/objects visible")
        self.filter_summary.setStyleSheet(f"color: {THEME.text_dim}; font-size: 11px;")
        filter_layout.addWidget(self.filter_summary)

        # Confidence filter display
        self.confidence_label = QLabel(f"Actions: {self.signal_scene.min_action_confidence:.0%} | Objects: {self.signal_scene.min_object_confidence:.0%}")
        self.confidence_label.setStyleSheet(f"color: {THEME.text_dim}; font-size: 11px;")
        filter_layout.addWidget(self.confidence_label)
        
        # Quick filter buttons
        quick_filter_layout = QHBoxLayout()
        
        show_all_btn = QPushButton("Show All")
        show_all_btn.clicked.connect(self.show_all_filters)
        show_all_btn.setToolTip("Show all actions and objects")
        
        hide_all_btn = QPushButton("Hide All")
        hide_all_btn.clicked.connect(self.hide_all_filters)
        hide_all_btn.setToolTip("Hide all actions and objects")
        
        quick_filter_layout.addWidget(show_all_btn)
        quick_filter_layout.addWidget(hide_all_btn)
        filter_layout.addLayout(quick_filter_layout)
        
        # Confidence + Advanced filter buttons — side by side, compact, to keep
        # the Controls dock short (a tall dock forces the whole window past the
        # screen bottom, hiding the LLM chat behind the taskbar).
        _filt_style = "QPushButton { background-color: #2f81f7; padding: 4px 6px; }"
        filter_btn_row = QHBoxLayout()
        self.confidence_filter_btn = QPushButton("Confidence…")
        self.confidence_filter_btn.setToolTip("Set minimum confidence for actions/objects")
        self.confidence_filter_btn.clicked.connect(self.open_confidence_filter)
        self.confidence_filter_btn.setStyleSheet(_filt_style)
        filter_btn_row.addWidget(self.confidence_filter_btn)

        self.filter_dialog_btn = QPushButton("Advanced…")
        self.filter_dialog_btn.setToolTip("Advanced per-type filters")
        self.filter_dialog_btn.clicked.connect(self.open_filter_dialog)
        self.filter_dialog_btn.setStyleSheet(_filt_style)
        filter_btn_row.addWidget(self.filter_dialog_btn)
        filter_layout.addLayout(filter_btn_row)
        
        # Current filters display
        self.current_filters_label = QLabel("")
        self.current_filters_label.setStyleSheet("color: #cccccc; font-size: 10px;")
        self.current_filters_label.setWordWrap(True)
        filter_layout.addWidget(self.current_filters_label)

        # Lives here (not loose in the dock) because it filters the ACTIONS row.
        self.only_highlight_actions_cb = QCheckBox("Show only highlight actions")
        self.only_highlight_actions_cb.setChecked(False)
        self.only_highlight_actions_cb.setToolTip(
            "Off (default): the ACTIONS row shows every detected action.\n"
            "On: only the actions selected into the highlight.\n"
            "(Needs a re-analysis to populate the full list.)"
        )
        self.only_highlight_actions_cb.stateChanged.connect(self.on_only_highlight_actions_changed)
        filter_layout.addWidget(self.only_highlight_actions_cb)

        filter_group.setContentLayout(filter_layout)
        return filter_group
    
    # ================= On-demand analysis (Analyze section) =================

    def create_analyze_section(self):
        """A foldable 'Analyze' section: run action / object / transcript
        analysis on the loaded video, on demand, and fold the result into the
        cache. Advanced knobs stay in the main GUI — these buttons run using
        that GUI's saved settings (read from config.yaml)."""
        section = CollapsibleSection(
            "Analyze", expanded=False, settings_key="controls/analyze")
        lay = QVBoxLayout()
        lay.setSpacing(8)

        # State for the single-run-at-a-time worker.
        self._analysis_thread = None
        self._analysis_cancel = None
        self._analysis_running = None       # kind of the active run, or None
        self._analyze_rows = {}             # kind -> {btn, status, label}

        # Prefill the class/keep lists from the main GUI's saved settings so a
        # run is usually one click.
        try:
            from modules.report.analysis_ondemand import analysis_defaults
            _d = analysis_defaults()
            obj_default = ", ".join(_d.get("object_list", []))
            act_default = ", ".join(_d.get("action_list", []))
            kw_default = ", ".join(_d.get("search_keywords", []))
        except Exception:
            obj_default = act_default = kw_default = ""
        # Transcription always defaults to English; pick another in the row's
        # dropdown per run. (Deliberately ignores the main GUI's saved source
        # language, which is often a stale leftover.)
        lang_default = "en"

        # Motion & scenes / Audio: no inputs — one detector pass each, folded
        # into the cache. Motion covers scene, motion-event and motion-peak rows.
        lay.addLayout(self._make_analyze_row(
            "shots", "Shots",
            "Find every cut, frame-accurate (reads the whole video once). Replaces "
            "the shots the motion pass found, which miss cuts between shots of "
            "similar brightness and shots under half a second; a later motion run "
            "keeps these."))
        lay.addLayout(self._make_analyze_row(
            "motion", "Motion",
            "Detect motion over the whole video: motion events, peaks and sudden "
            "stops (one pass). Also finds shots, unless Shots has already run."))
        lay.addLayout(self._make_analyze_row(
            "audio", "Audio",
            "Detect audio peaks (and the waveform) over the whole video."))
        lay.addLayout(self._make_analyze_row(
            "expressions", "Expressions",
            "Read the expression on the clearest face, once a second, over the "
            "whole video. Saved beside the cache and reused by rules and the "
            "report."))

        # Actions: optional keep-list (blank = all actions).
        self.analyze_actions_field = QLineEdit(act_default)
        self.analyze_actions_field.setPlaceholderText("all actions (or: high kick, archery…)")
        self.analyze_actions_field.setToolTip(
            "Optional. Leave blank to detect every action; or list names to keep "
            "only those. Prefilled from the main window's action keywords.")
        lay.addLayout(self._make_analyze_row(
            "actions", "Actions", "Run action recognition over the whole video",
            extra=self.analyze_actions_field))

        self.analyze_objects_field = QLineEdit(obj_default)
        self.analyze_objects_field.setPlaceholderText("person, car, dog…")
        self.analyze_objects_field.setToolTip(
            "Comma-separated object classes to detect. Prefilled from the main "
            "window's list; edit per run. Change the model/confidence there.")
        lay.addLayout(self._make_analyze_row(
            "objects", "Objects", "Detect the object classes listed above",
            extra=self.analyze_objects_field))

        # Transcript: Run transcribes; a language picker (English by default)
        # sets the spoken language, and the keyword field marks spoken moments
        # on the timeline (amber ticks) and points the TRANSCRIPT ◀▶ at them.
        tr_extra = QWidget()
        tr_v = QVBoxLayout(tr_extra)
        tr_v.setContentsMargins(0, 0, 0, 0)
        tr_v.setSpacing(4)

        lang_row = QHBoxLayout()
        lang_row.setContentsMargins(0, 0, 0, 0)
        lang_row.setSpacing(4)
        lang_row.addWidget(QLabel("Language:"))
        self.analyze_transcript_lang = QComboBox()
        for code in ["auto", "en", "pl", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"]:
            self.analyze_transcript_lang.addItem(code, code)
        _li = self.analyze_transcript_lang.findData(lang_default)
        if _li >= 0:
            self.analyze_transcript_lang.setCurrentIndex(_li)
        self.analyze_transcript_lang.setToolTip(
            "Spoken language for transcription. Defaults to English; 'auto' "
            "detects it. Overrides the main GUI's saved language for this run.")
        lang_row.addWidget(self.analyze_transcript_lang)
        lang_row.addStretch()
        tr_v.addLayout(lang_row)

        kw_row = QHBoxLayout()
        kw_row.setContentsMargins(0, 0, 0, 0)
        kw_row.setSpacing(4)
        self.analyze_transcript_kw = QLineEdit(kw_default)
        self.analyze_transcript_kw.setPlaceholderText("mark words, e.g. goal, score")
        self.analyze_transcript_kw.setToolTip(
            "Mark transcript moments where these words are spoken, on the "
            "timeline. The TRANSCRIPT ◀▶ arrows then jump between the hits. "
            "Blank clears the marking.")
        self.analyze_transcript_kw.returnPressed.connect(self._apply_transcript_keywords)
        kw_row.addWidget(self.analyze_transcript_kw, 1)
        kw_btn = QPushButton()
        kw_btn.setIcon(ui_icons.search(color=THEME.text))
        fit_icon_button(kw_btn)
        kw_btn.setToolTip("Mark these words on the timeline")
        kw_btn.clicked.connect(self._apply_transcript_keywords)
        kw_row.addWidget(kw_btn)
        tr_v.addLayout(kw_row)

        lay.addLayout(self._make_analyze_row(
            "transcript", "Transcript", "Transcribe speech with Whisper",
            extra=tr_extra))
        # Spans a live capture saw while OBS recorded this file.
        from modules.ui.capture_import import make_capture_row
        lay.addLayout(make_capture_row(self))

        hint = QLabel("Runs one pass on this video and folds it into the cache. "
                      "Advanced settings live in the main window.")
        hint.setStyleSheet(f"color: {THEME.text_mute}; font-size: 10px;")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        section.setContentLayout(lay)
        return section

    def _make_analyze_row(self, kind, label, tooltip, extra=None):
        """One Analyze row: optional input widget, a Run button, a status line."""
        box = QVBoxLayout()
        box.setSpacing(3)
        if extra is not None:
            box.addWidget(extra)

        row = QHBoxLayout()
        btn = QPushButton(f"  {label}")
        btn.setIcon(ui_icons.play())
        btn.setToolTip(tooltip)
        btn.clicked.connect(lambda _=False, k=kind: self._toggle_analysis(k))
        row.addWidget(btn)

        status = QLabel("")
        status.setStyleSheet(f"color: {THEME.text_dim}; font-size: 10px;")
        row.addWidget(status, 1)
        box.addLayout(row)

        self._analyze_rows[kind] = {"btn": btn, "status": status, "label": label}
        return box

    def _toggle_analysis(self, kind):
        """Run button doubles as cancel while its own analysis is active."""
        if self._analysis_running == kind:
            if self._analysis_cancel is not None:
                self._analysis_cancel.set()
            self._analyze_rows[kind]["status"].setText("cancelling…")
            return
        if self._analysis_running is not None:
            self.statusBar().showMessage(
                "Another analysis is already running — let it finish first.", 3000)
            return
        self._start_analysis(kind)

    def _start_analysis(self, kind):
        import threading
        from modules.report.analysis_ondemand import (
            run_actions, run_objects, run_transcript, run_motion, run_audio)

        cancel = threading.Event()
        self._analysis_cancel = cancel
        self._analysis_running = kind
        self._set_analyze_busy(kind, True)
        self._analyze_rows[kind]["status"].setText("starting…")

        def progress(current, total, task="", details=""):
            try:
                frac = float(current) / float(total) if total else 0.0
            except Exception:
                frac = 0.0
            frac = max(0.0, min(1.0, frac))
            msg = f"{task}: {details}".strip(" :") if (task or details) else ""
            self.analysis_progress.emit(kind, frac, msg)

        # The preview window lives in the main window, behind its own checkbox.
        # An Analyze run here is the same detection over the same video as the
        # pipeline's stage, so it feeds that window rather than leaving it on
        # its placeholder — but only while the box is ticked. `preview_enabled`
        # is set by whoever opened this viewer and kept current as the box is
        # toggled; a viewer opened on its own leaves it False and costs nothing.
        def preview_fn(frame, boxes, sec):
            if getattr(self, "preview_enabled", False) and not cancel.is_set():
                self.preview_frame.emit(frame, boxes, sec)

        def work():
            try:
                if kind == "motion":
                    result = run_motion(self.video_path, progress=progress, cancel=cancel)
                elif kind == "shots":
                    from modules.report.analysis_ondemand import run_shots
                    result = run_shots(self.video_path, progress=progress, cancel=cancel)
                elif kind == "audio":
                    result = run_audio(self.video_path, progress=progress, cancel=cancel)
                elif kind == "expressions":
                    from modules.report.analysis_ondemand import _Cancelled
                    from modules.vision.face_scan import scan_video
                    # A press of the button means "scan", so the cached file is
                    # replaced rather than handed back unchanged.
                    result = scan_video(
                        self.video_path, use_cache=False,
                        cancel_fn=cancel.is_set,
                        progress_fn=lambda sec, total: progress(
                            sec, total, "Expressions",
                            f"{int(sec) // 60}:{int(sec) % 60:02d}"))
                    if cancel.is_set():
                        raise _Cancelled()
                elif kind == "actions":
                    acts = [s.strip() for s in self.analyze_actions_field.text().split(",") if s.strip()]
                    result = run_actions(self.video_path, interesting_actions=acts,
                                         progress=progress, cancel=cancel,
                                         preview_fn=preview_fn)
                elif kind == "objects":
                    objs = [s.strip() for s in self.analyze_objects_field.text().split(",") if s.strip()]
                    result = run_objects(self.video_path, objs, progress=progress, cancel=cancel,
                                         preview_fn=preview_fn)
                else:
                    lang = self.analyze_transcript_lang.currentData() or "en"
                    result = run_transcript(self.video_path, language=lang,
                                            progress=progress, cancel=cancel)
                self.analysis_finished.emit(kind, result)
            except Exception as e:  # includes _Cancelled and ValueError (no classes)
                self.analysis_finished.emit(kind, e)

        self._analysis_thread = threading.Thread(target=work, daemon=True)
        self._analysis_thread.start()

    def _set_analyze_busy(self, kind, busy):
        """While one run is active, its button becomes Cancel and the others
        disable (heavy GPU work — one at a time)."""
        for k, row in self._analyze_rows.items():
            if k == kind:
                row["btn"].setText("  Cancel" if busy else f"  {row['label']}")
                row["btn"].setIcon(ui_icons.stop() if busy else ui_icons.play())
            else:
                row["btn"].setEnabled(not busy)

    @Slot(str, float, str)
    def _on_analysis_progress(self, kind, frac, msg):
        row = self._analyze_rows.get(kind)
        if not row:
            return
        pct = int(frac * 100)
        row["status"].setText(f"{pct}% · {msg}" if msg else f"{pct}%")

    @Slot(str, object)
    def _on_analysis_finished(self, kind, result):
        from modules.report.analysis_ondemand import _Cancelled
        self._set_analyze_busy(kind, False)
        self._analysis_running = None
        self._analysis_cancel = None
        row = self._analyze_rows.get(kind)

        if isinstance(result, Exception):
            if isinstance(result, _Cancelled):
                if row:
                    row["status"].setText("cancelled")
            else:
                if row:
                    row["status"].setText("failed — see log")
                self.statusBar().showMessage(
                    f"{kind.title()} analysis failed: {str(result)[:80]}", 6000)
                print(f"❌ {kind} analysis failed: {result}")
            return

        if kind == "motion":
            # One pass yields several signals; fold and enable their layers.
            # Its shots only when the frame-accurate ones are not there.
            from modules.report.analysis_ondemand import keep_frame_accurate_shots
            patch = keep_frame_accurate_shots(dict(result or {}), self.cache_data)
            kept_shots = "scenes" not in patch
            if not kept_shots:
                self.cache_data["scenes"] = result.get("scenes", [])
            self.cache_data["motion_events"] = result.get("motion_events", [])
            self.cache_data["motion_peaks"] = result.get("motion_peaks", [])
            self.cache_data["motion_curve"] = result.get("motion_curve")
            self.cache_data["motion_stops"] = result.get("motion_stops", [])
            self._merge_into_cache_file(patch)
            for layer in ("scenes", "motion_events", "motion_peaks", "motion_stops"):
                self._enable_layer_and_reload(layer)
            if row:
                shots = ("frame-accurate shots kept" if kept_shots
                         else f"{len(result.get('scenes', []))} shots")
                row["status"].setText(
                    f"✓ {shots}, "
                    f"{len(result.get('motion_peaks', []))} peaks, "
                    f"{len(result.get('motion_stops', []))} sudden stops")
        elif kind == "shots":
            self.cache_data["scenes"] = result.get("scenes", [])
            self.cache_data["scenes_source"] = result.get("scenes_source")
            self._merge_into_cache_file(dict(result or {}))
            self._enable_layer_and_reload("scenes")
            if row:
                row["status"].setText(f"✓ {len(result.get('scenes', []))} shots, frame-accurate")
        elif kind == "audio":
            self.cache_data["audio_peaks"] = result.get("audio_peaks", [])
            self.cache_data["audio"] = result.get("audio", {})
            self._merge_into_cache_file(result)
            wf = (result.get("audio") or {}).get("waveform")
            if wf:
                self.waveform = wf
                self.signal_scene.set_waveform_data(wf)
            self._enable_layer_and_reload("audio_peaks")
            if row:
                row["status"].setText(f"✓ {len(result.get('audio_peaks', []))} peaks")
        elif kind == "expressions":
            # Not folded into the cache file: the scan keeps its own, which the
            # pipeline, the rules and the report already read.
            if not result:
                if row:
                    row["status"].setText("no readable faces — or the "
                                          "expression model is not installed")
                return
            self.signal_scene.set_expressions(result, rebuild=False)
            self._enable_layer_and_reload("expressions")
            self.refresh_expression_checkboxes()
            if row:
                from modules.vision.face_scan import label_counts
                counts = {k: v for k, v in label_counts(result).items()
                          if v and k != "neutral"}
                top = ", ".join(f"{k} {v}s" for k, v in
                                sorted(counts.items(), key=lambda kv: -kv[1])[:3])
                row["status"].setText(f"✓ {len(result)}s read" +
                                      (f" · {top}" if top else ""))
        elif kind == "actions":
            self.cache_data["actions"] = result
            self.cache_data["actions_all"] = result
            self._merge_into_cache_file({"actions": result, "actions_all": result})
            self._enable_layer_and_reload("actions")
            if row:
                row["status"].setText(f"✓ {len(result)} detections")
        elif kind == "objects":
            self.cache_data["objects"] = result
            self._merge_into_cache_file({"objects": result})
            self._enable_layer_and_reload("objects")
            if row:
                row["status"].setText(f"✓ {len(result)} seconds")
        else:  # transcript
            self.cache_data["transcript"] = result
            self._merge_into_cache_file({"transcript": result})
            self._enable_layer_and_reload("transcript")
            self._refresh_transcript_panel(result.get("segments", []))
            if row:
                row["status"].setText(f"✓ {len(result.get('segments', []))} segments")
            # If keywords were already typed, mark them on the fresh transcript.
            if self.analyze_transcript_kw.text().strip():
                self._apply_transcript_keywords()

        # action_types / object_classes may have grown — refresh the status line.
        self.action_types = self.signal_scene.action_types
        self.object_classes = self.signal_scene.object_classes
        self._update_status()

    def _apply_transcript_keywords(self):
        """Mark the transcript keywords on the timeline (or clear if blank)."""
        kws = [s.strip() for s in self.analyze_transcript_kw.text().split(",") if s.strip()]
        sc = self.signal_scene
        if kws:
            # Marks are drawn on the TRANSCRIPT row, so make sure it's visible.
            sc.visible_layers["transcript"] = True
            cb = getattr(self, "layer_checkboxes", {}).get("transcript")
            if cb is not None and not cb.isChecked():
                cb.blockSignals(True)
                cb.setChecked(True)
                cb.setToolTip("")
                cb.blockSignals(False)
        sc.set_transcript_keywords(kws)   # rebuilds the timeline
        if hasattr(self, "label_panel"):
            self.label_panel.refresh_labels()
        row = self._analyze_rows.get("transcript")
        if row:
            if kws:
                hits = sc._nav_timestamps_transcript()
                row["status"].setText(f"⌕ {len(hits)} match(es)")
            elif not row["status"].text().startswith("✓"):
                row["status"].setText("")

    def _enable_layer_and_reload(self, layer_name):
        """Re-ingest the enlarged cache and make the new layer visible + checked."""
        self.signal_scene.visible_layers[layer_name] = True
        cb = getattr(self, "layer_checkboxes", {}).get(layer_name)
        if cb is not None and not cb.isChecked():
            cb.blockSignals(True)
            cb.setChecked(True)
            cb.setToolTip("")
            cb.blockSignals(False)
        self.signal_scene.reload_cache_data(self.cache_data)  # re-extract + rebuild
        # A composition run can introduce events that did not exist when the
        # Layers panel was built, so its nested list has to be rebuilt too.
        self.refresh_event_checkboxes()
        self.refresh_action_checkboxes()
        self.refresh_object_checkboxes()
        self.refresh_expression_checkboxes()
        if hasattr(self, "label_panel"):
            self.label_panel.refresh_labels()

    def _refresh_transcript_panel(self, segments):
        """Rebuild the Transcript tab's panel with freshly-run segments."""
        try:
            dock = getattr(self, "_transcript_dock", None)
            if dock is None or not segments:
                return
            panel = TranscriptPanel(segments, parent=self)
            panel.seek_requested.connect(self.on_time_clicked)
            dock.setWidget(panel)
            self.transcript_panel = panel
        except Exception as e:
            print(f"⚠️ Could not refresh transcript panel: {e}")

    def _merge_into_cache_file(self, patch: dict):
        """Fold `patch` into this video's on-disk cache via the shared per-signal
        fold (`analysis_ondemand.merge_into_cache`) — the one path both surfaces
        use. It updates every matching cache file (not just the first, which
        could be one the viewer never reads on reopen) and seeds a fresh
        `<hash>.cache.json` from the current in-memory cache_data when there's
        none yet."""
        from modules.report.analysis_ondemand import merge_into_cache
        merge_into_cache(self.video_path, patch, seed=self.cache_data, log=print)

    @staticmethod
    def _toolbar_separator():
        """Thin vertical rule between button groups on the edit toolbar."""
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setFixedWidth(1)
        sep.setStyleSheet(f"background: {THEME.border_strong}; border: none; margin: 4px 2px;")
        return sep

    def create_edit_controls(self):
        """Edit toolbar — buttons grouped playback | clip ops | output, with
        separators, so the row reads as three tools instead of nine buttons.

        It wraps. Side by side these controls are 1557px, which as a row that
        could not break was the least the timeline could ever be: wider than
        the room a 1080p screen has left between the preview and the panels,
        so there the buttons were squeezed until their labels overlapped. With
        room to spare it is still the one line it always was."""
        controls = FlowRow(spacing=6, margins=(4, 2, 4, 2))
        layout = controls.flow

        # -- Playback --
        self.play_edit_btn = QPushButton("Play Edit")
        self.play_edit_btn.setIcon(ui_icons.play())
        self.play_edit_btn.clicked.connect(self.toggle_edit_playback)
        self.play_edit_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME.accent};
                color: {THEME.on_accent};
                font-weight: 600;
                padding: 5px 14px;
                min-width: 90px;
                border: none;
            }}
            QPushButton:hover {{ background-color: {THEME.accent_hover}; }}
            QPushButton:pressed {{ background-color: {THEME.accent_press}; }}
        """)
        self.play_edit_btn.setToolTip("Play all clips in the edit timeline sequentially")
        layout.addWidget(self.play_edit_btn)

        self.stop_edit_btn = QPushButton("Stop")
        self.stop_edit_btn.setIcon(ui_icons.stop())
        self.stop_edit_btn.clicked.connect(self.stop_edit_playback)
        self.stop_edit_btn.setStyleSheet("""
            QPushButton {
                background-color: #8a2a2a;
                color: white;
                border: none;
                font-weight: 600;
                padding: 5px 12px;
            }
            QPushButton:hover { background-color: #9c3434; }
            QPushButton:pressed { background-color: #762222; }
        """)
        layout.addWidget(self.stop_edit_btn)

        layout.addWidget(self._toolbar_separator())

        # -- Clip operations --
        self.add_clip_btn = QPushButton("Add Clip")
        self.add_clip_btn.setIcon(ui_icons.plus())
        self.add_clip_btn.setToolTip("Add a clip at the current playhead time")
        self.add_clip_btn.clicked.connect(self.on_add_clip_clicked)

        self.remove_clips_btn = QPushButton("Delete")
        self.remove_clips_btn.setIcon(ui_icons.trash())
        self.remove_clips_btn.setToolTip("Delete the selected clips from the edit timeline")
        self.remove_clips_btn.clicked.connect(self.on_remove_clips_clicked)

        # Cut Mode toggle
        self.cut_mode_btn = QPushButton("Cut Mode")
        self.cut_mode_btn.setIcon(ui_icons.scissors())
        self.cut_mode_btn.setCheckable(True)
        self.cut_mode_btn.setToolTip(
            "Cut Mode ON:\n"
            "  • Left-click on a clip to cut it at that point\n"
            "  • Right-click for trim / cut menu\n"
            "  • Press C while hovering to cut at cursor\n\n"
            "Cut Mode OFF: normal drag/select behaviour"
        )
        self.cut_mode_btn.toggled.connect(self.toggle_cut_mode)
        self.cut_mode_btn.setStyleSheet(f"""
            QPushButton:checked {{
                background-color: #7a2a1a;
                border: 1px solid #ff6040;
                color: #ffccaa;
            }}
            QPushButton:checked:hover {{ background-color: #8a3a2a; }}
        """)

        # -- Output --
        self.save_cache_btn = QPushButton("Save")
        self.save_cache_btn.setIcon(ui_icons.save())
        self.save_cache_btn.clicked.connect(self.on_save_cache_clicked)
        self.save_cache_btn.setToolTip("Save current edit timeline to cache for future use")

        self.export_btn = QPushButton("Export")
        self.export_btn.setIcon(ui_icons.export())
        self.export_btn.setToolTip("Export the edit timeline")
        self.export_btn.clicked.connect(self.on_export_clicked)

        # Duration label
        self.edit_duration_label = QLabel("Edit duration: 0.0s")
        self.edit_duration_label.setStyleSheet(
            f"color: {THEME.success}; font-weight: 600;")

        layout.addWidget(self.add_clip_btn)
        layout.addWidget(self.remove_clips_btn)
        layout.addWidget(self.cut_mode_btn)
        layout.addWidget(self._toolbar_separator())
        layout.addWidget(self.save_cache_btn)
        layout.addWidget(self.export_btn)
        
        # Video output mode (CPU/GPU), shared with the main GUI via config.
        # Hardware HEVC is rejected by some VR players; CPU libx265 is VR-safe.
        # Auto picks CPU for VR footage and the GPU otherwise.
        self.render_mode_combo = QComboBox()
        self.render_mode_combo.addItem("Video: Auto (CPU for VR, GPU otherwise)", "auto")
        self.render_mode_combo.addItem("Video: CPU x265 (VR-safe, slow)", "cpu")
        self.render_mode_combo.addItem("Video: GPU (fast, may break VR)", "gpu")
        self.render_mode_combo.setToolTip(
            "How the highlight video is encoded:\n"
            "Auto — CPU x265 for VR footage (side-by-side, or wider than 4096 px),\n"
            "   the hardware encoder for everything else.\n"
            "CPU x265 — re-encode on the CPU with libx265 (HEVC), matching how VR\n"
            "   sources are authored. VR-safe, but slow at 6K.\n"
            "GPU — re-encode with the hardware encoder. Fast, but the HEVC output\n"
            "   may not play in VR players like HereSphere."
        )
        _tl_rm = self._load_render_mode_default()
        _tl_i = self.render_mode_combo.findData(_tl_rm)
        if _tl_i >= 0:
            self.render_mode_combo.setCurrentIndex(_tl_i)
        self.render_mode_combo.currentIndexChanged.connect(
            lambda: self._save_render_mode(self.render_mode_combo.currentData()))
        layout.addWidget(self.render_mode_combo)

        self.render_highlight_btn = QPushButton("Render Highlight Video")
        self.render_highlight_btn.setIcon(ui_icons.render())
        self.render_highlight_btn.clicked.connect(self.on_render_highlight_clicked)
        self.render_highlight_btn.setStyleSheet("""
            QPushButton {
                background-color: #2a7a2a;
                font-weight: bold;
                padding: 4px 8px;
            }
        """)
        self.render_highlight_btn.setToolTip("Render edit timeline clips into a single highlight video file")
        layout.addWidget(self.render_highlight_btn)

        layout.addStretch()

        layout.addWidget(self.edit_duration_label)

        # Nine controls plus a combo need more width than a window on a scaled
        # display always has, and a QHBoxLayout that runs out of room stops
        # drawing rather than shrinking — "Edit duration" was reported cut in
        # half at the right edge. Scrolling keeps every control reachable.
        return fit.scrollable_row(controls)

    def _keep_dock_tab_titles_whole(self):
        """Stop the dock tab bar from eliding one-word panel names.

        The tab bars only exist once the docks are tabified, and Qt recreates
        them when docks are moved, so this is best-effort and safe to call
        again. Scroll buttons are the deliberate fallback: a name you can reach
        beats a name that has been shortened to "Sea…".
        """
        try:
            from PySide6.QtWidgets import QTabBar
            for bar in self.findChildren(QTabBar):
                bar.setElideMode(Qt.TextElideMode.ElideNone)
                bar.setUsesScrollButtons(True)
        except Exception as e:
            print(f"⚠️ Could not adjust dock tab titles: {e}")

    def create_search_dock(self):
        from PySide6.QtWidgets import QDockWidget
        from video_ai_editor.search_panel import SearchPanel

        dock = QDockWidget("Search", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        dock.setMinimumWidth(300)

        face_db_path = os.path.join(os.path.dirname(self.video_path), "..", "cache", "face_db.json")
        face_db_path = os.path.normpath(face_db_path)
        if not os.path.exists(face_db_path):
            face_db_path = os.path.join("cache", "face_db.json")

        panel = SearchPanel(
            cache_data=self.cache_data or {},
            video_duration=self.video_duration,
            on_jump=self.on_time_clicked,
            on_add_clip=lambda s, e: self.edit_scene.add_clip(s, e),
            face_db_path=face_db_path if os.path.exists(face_db_path) else None,
        )
        dock.setWidget(panel)
        return dock

    def create_report_dock(self):
        """Reports about this video, with their times clickable
        (`video_ai_editor/report_panel.py`): a time moves the playhead, and a
        time in another video opens that video at it."""
        from PySide6.QtWidgets import QDockWidget

        from video_ai_editor.report_panel import ReportHost, ReportPanel

        dock = QDockWidget("Report", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        dock.setMinimumWidth(260)
        self.report_panel = ReportPanel(self.video_path, parent=self)
        self.report_panel.seek_requested.connect(self._seek_from_report)
        # The host puts the panel in the dock, or in a window of its own
        # ("Pop out"), and remembers which.
        self._report_host = ReportHost(
            self, dock, self.report_panel,
            title=f"Report — {os.path.basename(self.video_path or '')}")
        return dock

    def show_report(self, path):
        """Show ``path`` in the Report tab (or its window) and bring it forward."""
        panel = getattr(self, 'report_panel', None)
        if panel is None:
            return False
        panel.load(path)
        host = getattr(self, '_report_host', None)
        if host is not None:
            host.reveal()
        return True

    def _seek_from_report(self, seconds, video):
        """A time clicked in this viewer's report.

        This video's time, with this viewer on screen: move the playhead.
        Otherwise the main window brings the right viewer forward (another
        video, or this one from a hidden tab) and it jumps there. A popped-out
        report is the app's one report window and is left exactly as it was,
        and put back on top for the next click; a report in the tab is shown
        in the new viewer's tab instead, since this one goes out of sight."""
        if not video:
            if self.isVisible():
                self._jump_to_time(seconds)
                return
            video = self.video_path              # a hidden tab: bring it back
        owner = getattr(self, '_owner', None)
        if owner is None or not hasattr(owner, 'open_timeline_viewer'):
            print(f"⚠️ Report link to another video, but no main window: {video}")
            return
        if not os.path.isfile(video):
            print(f"⚠️ Report link to a video that is not there: {video}")
            return
        report = getattr(self.report_panel, 'path', None)
        host = getattr(self, '_report_host', None)
        popped = bool(host is not None and host.popped)
        owner.open_timeline_viewer(video_path=video)
        window = getattr(owner, 'timeline_window', None)
        if window is None:
            return
        try:
            if window is not self and report and not popped:
                window.show_report(report)
            window._jump_to_time(seconds)
        except RuntimeError:                       # the new window went away
            pass
        if popped:
            host.keep_on_top()

    def create_transcript_dock(self):
        """Create transcript dock — reads from SRT or transcript txt next to video"""
        from PySide6.QtWidgets import QDockWidget
        import os

        dock = QDockWidget("Transcript", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        dock.setMinimumWidth(260)

        segments = self._load_transcript_segments()

        self.transcript_panel = TranscriptPanel(segments, parent=self)
        self.transcript_panel.seek_requested.connect(self.on_time_clicked)

        dock.setWidget(self.transcript_panel)
        return dock

    def _load_transcript_segments(self) -> list:
        """
        Try to load transcript segments from files next to the video.
        Priority: .srt (has timestamps) → _transcript.txt (fallback, no timestamps)
        """
        import os
        import re

        base = os.path.splitext(self.video_path)[0]
        video_dir = os.path.dirname(self.video_path)

        # ── 1. Try any SRT next to the video ──
        # Check base.srt, base_en.srt, base_pl.srt etc.
        srt_candidates = [
            f"{base}.srt",
        ]
        # Also scan directory for any srt matching the base name
        try:
            video_name = os.path.splitext(os.path.basename(self.video_path))[0]
            for f in os.listdir(video_dir):
                if f.startswith(video_name) and f.endswith(".srt"):
                    srt_candidates.append(os.path.join(video_dir, f))
        except Exception:
            pass

        for srt_path in srt_candidates:
            if os.path.exists(srt_path):
                segments = self._parse_srt(srt_path)
                if segments:
                    print(f"✅ Transcript: loaded {len(segments)} segments from {os.path.basename(srt_path)}")
                    return segments

        # ── 2. Fallback: _transcript.txt (no timestamps, show as one block) ──
        txt_path = f"{base}_transcript.txt"
        if os.path.exists(txt_path):
            return self._parse_transcript_txt(txt_path)

        print("⚠️ No transcript file found next to video")
        return []

    def _parse_srt(self, srt_path: str) -> list:
        """Parse SRT file into [{start, end, text}] segments"""
        import re
        segments = []
        try:
            with open(srt_path, "r", encoding="utf-8-sig") as f:
                content = f.read()

            # Split into blocks
            blocks = re.split(r'\n\s*\n', content.strip())
            for block in blocks:
                lines = block.strip().splitlines()
                if len(lines) < 3:
                    continue
                # lines[0] = index, lines[1] = timestamps, lines[2+] = text
                time_match = re.match(
                    r'(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})',
                    lines[1]
                )
                if not time_match:
                    continue
                h1,m1,s1,ms1, h2,m2,s2,ms2 = map(int, time_match.groups())
                start = h1*3600 + m1*60 + s1 + ms1/1000
                end   = h2*3600 + m2*60 + s2 + ms2/1000
                text  = " ".join(lines[2:]).strip()
                if text:
                    segments.append({"start": start, "end": end, "text": text})
        except Exception as e:
            print(f"⚠️ SRT parse error: {e}")
        return segments

    def _parse_transcript_txt(self, txt_path: str) -> list:
        """
        Parse enhanced transcript txt into segments.
        Format: [12.3s] Some text. [45.1s pause] More text.
        Returns segments with approximate timestamps.
        """
        import re
        segments = []
        try:
            with open(txt_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Split on timestamp markers like [12.3s]
            parts = re.split(r'(\[\d+\.?\d*s\])', content)
            current_time = 0.0
            for i, part in enumerate(parts):
                ts_match = re.match(r'\[(\d+\.?\d*)s\]', part.strip())
                if ts_match:
                    current_time = float(ts_match.group(1))
                else:
                    text = part.strip()
                    # Skip pause markers
                    text = re.sub(r'\[\d+\.?\d*s pause\]', '', text).strip()
                    if text and len(text) > 3:
                        segments.append({
                            "start": current_time,
                            "end": current_time + 5.0,  # approximate
                            "text": text
                        })
        except Exception as e:
            print(f"⚠️ Transcript txt parse error: {e}")
        return segments


    def create_controls_dock(self):
        """Create dock widget with controls including filters"""
        dock = QDockWidget("Controls", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        
        controls_widget = QWidget()
        layout = QVBoxLayout(controls_widget)
        layout.setSpacing(8)

        # ADD FILTER CONTROLS
        filter_controls = self.create_filter_controls()
        layout.addWidget(filter_controls)

        # Run analysis on demand (fills the cache without leaving the viewer)
        analyze_section = self.create_analyze_section()
        layout.addWidget(analyze_section)

        # Layer visibility controls
        layer_group = CollapsibleSection("Visible Layers", settings_key="controls/layers")
        layer_layout = QVBoxLayout()
        
        self.layer_checkboxes = {}
        any_hidden = False
        for layer_name in self.signal_scene.visible_layers.keys():
            display_name = layer_name.replace('_', ' ').title()
            has_data = self.signal_scene.layer_has_data(layer_name)
            checkbox = QCheckBox(display_name)
            # Start empty signal types unchecked + hidden to reduce clutter, and
            # the rest as they were last left (scene.chosen_layers, saved with
            # the filters). setChecked runs before the connect below, so it
            # won't fire toggle_layer.
            chosen = getattr(self.signal_scene, "chosen_layers", {}).get(layer_name, True)
            checkbox.setChecked(has_data and chosen)
            if has_data and not chosen:
                self.signal_scene.visible_layers[layer_name] = False
            if not has_data:
                self.signal_scene.visible_layers[layer_name] = False
                checkbox.setToolTip("No detections for this signal type")
                any_hidden = True
            checkbox.stateChanged.connect(
                lambda state, name=layer_name: self.toggle_layer(name, state)
            )
            self.layer_checkboxes[layer_name] = checkbox

            if layer_name == 'actions':
                # Same shape as objects below: the checkbox shows the group,
                # the caret expands a checkbox per action category.
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(4)
                row_layout.addWidget(checkbox)
                row_layout.addStretch()
                self._action_fold = self._mini_button("▾", "Hide the action list")
                self._action_fold.setFixedSize(34, 16)
                self._action_fold.setVisible(False)   # nothing to fold until detections exist
                self._action_fold.clicked.connect(self._toggle_action_fold)
                row_layout.addWidget(self._action_fold)
                layer_layout.addWidget(row)

                self._action_rows_expanded = True
                self._action_box = QWidget()
                act_layout = QVBoxLayout(self._action_box)
                act_layout.setContentsMargins(18, 0, 0, 0)   # reads as a child row
                act_layout.setSpacing(2)
                self._action_box.setVisible(False)
                layer_layout.addWidget(self._action_box)
                continue

            if layer_name == 'objects':
                # Same shape as the events group below it. Built here for the
                # same reason: an object class is a row on the timeline, and
                # this panel is where rows get shown and hidden.
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(4)
                row_layout.addWidget(checkbox)
                row_layout.addStretch()
                self._object_fold = self._mini_button("▾", "Hide the object list")
                self._object_fold.setFixedSize(34, 16)
                self._object_fold.setVisible(False)   # nothing to fold until detections exist
                self._object_fold.clicked.connect(self._toggle_object_fold)
                row_layout.addWidget(self._object_fold)
                layer_layout.addWidget(row)

                self._object_rows_expanded = True
                self._object_box = QWidget()
                obj_layout = QVBoxLayout(self._object_box)
                obj_layout.setContentsMargins(18, 0, 0, 0)   # reads as a child row
                obj_layout.setSpacing(2)
                self._object_box.setVisible(False)
                layer_layout.addWidget(self._object_box)
                continue

            if layer_name == 'expressions':
                # Same shape as objects: the checkbox shows the group, the
                # caret a checkbox per expression class the scan found.
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(4)
                row_layout.addWidget(checkbox)
                row_layout.addStretch()
                self._expression_fold = self._mini_button("▾", "Hide the expression list")
                self._expression_fold.setFixedSize(34, 16)
                self._expression_fold.setVisible(False)   # nothing to fold until a scan exists
                self._expression_fold.clicked.connect(self._toggle_expression_fold)
                row_layout.addWidget(self._expression_fold)
                layer_layout.addWidget(row)

                self._expression_rows_expanded = True
                self._expression_box = QWidget()
                ex_layout = QVBoxLayout(self._expression_box)
                ex_layout.setContentsMargins(18, 0, 0, 0)   # reads as a child row
                ex_layout.setSpacing(2)
                self._expression_box.setVisible(False)
                layer_layout.addWidget(self._expression_box)
                continue

            if layer_name == 'events':
                # Same shape as Visual Search below: the layer checkbox means
                # "show the group", the caret expands a checkbox per composed
                # event. Built here rather than only in the Advanced dialog
                # because these are rows on the timeline, and the Layers panel is
                # where rows get shown and hidden.
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(4)
                row_layout.addWidget(checkbox)
                row_layout.addStretch()
                self._event_fold = self._mini_button("▾", "Hide the event list")
                self._event_fold.setFixedSize(34, 16)
                self._event_fold.setVisible(False)   # nothing to fold until rules run
                self._event_fold.clicked.connect(self._toggle_event_fold)
                row_layout.addWidget(self._event_fold)
                layer_layout.addWidget(row)

                self._event_rows_expanded = True
                self._event_box = QWidget()
                ev_layout = QVBoxLayout(self._event_box)
                ev_layout.setContentsMargins(18, 0, 0, 0)   # reads as a child row
                ev_layout.setSpacing(2)
                self._event_box.setVisible(False)
                layer_layout.addWidget(self._event_box)
                continue

            if layer_name != 'visual_search':
                layer_layout.addWidget(checkbox)
                continue

            # Visual Search owns a nested object list, so its row also carries a
            # fold toggle. The checkbox still means "show the layer"; the caret
            # only expands the per-object controls.
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)
            row_layout.addWidget(checkbox)
            row_layout.addStretch()
            self._visual_query_fold = QPushButton("▾")
            # setFlat() isn't enough: the app's theme styles QPushButton with a
            # background and padding, which turns this into a full-size button.
            # Override it to a bare caret.
            self._visual_query_fold.setStyleSheet(
                "QPushButton{border:none;background:transparent;color:#888;"
                "padding:0px;margin:0px;font-size:9pt;}"
                "QPushButton:hover{color:#fff;}"
            )
            self._visual_query_fold.setFixedSize(34, 16)   # fits '▸ 2/3' without reflowing
            self._visual_query_fold.setCursor(Qt.PointingHandCursor)
            self._visual_query_fold.setVisible(False)   # nothing to fold until a search runs
            self._visual_query_fold.clicked.connect(self._toggle_visual_query_fold)
            row_layout.addWidget(self._visual_query_fold)
            layer_layout.addWidget(row)

            # One checkbox per searched object, nested under the layer.
            # Populated after each scan — no queries exist when the UI is built.
            self._visual_queries_expanded = True
            self._visual_query_box = QWidget()
            vq_layout = QVBoxLayout(self._visual_query_box)
            vq_layout.setContentsMargins(18, 0, 0, 0)   # indent: reads as a child of the layer
            vq_layout.setSpacing(2)
            self._visual_query_box.setVisible(False)
            layer_layout.addWidget(self._visual_query_box)

        if any_hidden:
            self.signal_scene.build_timeline()

        layer_group.setContentLayout(layer_layout)
        layout.addWidget(layer_group)
        self.refresh_visual_query_checkboxes()
        self.refresh_event_checkboxes()
        self.refresh_action_checkboxes()
        self.refresh_object_checkboxes()
        self.refresh_expression_checkboxes()

        # Avoid ranges — exclude a dragged-selection range from highlight selection
        avoid_group = CollapsibleSection(
            "Avoid in Highlights", expanded=False, settings_key="controls/avoid")
        avoid_layout = QHBoxLayout()
        self.avoid_range_btn = QPushButton("Avoid selected range")
        self.avoid_range_btn.setIcon(ui_icons.ban())
        self.avoid_range_btn.setToolTip(
            "Drag-select a range on the timeline, then click to exclude it from "
            "highlight selection on the next run."
        )
        self.avoid_range_btn.clicked.connect(self._avoid_selected_range)
        avoid_layout.addWidget(self.avoid_range_btn)
        self.clear_avoid_btn = QPushButton("Clear")
        self.clear_avoid_btn.setToolTip("Remove all avoid ranges")
        self.clear_avoid_btn.clicked.connect(self._clear_avoid_ranges)
        avoid_layout.addWidget(self.clear_avoid_btn)
        avoid_group.setContentLayout(avoid_layout)
        layout.addWidget(avoid_group)

        # Merge threshold controls
        merge_group = CollapsibleSection(
            "Merge Signals", expanded=False, settings_key="controls/merge")
        merge_layout = QVBoxLayout()

        merge_row = QHBoxLayout()
        merge_row.addWidget(QLabel("Gap:"))

        self.merge_slider = QSlider(Qt.Orientation.Horizontal)
        self.merge_slider.setMinimum(0)
        self.merge_slider.setMaximum(50)  # 0 to 5.0 seconds
        # Tenths of a second; matches the scene's default merge_threshold.
        self.merge_slider.setValue(int(round(self.signal_scene.merge_threshold * 10)))
        self.merge_slider.setTickInterval(10)
        self.merge_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.merge_slider.valueChanged.connect(self.on_merge_changed)
        merge_row.addWidget(self.merge_slider)

        self.merge_value_label = QLabel(
            f"{self.merge_slider.value() / 10:.1f}s" if self.merge_slider.value() else "Off")
        self.merge_value_label.setStyleSheet(f"color: {THEME.accent}; font-weight: bold; min-width: 36px;")
        merge_row.addWidget(self.merge_value_label)

        merge_layout.addLayout(merge_row)

        merge_hint = QLabel("Merge nearby signals into continuous blocks")
        merge_hint.setStyleSheet("color: #888; font-size: 10px;")
        merge_hint.setWordWrap(True)
        merge_layout.addWidget(merge_hint)

        merge_group.setContentLayout(merge_layout)
        # Header shows the live value so the folded section still reads at a glance.
        merge_group.set_hint(self.merge_value_label.text())
        self.merge_slider.valueChanged.connect(
            lambda _=None, g=merge_group: g.set_hint(self.merge_value_label.text()))
        layout.addWidget(merge_group)

        # Waveform peak sensitivity — controls the ◀▶ arrows + amber markers on
        # the AUDIO WAVEFORM row (jump between loud moments).
        wpeak_group = CollapsibleSection(
            "Waveform Peaks", expanded=False, settings_key="controls/wpeaks")
        wpeak_layout = QVBoxLayout()

        wpeak_row = QHBoxLayout()
        wpeak_row.addWidget(QLabel("Sensitivity:"))

        self.wpeak_slider = QSlider(Qt.Orientation.Horizontal)
        self.wpeak_slider.setMinimum(0)
        self.wpeak_slider.setMaximum(100)   # 0..100 % → sensitivity 0.0..1.0
        init_pct = int(round(self.signal_scene.waveform_peak_sensitivity * 100))
        self.wpeak_slider.setValue(init_pct)
        self.wpeak_slider.setTickInterval(25)
        self.wpeak_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.wpeak_slider.valueChanged.connect(self.on_wpeak_sensitivity_changed)
        wpeak_row.addWidget(self.wpeak_slider)

        self.wpeak_value_label = QLabel(f"{init_pct}%")
        self.wpeak_value_label.setStyleSheet("color: #ffc400; font-weight: bold; min-width: 36px;")
        wpeak_row.addWidget(self.wpeak_value_label)

        wpeak_layout.addLayout(wpeak_row)

        wpeak_hint = QLabel("Higher = only the loudest moments. Use ◀▶ on the "
                            "AUDIO WAVEFORM row to jump between them.")
        wpeak_hint.setStyleSheet("color: #888; font-size: 10px;")
        wpeak_hint.setWordWrap(True)
        wpeak_layout.addWidget(wpeak_hint)

        wpeak_group.setContentLayout(wpeak_layout)
        wpeak_group.set_hint(self.wpeak_value_label.text())
        self.wpeak_slider.valueChanged.connect(
            lambda _=None, g=wpeak_group: g.set_hint(self.wpeak_value_label.text()))
        layout.addWidget(wpeak_group)

        # Playback controls. The old Transcript/Search toggle buttons are gone:
        # those panels are now tabs on the right dock area (see init_ui).
        playback_group = CollapsibleSection("Playback", settings_key="controls/playback")
        playback_layout = QVBoxLayout()

        self.follow_playhead_checkbox = QCheckBox("Follow Playhead")
        self.follow_playhead_checkbox.setChecked(True)
        self.follow_playhead_checkbox.setToolTip(
            "Auto-scroll the timeline to keep the playhead visible during playback"
        )
        self.follow_playhead_checkbox.stateChanged.connect(self.toggle_follow_playhead)
        playback_layout.addWidget(self.follow_playhead_checkbox)

        playback_group.setContentLayout(playback_layout)

        layout.addWidget(playback_group)
        layout.addStretch()

        # Scroll the controls instead of letting them set the dock's minimum
        # height. Set directly, this column's ~600px of groups forced the whole
        # top band that tall, which pushed the window past the screen bottom and
        # hid the LLM chat behind the taskbar. Scrolling drops the floor to
        # nothing, so the window can actually fit the screen.
        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setFrameShape(QScrollArea.NoFrame)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        controls_scroll.setWidget(controls_widget)

        # The scroll area removes the height floor (the point), but it also drops
        # the width floor the content used to provide — without this the dock
        # collapses to a sliver and the labels get clipped. Same pattern as the
        # Search/Transcript docks.
        dock.setMinimumWidth(260)
        dock.setWidget(controls_scroll)
        return dock
    
    def open_confidence_filter(self):
        """Open the confidence filter dialog"""
        if not hasattr(self, 'confidence_dialog'):
            self.confidence_dialog = ConfidenceFilterDialog(self.signal_scene, self)
            self.confidence_dialog.finished.connect(self.on_confidence_filter_closed)
        
        self.confidence_dialog.show()
        self.confidence_dialog.raise_()
        self.confidence_dialog.activateWindow()
    
    def on_confidence_filter_closed(self):
        """Update filter summary when confidence dialog closes"""
        self.update_filter_summary()
    
    def update_filter_summary(self):
        """Update the filter summary display"""
        if hasattr(self, 'signal_scene'):
            visible_actions = self.signal_scene.get_filtered_actions()
            visible_objects = self.signal_scene.get_filtered_objects()
            
            total_actions = len(self.signal_scene.action_types)
            total_objects = len(self.signal_scene.object_classes)
            
            action_text = f"{len(visible_actions)}/{total_actions} actions"
            object_text = f"{len(visible_objects)}/{total_objects} objects"

            parts = [action_text, object_text]
            # Only mentioned when the video actually has composed events, so the
            # summary doesn't read "0/0 events" for everyone who never used rules.
            events = getattr(self.signal_scene, 'visible_events', {})
            if events:
                shown = sum(1 for v in events.values() if v)
                parts.append(f"{shown}/{len(events)} events")

            self.filter_summary.setText("Showing: " + ", ".join(parts))
            self.confidence_label.setText(f"Actions: {self.signal_scene.min_action_confidence:.0%} | Objects: {self.signal_scene.min_object_confidence:.0%}")

            # Show which specific filters are active
            filter_details = []
            
            if (self.signal_scene.min_action_confidence > 0 or self.signal_scene.max_action_confidence < 1 
                or self.signal_scene.min_object_confidence > 0 or self.signal_scene.max_object_confidence < 1):
                filter_details.append(f"Actions≥{self.signal_scene.min_action_confidence:.0%}, Objects≥{self.signal_scene.min_object_confidence:.0%}")
            
            if len(visible_actions) < total_actions:
                if len(visible_actions) <= 3:
                    filter_details.append(f"Actions: {', '.join(visible_actions)}")
                else:
                    filter_details.append(f"Actions: {len(visible_actions)} shown")
            
            if len(visible_objects) < total_objects:
                if len(visible_objects) <= 3:
                    filter_details.append(f"Objects: {', '.join(visible_objects)}")
                else:
                    filter_details.append(f"Objects: {len(visible_objects)} shown")
            
            if filter_details:
                self.current_filters_label.setText(" | ".join(filter_details))
            else:
                self.current_filters_label.setText("No filters applied")

    # ── swap a chosen clip for the next best one ───────────────────────
    def _swap_session(self):
        """The session for this cut, built on first use from the saved report.

        Returns ``None`` — after saying why — when there is nothing to swap
        from. Re-choosing needs the per-second score, and only the report keeps
        it; a cut made before reports existed, or with the report deleted, can
        still be viewed but not re-chosen.
        """
        session = getattr(self, "_highlight_swap_session", None)
        if session is not None:
            return session

        from modules.segments.highlight_swap import SwapSession, report_path_for

        path = report_path_for(self.video_path)
        if not path:
            self._swap_message("No highlight report was found next to this video, "
                               "so there is nothing to re-choose from. Run the "
                               "highlighter again to write one.")
            return None
        try:
            session = SwapSession.from_report(path)
        except Exception as exc:
            print(f"⚠️ Could not read {path}: {exc}")
            self._swap_message(f"The highlight report could not be read:\n{exc}")
            return None
        if not session.usable:
            self._swap_message("This report was written before the score was "
                               "saved with it. Re-run the highlighter to enable "
                               "swapping.")
            return None

        self._highlight_swap_session = session
        return session

    def _swap_message(self, text):
        QMessageBox.information(self, "Swap clip", text)

    def _apply_swapped_segments(self, session):
        """Push the session's segments back into the timeline and redraw."""
        self.cache_data['highlight_segments'] = [
            [float(start), float(end)] for start, end in session.segments
        ]
        # The parallel score metadata no longer lines up with the segments, and
        # a stale score under a swapped clip is worse than no score at all.
        self.cache_data.pop('highlight_metadata', None)
        self.signal_scene.highlight_swaps_done = len(session.rejected)
        self.signal_scene.cache_data = self.cache_data
        self.signal_scene.build_timeline()

    def on_swap_highlight(self, index):
        session = self._swap_session()
        if session is None:
            return
        try:
            replaced = session.segments[index]
        except IndexError:
            return
        if not session.swap(index):
            self._swap_message("There is no other moment left to offer for this "
                               "clip — everything else is either already in the "
                               "highlight or has been turned down.")
            return
        self._apply_swapped_segments(session)
        print(f"🔀 Swapped highlight {index + 1} "
              f"({replaced[0]:.1f}s–{replaced[1]:.1f}s) for another moment")

    def on_undo_highlight_swap(self):
        session = getattr(self, "_highlight_swap_session", None)
        if session is None or not session.undo():
            return
        self._apply_swapped_segments(session)
        print("↩ Undid the last highlight swap")

    def get_highlights_from_signal_data(self):
        """Extract highlights from signal timeline cache data"""
        # This would require access to the main window's cache data
        # For now, we'll check if parent has cache_data
        highlights = []
        
        try:
            # Try to get parent window
            parent = self.parent()
            while parent and not hasattr(parent, 'cache_data'):
                parent = parent.parent()
            
            if parent and hasattr(parent, 'cache_data'):
                cache_data = parent.cache_data
                
                # Look for highlight segments in cache data
                if 'final_segments' in cache_data:
                    for segment in cache_data['final_segments']:
                        if isinstance(segment, (list, tuple)) and len(segment) >= 2:
                            start, end = segment[0], segment[1]
                            if end > start:  # Valid duration
                                highlights.append((start, end))
                
                # Also check for segments under analysis data
                elif 'analysis' in cache_data and 'final_segments' in cache_data['analysis']:
                    for segment in cache_data['analysis']['final_segments']:
                        if isinstance(segment, (list, tuple)) and len(segment) >= 2:
                            start, end = segment[0], segment[1]
                            if end > start:
                                highlights.append((start, end))
        except Exception as e:
            print(f"⚠️ Error extracting highlights from signal data: {e}")
        
        return highlights

    @Slot(str)
    def _on_avoid_person(self, identity_id):
        self.avoided_identity_ids.add(identity_id)
        name = (self._face_bank.name_for(identity_id)
                if getattr(self, "_face_bank", None) else identity_id[:8])
        self.statusBar().showMessage(f"🚫 Avoiding {name} — {len(self.avoided_identity_ids)} total", 3000)

    @Slot(int, int)
    def on_clip_reordered(self, from_idx, to_idx):
        self.statusBar().showMessage(
            f"✅ Moved Clip {from_idx + 1} → position {to_idx + 1}", 3000
        )

    @Slot(int)
    def toggle_follow_playhead(self, state):
        """Toggle whether the timeline auto-scrolls to follow the playhead"""
        follow = bool(state)
        if hasattr(self, 'signal_view'):
            self.signal_view.follow_playhead = follow
        self.statusBar().showMessage(f"Follow playhead: {'ON' if follow else 'OFF'}", 2000)
       
    @Slot()
    def on_save_cache_clicked(self):
        """Save current edit timeline to cache"""
        if hasattr(self, 'edit_scene'):
            # Try to save using the cache system
            try:
                if hasattr(self.edit_scene, 'save_clips_to_cache'):
                    success = self.edit_scene.save_clips_to_cache()
                    if success:
                        self.statusBar().showMessage("✅ Edit timeline saved to cache", 3000)
                    else:
                        self.statusBar().showMessage("⚠️ Failed to save to cache", 3000)
                else:
                    self.statusBar().showMessage("⚠️ Cache saving not available in this scene", 3000)
            except Exception as e:
                self.statusBar().showMessage(f"⚠️ Error saving to cache: {str(e)[:50]}...", 3000)
        else:
            self.statusBar().showMessage("⚠️ No edit timeline available", 3000)

    @Slot(str, int)
    def toggle_layer(self, layer_name, state):
        """Toggle visibility of a layer - and remember it, so a restart opens
        on the same layers."""
        visible = (state == Qt.CheckState.Checked.value)
        chooser = getattr(self.signal_scene, "choose_layer", None)
        if chooser is not None:
            chooser(layer_name, visible)
        else:
            self.signal_scene.visible_layers[layer_name] = visible
        self.signal_scene.build_timeline()

    def _enable_layer(self, layer_name, rebuild=True):
        """Programmatically make a layer visible and sync its checkbox. Used
        when a signal gains data after the UI was built (e.g. visual search
        findings arriving post-processing)."""
        self.signal_scene.visible_layers[layer_name] = True
        checkbox = getattr(self, 'layer_checkboxes', {}).get(layer_name)
        if checkbox is not None and not checkbox.isChecked():
            # blockSignals so we don't double-trigger toggle_layer/build_timeline
            checkbox.blockSignals(True)
            checkbox.setChecked(True)
            checkbox.setToolTip("")
            checkbox.blockSignals(False)
        if rebuild:
            self.signal_scene.build_timeline()

    # ---- Avoid ranges -----------------------------------------------------
    def _avoid_selected_range(self):
        """Add the current drag-selection to the avoid list and redraw."""
        scene = self.signal_scene
        t0 = getattr(scene, "_selection_start_time", None)
        t1 = getattr(scene, "_selection_end_time", None)
        if t0 is None or t1 is None or abs(t1 - t0) < 0.2:
            self.statusBar().showMessage(
                "Drag-select a range on the timeline first, then click Avoid.", 4000)
            return
        lo, hi = min(t0, t1), max(t0, t1)
        ranges = list(getattr(scene, "avoid_ranges", [])) + [(lo, hi)]
        try:
            from modules.segments.manual_avoid import merge_overlapping
            ranges = merge_overlapping(ranges)
        except Exception:
            pass
        scene.avoid_ranges = ranges
        scene.clear_selection()
        scene.build_timeline()
        self._persist_avoid_ranges()
        self.statusBar().showMessage(
            f"🚫 Avoiding {lo:.1f}s–{hi:.1f}s — {len(ranges)} range(s) excluded from highlights",
            5000)

    def _clear_avoid_ranges(self):
        self.signal_scene.avoid_ranges = []
        self.signal_scene.build_timeline()
        self._persist_avoid_ranges()
        self.statusBar().showMessage("Cleared all avoid ranges", 3000)

    def _persist_avoid_ranges(self):
        """Write the ranges to the shared store so consumers outside this
        process (the web UI's sidecar, a later session) can see them. The main
        window still reads the live scene directly, so in-process behaviour is
        unchanged. Never let a storage problem interrupt editing."""
        try:
            from modules.segments.manual_avoid import save_ranges
            save_ranges(self.video_path,
                        getattr(self.signal_scene, "avoid_ranges", []))
        except Exception as e:
            print(f"⚠️ could not save manual avoid ranges: {e}")

    def get_avoid_ranges(self):
        """Used by the main window to feed manual avoid ranges into the pipeline."""
        return [list(r) for r in getattr(self.signal_scene, "avoid_ranges", [])]
    
    @Slot(int)
    def on_merge_changed(self, value):
        """Handle merge threshold slider change (debounced)"""
        seconds = value / 10.0
        if seconds == 0:
            self.merge_value_label.setText("Off")
        else:
            self.merge_value_label.setText(f"{seconds:.1f}s")
        
        # Debounce: only rebuild after user stops dragging
        if not hasattr(self, '_merge_timer'):
            self._merge_timer = QTimer()
            self._merge_timer.setSingleShot(True)
            self._merge_timer.timeout.connect(self._apply_merge_threshold)
        
        self._pending_merge_value = seconds
        self._merge_timer.start(200)  # wait 200ms after last change

    def _apply_merge_threshold(self):
        """Actually apply the merge threshold after debounce"""
        if hasattr(self, 'signal_scene') and hasattr(self, '_pending_merge_value'):
            self.signal_scene.set_merge_threshold(self._pending_merge_value)
            self.refresh_action_checkboxes()   # bar counts follow the gap

    def on_wpeak_sensitivity_changed(self, value):
        """Waveform-peak sensitivity slider (0..100 %), debounced so a drag
        doesn't rebuild the timeline on every step."""
        self.wpeak_value_label.setText(f"{value}%")

        if not hasattr(self, '_wpeak_timer'):
            self._wpeak_timer = QTimer()
            self._wpeak_timer.setSingleShot(True)
            self._wpeak_timer.timeout.connect(self._apply_wpeak_sensitivity)

        self._pending_wpeak_value = value / 100.0
        self._wpeak_timer.start(200)   # wait 200ms after last change

    def _apply_wpeak_sensitivity(self):
        """Apply the waveform-peak sensitivity after debounce."""
        if hasattr(self, 'signal_scene') and hasattr(self, '_pending_wpeak_value'):
            self.signal_scene.set_waveform_peak_sensitivity(self._pending_wpeak_value)

    def on_only_highlight_actions_changed(self, state):
        """Toggle the ACTIONS row between all detections and highlight-only."""
        if hasattr(self, 'signal_scene'):
            self.signal_scene.set_show_only_highlight_actions(bool(state))
            self.refresh_action_checkboxes()   # categories and counts follow the source

    @Slot(float)
    def on_time_clicked(self, time):
        # Clicking the signal timeline hands control back to the main video
        # timeline: if an edit was playing/paused, leave edit-playback mode so
        # the next Space plays the video from here instead of resuming the edit.
        if getattr(self, '_edit_playback_active', False):
            self._leave_edit_playback()
        self._space_plays_edit = False

        self.current_time = max(0, min(self.video_duration, time))
        self.signal_scene.current_time_seconds = self.current_time
        self.signal_scene.set_current_time(self.current_time)
        if hasattr(self, 'signal_view'):
            self.signal_view.ensure_time_visible(self.current_time)
        
        if hasattr(self, 'video_player'):
            self._seek_showing(self._active_player, int(self.current_time * 1000))

        self.time_label.setText(clock(self.current_time, 3))
        self._log_audio_state("jump")

    def _jump_to_time(self, seconds):
        """A time typed into the clock: the same jump as a click on the
        timeline, and the clock follows at once, since a paused player may
        not report its new position."""
        self.on_time_clicked(float(seconds))
        self.update_time_display(int(self.current_time * 1000))

    def _pause_edit_playback(self):
        """Pause edit playback while preserving playlist state."""
        self._edit_paused = True
        self.play_edit_btn.setText("▶ Play Edit")
        self._active_player.pause()
        
        if hasattr(self, '_edit_clip_timer') and self._edit_clip_timer.isActive():
            self._edit_remaining_ms = self._edit_clip_timer.remainingTime()
            self._edit_clip_timer.stop()
        if hasattr(self, '_edit_progress_timer'):
            self._edit_progress_timer.stop()

    def _leave_edit_playback(self):
        """Exit edit-timeline playback without moving the playhead.

        Used when the user clicks the signal timeline mid-edit: control returns
        to the main video timeline (Space then plays the video from the click),
        instead of resuming the edit playlist. Unlike stop_edit_playback() this
        keeps current_time where it is; unlike _pause_edit_playback() it clears
        the edit sentinel so Space routes to toggle_video_playback()."""
        if hasattr(self, '_edit_clip_timer') and self._edit_clip_timer.isActive():
            self._edit_clip_timer.stop()
        if hasattr(self, '_edit_progress_timer') and self._edit_progress_timer.isActive():
            self._edit_progress_timer.stop()
        if hasattr(self, 'edit_scene'):
            self.edit_scene.clear_active_clip()
        self._edit_playback_active = False
        self._edit_paused = False
        self._single_clip_playing = False
        self._edit_playlist_index = 0
        self._active_player.pause()
        self.play_edit_btn.setText("▶ Play Edit")
        if hasattr(self, 'play_btn'):
            self.play_btn.setText("▶ Play")

    @Slot(float)
    def on_time_dragged(self, time):
        """Update video preview during timeline drag"""
        self.current_time = max(0, min(self.video_duration, time))
        
        # Seek the video player to show the frame
        if hasattr(self, '_active_player'):
            self._seek_showing(self._active_player, int(self.current_time * 1000))
        
        # Update playhead
        self.signal_scene.set_current_time(self.current_time)
        
        self.time_label.setText(clock(self.current_time, 3))

        # Update detection panel
        self._update_detection_panel(self.current_time)

    @Slot(float, float, float)
    def on_waveform_clicked(self, start_time, end_time, amplitude):
        """Handle waveform clicks - auto-create a clip"""
        print(f"🎵 Waveform clicked at {start_time:.2f}s, amplitude: {amplitude:.2f}")
        # Option A: Increase threshold so only very loud sections add clips
        if amplitude > 0.8:  # Much higher threshold
            # Add to edit timeline
            if hasattr(self, 'edit_scene'):
                self.edit_scene.add_clip(start_time, end_time)
                self.update_edit_duration()
                self.statusBar().showMessage(f"Added audio clip: {start_time:.1f}s to {end_time:.1f}s", 2000)
        
        # Option B: Remove auto-add entirely, just seek
        # Just seek to the clicked time without adding clip
        self.current_time = start_time
        self.signal_scene.set_current_time(start_time)
    
    @Slot(float)
    def on_add_to_edit_requested(self, time):
        """Handle request to add region to edit timeline"""
        # Find a signal region around this time
        start, end = self.find_signal_region_around(time)
        self.edit_scene.add_clip_from_selection(start, end)
        self.update_edit_duration()

        self.statusBar().showMessage(f"Added clip: {start:.1f}s to {end:.1f}s", 2000)

    @Slot(float, float)
    def on_add_clip_to_edit(self, start, end):
        """Add one precise clip from a bar's right-click menu (append to end)."""
        self.edit_scene.add_clip(float(start), float(end))
        self.update_edit_duration()
        self.statusBar().showMessage(f"Added clip: {start:.1f}s to {end:.1f}s", 2000)

    @Slot(list)
    def on_add_clips_to_edit(self, clips):
        """Add every clip in a bar's row (same query/layer) to the edit timeline."""
        added = 0
        for start, end in clips:
            self.edit_scene.add_clip(float(start), float(end))
            added += 1
        self.update_edit_duration()
        plural = "s" if added != 1 else ""
        self.statusBar().showMessage(f"Added {added} clip{plural} to edit timeline", 2500)

    def _build_overlap_notice(self):
        bar = QFrame()
        bar.setObjectName("overlapNotice")
        bar.setStyleSheet(f"""
            QFrame#overlapNotice {{
                background-color: {THEME.surface};
                border: 1px solid {THEME.warning};
                border-radius: {THEME.radius}px;
            }}
            QFrame#overlapNotice QLabel {{ color: {THEME.warning}; border: none; }}
        """)
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 4, 6, 4)
        row.setSpacing(6)
        self._overlap_label = QLabel()
        row.addWidget(self._overlap_label, 1)
        self._overlap_merge_btn = QPushButton("Merge")
        self._overlap_merge_btn.setToolTip(
            "Make each run of overlapping clips one clip covering all of it")
        self._overlap_merge_btn.clicked.connect(lambda: self.edit_scene.merge_new_overlaps())
        self._overlap_trim_btn = QPushButton("Trim new clip")
        self._overlap_trim_btn.setToolTip(
            "Cut the new clip down to footage no other clip already has")
        self._overlap_trim_btn.clicked.connect(lambda: self.edit_scene.trim_new_overlaps())
        keep_btn = QPushButton("Keep both")
        keep_btn.setToolTip("Leave them as they are, e.g. for a replay")
        keep_btn.clicked.connect(lambda: self.edit_scene.keep_new_overlaps())
        for b in (self._overlap_merge_btn, self._overlap_trim_btn, keep_btn):
            row.addWidget(b)
        bar.hide()
        return bar

    @Slot(list)
    def _on_overlaps_found(self, pairs):
        """Show or hide the overlap notice for clips that were just added."""
        if not pairs:
            self.overlap_notice.hide()
            return
        total = sum(s for _i, _j, s in pairs)
        if len(pairs) == 1:
            i, j, s = pairs[0]
            text = (f"Clip {j + 1} overlaps Clip {i + 1} by {s:.1f}s "
                    f"— that footage plays twice.")
            self._overlap_merge_btn.setText("Merge")
            self._overlap_trim_btn.setText("Trim new clip")
        else:
            text = (f"{len(pairs)} overlaps — {total:.1f}s of footage "
                    f"plays twice.")
            self._overlap_merge_btn.setText("Merge all")
            self._overlap_trim_btn.setText("Trim new clips")
        self._overlap_label.setText(text)
        self.overlap_notice.show()

    def undo_edit(self):
        """Ctrl+Z: put the edit timeline back as it was before the last change."""
        self._step_edit_history(self.edit_scene.undo, "Nothing to undo")

    def redo_edit(self):
        """Ctrl+Shift+Z / Ctrl+Y."""
        self._step_edit_history(self.edit_scene.redo, "Nothing to redo")

    def _step_edit_history(self, step, nothing):
        # Edit playback holds clip indices; after the list changes under it
        # they point at other clips. Leave it, as clicking the source does.
        if getattr(self, '_edit_playback_active', False):
            self._leave_edit_playback()
        if not step():
            self.statusBar().showMessage(nothing, 2000)

    @Slot(str)
    def _on_edit_clips_changed(self, message):
        self.update_edit_duration()
        self.statusBar().showMessage(message, 3000)

    @Slot(int, float)
    def on_edit_clip_clicked(self, clip_index, time):
        """A clip on the edit timeline was clicked at source time `time`."""
        self.on_edit_time_clicked(time, clip_index)

    def on_edit_time_clicked(self, time, clip_index=None):
        """Handle click on edit timeline — seek to source time.

        `clip_index` is the clip that was clicked. Without it the clip is
        looked up by time, which is ambiguous when clips overlap in the
        source: the first match wins, not the one under the cursor."""
        self.current_time = max(0, min(self.video_duration, time))

        # Update signal timeline playhead
        self.signal_scene.current_time_seconds = self.current_time
        self.signal_scene.set_current_time(self.current_time)
        if hasattr(self, 'signal_view'):
            self.signal_view.ensure_time_visible(self.current_time)

        # Seek video player
        if hasattr(self, 'video_player'):
            self._seek_showing(self._active_player, int(self.current_time * 1000))

        # Edit-playback state (use the real sentinel, not the never-set _edit_playlist)
        edit_active = getattr(self, '_edit_playback_active', False)
        is_playing  = edit_active and not getattr(self, '_edit_paused', False)

        # The clicked clip, else the first clip containing the clicked time
        found = -1
        clips = self.edit_scene.clips
        if clip_index is not None and 0 <= clip_index < len(clips):
            found = clip_index
        else:
            for i, (start, end) in enumerate(clips):
                if start <= self.current_time <= end:
                    found = i
                    break

        if found >= 0:
            start, end = self.edit_scene.clips[found]
            self.edit_scene.set_active_clip(found)

            # Clicking a clip in the EDIT timeline is deliberate repositioning of
            # edit playback, so remember it as the resume point (unlike signal-
            # timeline clicks, which hand control back to the source video).
            # The index too: with overlapping clips the time alone names the
            # first clip containing it, not the one that was clicked.
            self._edit_resume_pos = self.current_time
            self._edit_resume_index = found
            self._space_plays_edit = True

            if is_playing:
                # Reroute the live playback so this clip plays through to its
                # end, then continues with the next clip in the timeline.
                self._reroute_edit_playback_to(found, self.current_time)
            else:
                # Static progress while not playing
                progress = (self.current_time - start) / (end - start) if end > start else 0
                self.edit_scene.set_active_progress(progress)

                # If edit playback is paused, also fix the resume state so the
                # next "play" continues from this clip, not from where we paused.
                if edit_active:
                    self._edit_playlist_index = found + 1
                    self._edit_remaining_ms = int(max(0.0, end - self.current_time) * 1000)
        else:
            self.edit_scene.clear_active_clip()

        self.time_label.setText(clock(self.current_time, 3))

    def _reroute_edit_playback_to(self, clip_index: int, current_pos: float):
        """
        Reroute active edit playback to play clips[clip_index] from current_pos
        through to its end, then continue with the next clip in the timeline.

        Stops the stale clip-end and progress timers from the previously playing
        clip and restarts them sized to the remaining duration of the clicked
        clip. Without this, the stale timer fires later and jumps playback to
        whatever its outdated _edit_playlist_index points at — which is the
        "plays clip 1 then jumps to clip 6" bug.
        """
        clips = self.edit_scene.get_clip_times()
        if not (0 <= clip_index < len(clips)):
            return

        start, end   = clips[clip_index]
        remaining_ms = max(0, int((end - current_pos) * 1000))

        # Kill stale timers from the previously playing clip
        if hasattr(self, '_edit_clip_timer') and self._edit_clip_timer.isActive():
            self._edit_clip_timer.stop()
        if hasattr(self, '_edit_progress_timer') and self._edit_progress_timer.isActive():
            self._edit_progress_timer.stop()

        # Next clip to play after this one ends
        self._edit_playlist_index = clip_index + 1

        # Should still be in PlayingState, but make sure
        if self._active_player.playbackState() != QMediaPlayer.PlayingState:
            self._active_player.play()

        # Restart progress timer (~30 fps)
        self._edit_progress_timer = QTimer()
        self._edit_progress_timer.timeout.connect(self._update_edit_progress)
        self._edit_progress_timer.start(33)

        # Restart clip-end timer with REMAINING time of the clicked clip
        self._edit_clip_timer = QTimer()
        self._edit_clip_timer.setSingleShot(True)
        self._edit_clip_timer.timeout.connect(self._play_next_edit_clip)
        self._edit_clip_timer.start(remaining_ms)

    @Slot(float, float)
    def on_clip_double_clicked(self, start_time, end_time):
        self.current_time = start_time
        self.signal_scene.set_current_time(start_time)
        self.time_label.setText(f"Clip: {clock(start_time)}")
        
        self._single_clip_playing = True
        self.play_video_clip(start_time, end_time)
        
        self.play_edit_btn.setText("⏸ Pause")
        self.clip_timer.timeout.connect(self._on_single_clip_finished)

    def _on_single_clip_finished(self):
        """Clean up after a single-clip (double-click) playback ends."""
        self._single_clip_playing = False
        self.play_edit_btn.setText("▶ Play Edit")

    @Slot(float, float)
    def on_clip_added(self, start_time: float, end_time: float):
        """Handle when a clip is added to edit timeline"""
        self.update_edit_duration()
        self.statusBar().showMessage(
            f"✅  Added clip  {start_time:.2f}s → {end_time:.2f}s  "
            f"({end_time - start_time:.2f}s)",
            3000
        )
        # Flash the newly added clip
        items = self.edit_scene.clip_items
        if items:
            last = items[-1]
            original_pen = last.pen()
            last.setPen(QPen(QColor(47, 129, 247), 3))
            QTimer.singleShot(400, lambda: self._safe_restore_pen(last, original_pen))

    def _safe_restore_pen(self, item, pen):
        """Restore a clip item's pen safely (item may have been deleted)."""
        try:
            item.setPen(pen)
        except RuntimeError:
            pass
    
    @Slot(int)
    def on_clip_removed(self, index):
        """Handle when a clip is removed from edit timeline"""
        # Add to pending removals
        self.pending_clip_removals.append(index)
        
        # Start or restart the timer
        self.removal_timer.start(100)  # 100ms delay

    def toggle_cut_mode(self, active: bool):
        """
        Enable or disable cut mode on the edit timeline.

        While cut mode is active:
          - The edit view shows a CrossCursor
          - Left-clicking a clip cuts it at the click position
          - A red dashed line follows the mouse on clips
          - The C key cuts at the current hover position
        """
        if not hasattr(self, 'edit_scene'):
            return

        self.edit_scene.cut_mode = active

        if active:
            self.edit_view.setCursor(QCursor(Qt.CrossCursor))
            self.statusBar().showMessage(
                "✂️  Cut Mode ON — left-click a clip to cut it  |  C key = cut at cursor  |  right-click for trim menu",
                0  # 0 = stays until next message
            )
        else:
            self.edit_view.setCursor(QCursor(Qt.ArrowCursor))
            # Make sure no stale indicator line remains
            self.edit_scene._hide_cut_indicator()
            self.statusBar().showMessage("Cut Mode OFF", 3000)

    @Slot(float)
    def on_clip_cut(self, cut_time: float):
        """
        Called after a successful cut.  Updates duration display and
        shows a status bar message with the cut timestamp.
        """
        self.update_edit_duration()

        self.statusBar().showMessage(
            f"✂️  Cut at {clock(cut_time, 2)}  —  "
            f"{len(self.edit_scene.clips)} clips in timeline",
            4000
        )

    @Slot(int)
    def on_clip_trimmed(self, clip_index: int):
        """
        Called after a trim operation.  Updates duration display and
        shows a brief status bar message.
        """
        self.update_edit_duration()

        if 0 <= clip_index < len(self.edit_scene.clips):
            start, end = self.edit_scene.clips[clip_index]
            duration = end - start
            self.statusBar().showMessage(
                f"Trimmed clip {clip_index + 1}  →  {start:.2f}s – {end:.2f}s  ({duration:.1f}s)",
                3000
            )
        else:
            self.statusBar().showMessage("Clip trimmed", 2000)

    def process_pending_removals(self):
        """Process multiple clip removals at once"""
        if not self.pending_clip_removals:
            return
        
        # Update duration
        self.update_edit_duration()
        
        # Show status message
        count = len(self.pending_clip_removals)
        if count == 1:
            self.statusBar().showMessage(f"Removed clip {self.pending_clip_removals[0] + 1}", 2000)
        else:
            self.statusBar().showMessage(f"Removed {count} clips", 2000)
        
        # Clear pending removals
        self.pending_clip_removals.clear()

    @Slot()
    def on_add_clip_clicked(self):
        """Add a clip at current time"""
        if hasattr(self, 'current_time') and self.current_time >= 0:
            self.edit_scene.add_clip_from_selection(self.current_time)
            self.update_edit_duration()
            self.statusBar().showMessage(f"Added clip at {self.current_time:.1f}s", 2000)
        else:
            self.statusBar().showMessage("⚠️ Select a time first", 2000)
    
    @Slot()
    def on_remove_clips_clicked(self):
        """Remove selected clips (button click handler)"""
        if hasattr(self, 'edit_scene'):
            self.edit_scene.remove_selected_clips()
            self.update_edit_duration()
            self.statusBar().showMessage("Removed selected clips", 2000)
    
    @Slot()
    def on_export_clicked(self):
        """Export every clip on the edit timeline."""
        if len(self.edit_scene.clips) == 0:
            QMessageBox.warning(self, "No Clips", "Add some clips to the edit timeline first!")
            return

        try:
            source, spans, summary = prepare_export(
                self.video_path,
                self.edit_scene.clips,
                getattr(self, "cache_data", None),
                self.edit_scene.get_total_duration(),
            )
        except Exception as e:
            QMessageBox.critical(self, "Export Failed",
                                 f"Failed to export timeline:\n{str(e)}")
            return

        formats = TimelineExporter.get_export_formats()

        dialog = QDialog(self)
        dialog.setWindowTitle("Export Timeline")
        dialog.resize(440, 280)

        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Select export format:"))

        format_combo = QComboBox()
        for name, _pattern in formats:
            format_combo.addItem(name)
        layout.addWidget(format_combo)

        layout.addWidget(QLabel("Sequence start:"))
        start_combo = QComboBox()
        start_combo.addItem("Start at 00:00:00:00", RECORD_START_ZERO)
        start_combo.addItem("Start at 01:00:00:00", RECORD_START_HOUR)
        start_combo.setItemData(
            1, "Matches a new Resolve timeline.", Qt.ItemDataRole.ToolTipRole)
        start_combo.setCurrentIndex(0)

        def _sync_start_tooltip():
            tip = start_combo.itemData(
                start_combo.currentIndex(), Qt.ItemDataRole.ToolTipRole)
            start_combo.setToolTip(tip or "")

        start_combo.currentIndexChanged.connect(lambda _index: _sync_start_tooltip())
        _sync_start_tooltip()
        layout.addWidget(start_combo)

        def _on_format_changed():
            # The format's own name, not the combo's text, which is
            # translated in other UI languages.
            name = formats[max(0, format_combo.currentIndex())][0]
            if has_record_start(name):
                start_combo.setEnabled(True)
            else:
                start_combo.setCurrentIndex(0)
                start_combo.setEnabled(False)

        format_combo.currentIndexChanged.connect(lambda _index: _on_format_changed())
        _on_format_changed()

        info = QLabel(summary)
        info.setWordWrap(True)
        info.setStyleSheet("color: #a0ffa0; padding: 8px; background: #1a2a1a; border-radius: 4px;")
        layout.addWidget(info)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec() != QDialog.Accepted:
            return

        format_name, format_pattern = formats[format_combo.currentIndex()]
        if format_name == CAPCUT_FORMAT:
            self._export_capcut_project(source)
            return
        try:
            default_path, filter_str = default_export_path(
                self.video_path, format_pattern)
        except ExportError as e:
            QMessageBox.warning(self, "Export", str(e))
            return

        from PySide6.QtWidgets import QFileDialog

        file_path, _selected = QFileDialog.getSaveFileName(
            self, "Save Timeline", default_path, filter_str
        )
        if not file_path:
            return

        record_start = record_start_for_format(
            format_name, start_combo.currentData())
        clips = self.edit_scene.clips
        try:
            if format_name.startswith("EDL"):
                result = TimelineExporter.to_edl(
                    clips, self.video_path, file_path,
                    source=source, record_start=record_start, spans=spans)
                msg = f"EDL exported to: {os.path.basename(result)}"
            elif format_name.startswith("FCPXML"):
                result = TimelineExporter.to_fcp_xml(
                    clips, self.video_path, file_path,
                    source=source, record_start=record_start, spans=spans)
                msg = f"FCPXML exported to: {os.path.basename(result)}"
            elif format_name.startswith("CSV"):
                result = TimelineExporter.to_csv(
                    clips, self.video_path, file_path,
                    source=source, record_start=record_start, spans=spans)
                msg = f"CSV exported to: {os.path.basename(result)}"
            else:
                raise ExportError(f"unknown export format {format_name!r}")

            QMessageBox.information(
                self, "Export Successful",
                f"✅ Timeline exported successfully!\n\n{msg}"
                f"{skipped_note(result.skipped)}")

            reply = QMessageBox.question(self, "Open Folder",
                                         "Open containing folder?",
                                         QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                import subprocess
                folder = os.path.dirname(file_path)
                if sys.platform == 'win32':
                    os.startfile(folder)
                elif sys.platform == 'darwin':
                    subprocess.run(['open', folder])
                else:
                    subprocess.run(['xdg-open', folder])

        except Exception as e:
            QMessageBox.critical(self, "Export Failed",
                                 f"Failed to export timeline:\n{str(e)}")

    def _export_capcut_project(self, source):
        """Write the edit timeline as a project straight into CapCut's or
        Jianying's own project list. No app installed: ask for a folder."""
        from PySide6.QtWidgets import QFileDialog, QInputDialog
        from video_ai_editor.capcut_draft import CAPCUT, app_label, installed_drafts_roots

        installed = installed_drafts_roots()
        if len(installed) > 1:
            labels = [app_label(app) for app, _root in installed]
            choice, ok = QInputDialog.getItem(
                self, "Export Timeline", "Open the project in:", labels, 0, False)
            if not ok:
                return
            app, root = installed[labels.index(choice)]
        elif installed:
            app, root = installed[0]
        else:
            app = CAPCUT
            root = QFileDialog.getExistingDirectory(
                self, "Choose a folder for the CapCut project",
                os.path.dirname(os.path.abspath(self.video_path)))
            if not root:
                return

        try:
            result = TimelineExporter.to_capcut(
                self.edit_scene.clips, self.video_path, root,
                source=source, app=app)
        except Exception as e:
            QMessageBox.critical(self, "Export Failed",
                                 f"Failed to export timeline:\n{str(e)}")
            return

        name = os.path.basename(result.path)
        if installed:
            label = app_label(app)
            msg = (f"Project “{name}” is in {label}'s project list.\n"
                   f"Open {label} to keep editing.")
        else:
            msg = (f"Project folder written: {result.path}\n"
                   f"CapCut was not found. Copy this folder into its projects folder.")
        QMessageBox.information(
            self, "Export Successful",
            f"✅ Timeline exported successfully!\n\n{msg}"
            f"{skipped_note(result.skipped)}")

    def update_edit_duration(self):
        """Update edit duration display"""
        total_duration = self.edit_scene.get_total_duration()
        self.edit_duration_label.setText(f"Edit duration: {total_duration:.1f}s")
        self._update_status()
    
    def find_signal_region_around(self, time):
        """Find meaningful region around clicked time, respecting filters"""
        start = max(0, time - 3)
        end = min(self.video_duration, time + 3)
        
        # Try to find a region with visible actions/objects
        visible_actions = self.signal_scene.get_filtered_actions()
        visible_objects = self.signal_scene.get_filtered_objects()
        
        # If we have filters active, try to find a region that contains them
        if visible_actions or visible_objects:
            # Look for action/object occurrences near this time
            best_start, best_end = start, end
            
            # Check for actions
            for action in self.cache_data.get('actions', []):
                action_name = action.get('action_name') or action.get('action') or 'Unknown'
                action_name = action_name.strip().title()
                timestamp = action.get('timestamp', 0)
                
                if action_name in visible_actions and abs(timestamp - time) < 5:
                    # Expand region to include this action
                    best_start = min(best_start, max(0, timestamp - 2))
                    best_end = max(best_end, min(self.video_duration, timestamp + 2))
            
            # Check for objects
            for obj_data in self.cache_data.get('objects', []):
                timestamp = obj_data.get('timestamp', 0)
                for obj_name in obj_data.get('objects', []):
                    if isinstance(obj_name, str):
                        obj_name = obj_name.strip().title()
                        if obj_name in visible_objects and abs(timestamp - time) < 5:
                            # Expand region to include this object
                            best_start = min(best_start, max(0, timestamp - 2))
                            best_end = max(best_end, min(self.video_duration, timestamp + 2))
            
            return best_start, best_end
        
        return start, end
    
    def open_filter_dialog(self):
        """Open the filter dialog"""
        if not hasattr(self, 'filter_dialog'):
            self.filter_dialog = FilterDialog(self.signal_scene, self)
            self.filter_dialog.finished.connect(self.on_filter_dialog_closed)
        
        self.filter_dialog.show()
        self.filter_dialog.raise_()
        self.filter_dialog.activateWindow()
    
    def on_filter_dialog_closed(self):
        """Update filter summary when dialog closes"""
        self.update_filter_summary()
        # The dialog's Events and Objects tabs write the same scene state as
        # the Layers panel's nested checkboxes, so re-read both or they
        # disagree — which is how a class hidden in one place comes back
        # ticked in the other.
        self.refresh_event_checkboxes()
        self.refresh_action_checkboxes()
        self.refresh_object_checkboxes()
        self.refresh_expression_checkboxes()
    
    def show_all_filters(self):
        """Show all actions, objects and composed events, full confidence range"""
        if hasattr(self, 'signal_scene'):
            self.signal_scene.set_all_actions_visible(True)
            self.signal_scene.set_all_objects_visible(True)
            self.signal_scene.set_all_events_visible(True)
            self.signal_scene.set_action_confidence_filter(0.0, 1.0)
            self.signal_scene.set_object_confidence_filter(0.0, 1.0)
            self.update_filter_summary()
    
    def hide_all_filters(self):
        """Hide all actions, objects and composed events"""
        if hasattr(self, 'signal_scene'):
            self.signal_scene.set_all_actions_visible(False)
            self.signal_scene.set_all_objects_visible(False)
            self.signal_scene.set_all_events_visible(False)
            self.update_filter_summary()
    
    def update_filter_summary(self):
        """Update the filter summary display"""
        if hasattr(self, 'signal_scene'):
            visible_actions = self.signal_scene.get_filtered_actions()
            visible_objects = self.signal_scene.get_filtered_objects()
            
            total_actions = len(self.signal_scene.action_types)
            total_objects = len(self.signal_scene.object_classes)
            
            action_text = f"{len(visible_actions)}/{total_actions} actions"
            object_text = f"{len(visible_objects)}/{total_objects} objects"

            parts = [action_text, object_text]
            # Only mentioned when the video actually has composed events, so the
            # summary doesn't read "0/0 events" for everyone who never used rules.
            events = getattr(self.signal_scene, 'visible_events', {})
            if events:
                shown = sum(1 for v in events.values() if v)
                parts.append(f"{shown}/{len(events)} events")

            self.filter_summary.setText("Showing: " + ", ".join(parts))
            
            # Show which specific filters are active
            if len(visible_actions) < total_actions or len(visible_objects) < total_objects:
                filter_details = []
                if len(visible_actions) < total_actions:
                    if len(visible_actions) <= 3:
                        filter_details.append(f"Actions: {', '.join(visible_actions)}")
                    else:
                        filter_details.append(f"Actions: {len(visible_actions)} shown")
                
                if len(visible_objects) < total_objects:
                    if len(visible_objects) <= 3:
                        filter_details.append(f"Objects: {', '.join(visible_objects)}")
                    else:
                        filter_details.append(f"Objects: {len(visible_objects)} shown")
                
                self.current_filters_label.setText(" | ".join(filter_details))
            else:
                self.current_filters_label.setText("No filters applied")
    
    @Slot(dict)
    def on_filter_changed(self, filters):
        """Handle filter changes from the scene"""
        self.update_filter_summary()
    
    def _edit_resume_target(self, clips):
        """Where 'Play Edit' should resume from.

        Uses _edit_resume_pos — the point where edit playback last stopped,
        tracked independently of the main playhead so playing the source
        timeline in between does NOT move it. When there's no stored position
        (never played, finished, or Stopped) it starts at the first clip.

        - Position inside a clip  → resume that clip mid-way
        - Position before a clip  → start that clip from its beginning
        - Position past all clips → wrap back to the first clip

        Returns (start_index, start_pos_in_source_seconds).
        """
        t = getattr(self, '_edit_resume_pos', None)
        if t is None:
            return 0, clips[0][0]
        # The clip it was in, when that still holds it: overlapping clips can
        # both contain t, and the first match is not necessarily the one.
        i = getattr(self, '_edit_resume_index', None)
        if i is not None and 0 <= i < len(clips) and clips[i][0] <= t < clips[i][1]:
            return i, t
        for i, (start, end) in enumerate(clips):
            if start <= t < end:
                return i, t
            if t < start:
                return i, start
        return 0, clips[0][0]

    def play_edit_timeline(self):
        """Play all clips in the edit timeline sequentially.

        Resumes from where edit playback last stopped (see _edit_resume_target)
        instead of always restarting at clip 0 — so playing the source timeline
        in between doesn't lose your place. Use Stop (⏹) to reset to the start.
        """
        clips = self.edit_scene.get_clip_times()
        if not clips:
            self.statusBar().showMessage("⚠️ No clips in edit timeline", 2000)
            return

        start_index, start_pos = self._edit_resume_target(clips)

        self._edit_paused = False
        self._edit_playback_active = True   # sentinel instead of snapshot
        self._edit_playlist_index = start_index
        self._edit_start_pos = start_pos    # consumed by the first _play_next_edit_clip
        self.play_edit_btn.setText("⏸ Pause")
        remaining = len(clips) - start_index
        self.statusBar().showMessage(f"▶ Playing edit timeline: {remaining} clip(s)", 3000)
        self._play_next_edit_clip()

    def toggle_edit_playback(self):
        """Toggle play/pause for edit timeline"""
        # Case: a single clip is mid-playback from a double-click.
        # Use the flag instead of player state (which may lag behind).
        self._space_plays_edit = True
        if getattr(self, '_single_clip_playing', False):
            self._single_clip_playing = False
            self._active_player.pause()
            if hasattr(self, 'clip_timer') and self.clip_timer.isActive():
                self.clip_timer.stop()
            self.play_edit_btn.setText("▶ Play Edit")
            return

        if not getattr(self, '_edit_playback_active', False):
            # Nothing playing — start fresh
            self.play_edit_timeline()
            return

        if getattr(self, '_edit_paused', False):
            # Resume — restore video player to edit playhead position
            idx = self._edit_playlist_index - 1  # current clip
            clips = self.edit_scene.get_clip_times()
            
            if 0 <= idx < len(clips):
                start, end = clips[idx]
                
                # Where was the edit playhead when we paused?
                if hasattr(self, '_edit_remaining_ms') and self._edit_remaining_ms > 0:
                    edit_pos = end - (self._edit_remaining_ms / 1000.0)
                else:
                    edit_pos = start
                
                # Snap video player back to edit position (in case timeline was clicked)
                self._active_player.setPosition(int(edit_pos * 1000))
                self.current_time = edit_pos
                self.signal_scene.set_current_time(edit_pos)
            
            self._edit_paused = False
            self.play_edit_btn.setText("⏸ Pause")
            self._active_player.play()
            
            # Restart progress timer
            if hasattr(self, '_edit_progress_timer'):
                self._edit_progress_timer.start(33)
            
            # Restart clip end timer with remaining time
            if hasattr(self, '_edit_remaining_ms') and self._edit_remaining_ms > 0:
                if hasattr(self, '_edit_clip_timer'):
                    self._edit_clip_timer.start(self._edit_remaining_ms)
            
            self.statusBar().showMessage("▶ Resumed", 2000)
        else:
            # Pause
            self._edit_paused = True
            self.play_edit_btn.setText("▶ Play Edit")
            self._active_player.pause()
            
            # Stop timers but remember remaining time
            if hasattr(self, '_edit_clip_timer') and self._edit_clip_timer.isActive():
                self._edit_remaining_ms = self._edit_clip_timer.remainingTime()
                self._edit_clip_timer.stop()
            
            if hasattr(self, '_edit_progress_timer'):
                self._edit_progress_timer.stop()
            
            self.statusBar().showMessage("⏸ Paused", 2000)

    def _play_next_edit_clip(self):
        """Play the next clip in the edit playlist"""
        clips = self.edit_scene.get_clip_times()
        
        if not clips or self._edit_playlist_index >= len(clips):
            self.statusBar().showMessage("✅ Edit timeline playback complete", 3000)
            self._active_player.pause()
            self.edit_scene.clear_active_clip()
            self._edit_playback_active = False
            self._edit_playlist_index = 0
            self._edit_paused = False
            self._edit_resume_pos = None   # finished → next Play Edit starts over
            self._edit_resume_index = None
            self.play_edit_btn.setText("▶ Play Edit")
            if hasattr(self, '_edit_progress_timer'):
                self._edit_progress_timer.stop()
            return

        start, end = clips[self._edit_playlist_index]

        # Honor a one-shot resume position for the first clip of this run, so
        # Play Edit can start mid-clip from the playhead. Cleared immediately so
        # subsequent clips play in full.
        resume_pos = getattr(self, '_edit_start_pos', None)
        self._edit_start_pos = None
        play_pos = resume_pos if (resume_pos is not None and start <= resume_pos < end) else start

        duration = end - play_pos
        self._edit_playlist_index += 1

        clip_num = self._edit_playlist_index
        total = len(clips)
        self.statusBar().showMessage(
            f"▶ Clip {clip_num}/{total}: {start:.1f}s - {end:.1f}s",
            int(duration * 1000)
        )

        # Seek and play
        self.current_time = play_pos
        self.signal_scene.set_current_time(play_pos)
        if hasattr(self, 'signal_view'):
            self.signal_view.ensure_time_visible(play_pos, during_playback=True)

        self._active_player.setPosition(int(play_pos * 1000))
        self._active_player.play()

        # Highlight active clip in edit timeline
        self.edit_scene.set_active_clip(self._edit_playlist_index - 1)
        self._follow_edit_playhead()

        # Progress update timer (~30fps)
        if hasattr(self, '_edit_progress_timer'):
            self._edit_progress_timer.stop()
            self._edit_progress_timer.deleteLater()
        self._edit_progress_timer = QTimer()
        self._edit_progress_timer.timeout.connect(self._update_edit_progress)
        self._edit_progress_timer.start(33)

        # Timer to stop at clip end and play next
        if hasattr(self, '_edit_clip_timer'):
            self._edit_clip_timer.stop()
        self._edit_clip_timer = QTimer()
        self._edit_clip_timer.setSingleShot(True)
        self._edit_clip_timer.timeout.connect(self._play_next_edit_clip)
        self._edit_clip_timer.start(int(duration * 1000))

    def _follow_edit_playhead(self):
        """Auto-scroll the edit timeline to keep the active clip's playhead visible.

        Honors the same "Follow Playhead" toggle used for the source timeline
        (on by default), so Play Edit follows the playhead without extra setup.
        """
        if not hasattr(self, 'edit_view') or not hasattr(self, 'edit_scene'):
            return
        # Single toggle drives both timelines; skip if the user turned it off.
        if hasattr(self, 'signal_view') and not getattr(self.signal_view, 'follow_playhead', True):
            return

        x = self.edit_scene.active_playhead_x()
        if x is None:
            return

        view = self.edit_view
        vp = view.viewport().rect()
        left = view.mapToScene(vp.topLeft()).x()
        right = view.mapToScene(vp.topRight()).x()
        width = right - left
        if width <= 0:
            return

        rel = (x - left) / width
        # Inside comfort zone → leave the scroll position alone
        if 0.10 <= rel <= 0.85:
            return

        # Keep the playhead ~35% from the left, matching the source timeline
        center_y = view.mapToScene(vp.center()).y()
        view.centerOn(x + width * 0.15, center_y)

    def _update_edit_progress(self):
        """Update progress line in active edit clip"""
        if not getattr(self, '_edit_playback_active', False):
            return
        
        idx = self._edit_playlist_index - 1
        clips = self.edit_scene.get_clip_times()
        
        if idx < 0 or idx >= len(clips):
            return
        
        start, end = clips[idx]
        duration = end - start
        if duration <= 0:
            return
        
        current = self._active_player.position() / 1000.0
        
        # Ignore updates until player has actually seeked to the clip
        if current < start - 0.5 or current > end + 0.5:
            return
        
        progress = max(0.0, min(1.0, (current - start) / duration))
        self.edit_scene.set_active_progress(progress)
        self._follow_edit_playhead()

        # Remember how far edit playback got, so a later Play Edit resumes here
        # even if the main playhead was moved (e.g. by playing the source
        # timeline) in between. Independent of self.current_time by design.
        self._edit_resume_pos = current
        self._edit_resume_index = idx

    def stop_edit_playback(self):
        """Stop edit timeline playback"""
        if hasattr(self, '_edit_clip_timer'):
            self._edit_clip_timer.stop()
        if hasattr(self, '_edit_progress_timer'):
            self._edit_progress_timer.stop()
        self.edit_scene.clear_active_clip()
        self._edit_playlist_index = 0
        self._edit_paused = False
        # Stopped is not playing. Leaving the sentinel set made a later click
        # on an edit clip "reroute the live playback" -- start playing it.
        self._edit_playback_active = False
        self._single_clip_playing = False
        self._edit_resume_pos = None   # Stop resets edit playback to the start
        self._edit_resume_index = None
        self.play_edit_btn.setText("▶ Play Edit")
        self._active_player.pause()

        # Reset to beginning
        self.current_time = 0
        self._active_player.setPosition(0)
        self.signal_scene.set_current_time(0)
        if hasattr(self, 'signal_view'):
            self.signal_view.ensure_time_visible(0)
        self.time_label.setText("00:00.000")
        
        self.statusBar().showMessage("⏹ Edit playback stopped", 2000)

    def play_video_clip(self, start_time, end_time):
        """Play a specific clip in the preview"""
        duration = end_time - start_time
        self.statusBar().showMessage(
            f"Playing clip: {start_time:.1f}s for {duration:.1f}s", 3000
        )

        player = self._active_player          # whichever is currently visible
        player.setPosition(int(start_time * 1000))
        player.play()

        # Immediate UI update — the playbackStateChanged signal will agree
        # a moment later, but this avoids the brief mismatch.
        self.play_btn.setText("⏸ Pause")

        # Stop at clip end on the SAME player
        if hasattr(self, 'clip_timer'):
            self.clip_timer.stop()
        self.clip_timer = QTimer()
        self.clip_timer.setSingleShot(True)
        self.clip_timer.timeout.connect(player.pause)   # signal will flip button back to ▶
        self.clip_timer.start(int(duration * 1000))

    @Slot()
    def on_render_highlight_clicked(self):
        """Render edit timeline clips into a single highlight video"""
        clips = self.edit_scene.get_clip_times()
        if not clips:
            QMessageBox.warning(self, "No Clips", "Add some clips to the edit timeline first!")
            return

        from PySide6.QtWidgets import QFileDialog

        default_name = os.path.splitext(os.path.basename(self.video_path))[0] + "_highlight.mp4"
        default_path = os.path.join(os.path.dirname(self.video_path), default_name)

        output_path, _ = QFileDialog.getSaveFileName(
            self, "Save Highlight Video", default_path, "MP4 files (*.mp4);;All files (*.*)"
        )
        if not output_path:
            return

        self.statusBar().showMessage("🎬 Rendering highlight video…")
        self.render_highlight_btn.setEnabled(False)
        self.render_highlight_btn.setText("⏳ Rendering… 0%")

        # Store for the callback. Read the combo on the main thread; the worker
        # thread must not touch Qt widgets.
        self._render_output_path = output_path
        self._render_clips = clips
        self._render_mode = self.render_mode_combo.currentData() or "auto"

        import threading

        def render():
            from modules.system.app_paths import ffmpeg_exe
            import tempfile

            def _parse_ffmpeg_time(ts):
                # ffmpeg -progress emits out_time=HH:MM:SS.microseconds
                try:
                    h, m, s = ts.split(":")
                    return int(h) * 3600 + int(m) * 60 + float(s)
                except Exception:
                    return None

            total_dur = sum(e - s for s, e in clips) or 0.0

            inputs = []
            filter_parts = []
            for i, (start, end) in enumerate(clips):
                duration = end - start
                inputs.extend(["-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
                               "-i", self.video_path])
                filter_parts.append(f"[{i}:v][{i}:a]")
            n = len(clips)
            # Normalize to 8-bit yuv420p after concat: VR sources are often
            # 10-bit HEVC, which several encoders (and 8-bit libx264 builds)
            # reject with "pixel format unsupported".
            filter_str = ("".join(filter_parts) +
                          f"concat=n={n}:v=1:a=1[cv][outa];[cv]format=yuv420p[outv]")

            # Prefer a GPU encoder (huge win at VR resolutions); try each
            # available one in turn and fall through to CPU libx264 last.
            attempts = self._encoder_chain()

            last_err = "Unknown error"
            for enc, vargs in attempts:
                cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-nostats",
                       "-progress", "pipe:1"] + inputs + [
                       "-filter_complex", filter_str,
                       "-map", "[outv]", "-map", "[outa]"] + vargs + [
                       "-c:a", "aac", "-b:a", "192k",
                       output_path]
                try:
                    self.render_progress.emit(0)
                    with tempfile.TemporaryFile(mode="w+", encoding="utf-8",
                                                errors="replace") as errf:
                        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                                stderr=errf, text=True)
                        for line in proc.stdout:
                            line = line.strip()
                            if line.startswith("out_time="):
                                secs = _parse_ffmpeg_time(line.split("=", 1)[1])
                                if total_dur > 0 and secs is not None:
                                    pct = int(min(99, max(0, secs / total_dur * 100)))
                                    self.render_progress.emit(pct)
                            elif line == "progress=end":
                                self.render_progress.emit(100)
                        proc.wait()

                        if proc.returncode == 0 and os.path.exists(output_path):
                            size_mb = os.path.getsize(output_path) / (1024 * 1024)
                            msg = (f"✅ Highlight video rendered!\n\n"
                                   f"File: {os.path.basename(output_path)}\n"
                                   f"Clips: {len(clips)}\n"
                                   f"Duration: {total_dur:.1f}s\n"
                                   f"Size: {size_mb:.1f} MB\n"
                                   f"Encoder: {enc}")
                            self.render_finished.emit(True, msg)
                            return

                        errf.seek(0)
                        last_err = (errf.read() or "").strip()[-2000:] or "Unknown error"
                        print(f"⚠️ Render with {enc} failed (rc={proc.returncode}); "
                              + ("falling back to next encoder…"
                                 if (enc, vargs) != attempts[-1] else "no fallback left"))
                        print("   cmd: " + " ".join(str(c) for c in cmd))
                        print("   ffmpeg stderr tail:\n" + last_err[-1200:])
                except Exception as e:
                    last_err = str(e)

            self.render_finished.emit(False, f"FFmpeg error:\n{last_err}")

        threading.Thread(target=render, daemon=True).start()

    def _load_render_mode_default(self):
        """Default video-output mode, read from the shared config.yaml
        (highlights.render_mode) so the timeline viewer agrees with the main
        GUI's Advanced-tab setting. Falls back to 'auto' (CPU for VR)."""
        try:
            import yaml
            from modules.system.app_paths import config_path
            with open(config_path("config.yaml"), "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            mode = (cfg.get("highlights", {}) or {}).get("render_mode", "auto")
            return mode if mode in ("auto", "cpu", "gpu") else "auto"
        except Exception:
            return "auto"

    def _save_render_mode(self, mode):
        """Persist the chosen video-output mode back to config.yaml so it
        sticks and stays in sync with the main GUI. Best-effort."""
        if mode not in ("auto", "cpu", "gpu"):
            return
        try:
            import yaml
            from modules.system.app_paths import config_path
            p = config_path("config.yaml")
            try:
                with open(p, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
            except FileNotFoundError:
                cfg = {}
            cfg.setdefault("highlights", {})["render_mode"] = mode
            with open(p, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        except Exception as e:
            print(f"⚠️ [timeline] could not persist render_mode: {e}")

    def _encoder_chain(self):
        """Video-encoder fallback chain for the render, delegated to the shared
        modules.system.encoder_select helper (also used by the pipeline) so the codec
        decision — GPU vendor via device_utils, HEVC-for-VR by resolution,
        libx264 fallback — lives in one place. Cached per (window, mode).

        Uses the mode chosen via the Video output combo ('auto'/'cpu'/'gpu'), captured
        on the main thread into self._render_mode before the worker starts."""
        mode = getattr(self, "_render_mode", None) or (
            self.render_mode_combo.currentData() if hasattr(self, "render_mode_combo") else "auto")
        if getattr(self, "_enc_chain_mode", None) == mode and hasattr(self, "_enc_chain"):
            return self._enc_chain
        from modules.system.encoder_select import encoder_chain
        self._enc_chain = encoder_chain(self.video_path, mode=mode)
        self._enc_chain_mode = mode
        return self._enc_chain

    @Slot(int)
    def on_render_progress(self, pct):
        """Live render progress (0–100) from the ffmpeg worker thread."""
        self.render_highlight_btn.setText(f"⏳ Rendering… {pct}%")
        self.statusBar().showMessage(f"🎬 Rendering highlight video… {pct}%")

    @Slot(bool, str)
    def on_render_finished(self, success, message):
        """Handle render completion on the main thread"""
        self.render_highlight_btn.setEnabled(True)
        self.render_highlight_btn.setText("🎬 Render Highlight Video")

        if success:
            self.statusBar().showMessage("✅ Highlight rendered!", 5000)
            QMessageBox.information(self, "Render Complete", message)
        else:
            self.statusBar().showMessage("❌ Render failed", 5000)
            QMessageBox.critical(self, "Render Failed", message)

    def apply_dark_theme(self):
        """Window-specific chrome on top of the global theme (modules.ui.theme):
        dock title bars, the right-column dock tabs, splitter handles and the
        status bar. Base widgets (buttons, checkboxes, sliders, inputs) come
        from the global stylesheet, so this no longer redefines them — the old
        per-window copies here had drifted from the theme and gave this window
        its own grey."""
        p = THEME
        self.setStyleSheet(f"""
            QMainWindow {{ background-color: {p.bg}; }}
            QMainWindow::separator {{
                background: {p.bg};
                width: 4px; height: 4px;
            }}
            QMainWindow::separator:hover {{ background: {p.accent}; }}

            QDockWidget {{ color: {p.text_dim}; font-weight: 600; }}
            QDockWidget::title {{
                background: {p.surface};
                padding: 6px 10px;
                border-radius: {p.radius}px;
            }}

            /* Dock-area tabs (Controls / Search / Transcript): flat labels
               with an accent underline on the active one. */
            QTabBar::tab {{
                background: transparent;
                color: {p.text_dim};
                padding: 6px 14px;
                border: none;
                border-bottom: 2px solid transparent;
            }}
            QTabBar::tab:hover {{ color: {p.text}; }}
            QTabBar::tab:selected {{
                color: {p.text};
                border-bottom: 2px solid {p.accent};
            }}

            QStatusBar {{
                background: {p.surface};
                color: {p.text_dim};
                border-top: 1px solid {p.border};
            }}
            QStatusBar::item {{ border: none; }}
        """)


# Also write to a debug file - beside `debug.log`, not in the working directory.
# Launched from /Applications (or a mounted .dmg) the CWD is `/`, and a relative
# name here made the open() below raise `OSError: [Errno 30] Read-only file
# system` at import time, taking the whole timeline viewer down with it. Same
# reason modules/system/repaint_trace.py resolves its path this way.
def _debug_file_path() -> str:
    try:
        from modules.system.app_paths import user_data_dir
        return os.path.join(user_data_dir(), "timeline_debug.log")
    except Exception:
        return "timeline_debug.log"


DEBUG_FILE = _debug_file_path()


def debug_log(msg):
    """Write debug message to both console and file"""
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    full_msg = f"[{timestamp}] {msg}"

    # Use the original print function directly
    import builtins
    builtins.print(full_msg, flush=True)

    # Write to file. Losing the log is not a reason to lose the window: a
    # read-only install directory must degrade to console-only, not raise.
    try:
        with open(DEBUG_FILE, "a", encoding="utf-8") as f:
            f.write(full_msg + "\n")
            f.flush()
    except OSError:
        pass

# Keep original print safe
original_print = print

# Now replace debug_log at the module level
print = debug_log

debug_log("="*60)
debug_log("🚀 TIMELINE VIEWER STARTING")
debug_log("="*60)
debug_log(f"Python version: {sys.version}")
debug_log(f"Current working directory: {os.getcwd()}")
debug_log(f"Script location: {__file__}")

# The repaint crash kills the process inside Qt, so `debug_log` above is no help
# for it: that reopens the file per call and there is nothing holding a
# descriptor at the moment it matters. Arming here keeps one open and puts
# faulthandler behind it, so a hard crash writes a C-level traceback instead of
# vanishing. See modules/system/repaint_trace.py.
try:
    from modules.system import repaint_trace as _repaint_trace
    if _repaint_trace.arm():
        debug_log(f"🩺 Repaint trace → {_repaint_trace.default_path()}")
except Exception as _e:
    debug_log(f"⚠️ Repaint trace unavailable: {_e}")



def show_timeline_viewer(video_path, cache_data=None):
    """
    Launch the signal timeline viewer with edit timeline

    Args:
        video_path: Path to video file
        cache_data: Optional cache data dict (will load from cache if not provided)
    
    Returns:
        int: Application exit code
    """
    debug_log("="*60)
    debug_log(f"🎬 show_timeline_viewer called")
    debug_log(f"  - video_path: {video_path}")
    debug_log(f"  - cache_data provided: {cache_data is not None}")
    debug_log(f"  - video_path exists: {os.path.exists(video_path)}")
    
    app = QApplication.instance()
    if app is None:
        debug_log("  - Creating new QApplication")
        app = QApplication(sys.argv)
        # Standalone launch: install the central theme ourselves. (When the
        # pipeline/main GUI launches us the app already carries it.)
        try:
            from modules.ui import theme as _ui_theme
            _ui_theme.apply(app)
        except Exception as e:
            debug_log(f"  ⚠️ Theme apply failed: {e}")
    else:
        debug_log("  - Using existing QApplication")

    # UI language: when opened from main.py hooks are already installed and the
    # language is set. Standalone still needs both, or the timeline stays English.
    try:
        from modules import i18n
        from modules.system.app_paths import config_path
        import yaml

        cfg_path = config_path("config.yaml")
        cfg = {}
        if os.path.exists(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        i18n.load_from_config(cfg)
        i18n.install_qt_hooks()
    except Exception as e:
        debug_log(f"  ⚠️ UI language apply failed: {e}")

    debug_log("  🔵 ABOUT TO CREATE SignalTimelineWindow...")
    try:
        window = SignalTimelineWindow(video_path, cache_data)
        debug_log("  🟢 SignalTimelineWindow CREATED successfully")
    except Exception as e:
        debug_log(f"  ❌ ERROR creating SignalTimelineWindow: {e}")
        import traceback
        traceback.print_exc()
        return -1
    
    debug_log("  - Showing window...")
    window.show()
    
    debug_log("  - Entering event loop...")
    result = app.exec()
    debug_log(f"  - Event loop exited with code: {result}")
    
    return result

if __name__ == "__main__":
    # Test with a video file
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        show_timeline_viewer(video_path)
    else:
        print("Usage: python signal_timeline_viewer.py <video_path>")