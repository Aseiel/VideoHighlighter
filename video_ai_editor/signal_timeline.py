from .timeline_bars import TimelineBar, DraggableTimelineBar, BarLabel
from collections import defaultdict
import json
import numpy as np

from modules.segments import motion_curve
from modules.system import repaint_trace
from modules.media.timecode import clock
from .filmstrip_lane import LANE_HEIGHT as FILMSTRIP_LANE_HEIGHT
from .filmstrip_lane import FilmstripLane
from .waveform_lane import WaveformLane, bin_levels
from .filmstrip_painter import DEFAULT_ASPECT as DEFAULT_FILMSTRIP_ASPECT
from PySide6.QtWidgets import (
    QGraphicsScene, QGraphicsView, QGraphicsTextItem,
    QGraphicsLineItem, QGraphicsItem, QApplication, QMenu
)
from PySide6.QtCore import Qt, QRectF, Signal, Slot, QPointF, QTimer, QPoint, QMimeData
from PySide6.QtGui import (
    QColor, QPen, QBrush, QFont, QLinearGradient,
    QFontMetrics, QCursor, QPainter, QDrag, QPixmap, QPolygonF, QPainterPath
)

class SignalTimelineScene(QGraphicsScene):
    """Improved graphics scene with filtering capabilities"""

    # Seconds of gap tolerated inside one composed-event run before it is split
    # into two bars. Object detection may sample coarser than once per second,
    # so a strict "consecutive" test would shatter a continuous event.
    EVENT_RUN_GAP = 2.0

    # Scene units left clear above the first lane and below the last one. The
    # bottom strip is where the ruler's labels live (see LABEL_BAND_PX, which is
    # the same band measured in screen pixels — it is a little larger here so
    # the labels still clear the last lane once the view scales the scene down).
    TOP_MARGIN = 40
    RULER_BAND = 34

    # How many of the strongest motion peaks get a star and a rank number.
    TOP_MOTION_PEAKS = 5
    # Opacity range motion bars are shaded across, weakest to strongest. The
    # floor keeps the weakest bar visible as something to grab.
    MOTION_ALPHA_RANGE = (90, 255)
    # Seconds before a motion peak that count towards its strength. Peaks used
    # to be stamped on the last spike before the picture went still, with the
    # burst behind them; since 2026-11-20 a peak is the top of the curve
    # itself, so only its own half-second bin counts.
    MOTION_PEAK_LOOKBACK = 0.5

    time_clicked = Signal(float)
    time_dragged = Signal(float)
    add_to_edit_requested = Signal(float)
    add_clip_to_edit_requested = Signal(float, float)   # precise (start, end) from a bar's right-click menu
    add_clips_to_edit_requested = Signal(list)          # batch [(start, end), ...] — "add all in this row"
    filter_changed = Signal(dict)
    waveform_clicked = Signal(float, float, float)
    timeline_rebuilt = Signal()  # fired after build_timeline finishes
    swap_highlight_requested = Signal(int)      # index of the clip to replace
    undo_highlight_swap_requested = Signal()
    current_time_changed = Signal(float)        # playhead moved, for any reason
    
    def __init__(self, cache_data, video_duration, parent=None, waveform=None,
                 video_path=None):
        super().__init__(parent)
        self.cache_data = cache_data
        self.video_duration = max(video_duration, 1.0)

        # Where the filmstrip lane gets its frames. Falls back to the path the
        # cache was written for, so a scene built without one still finds the
        # video it is describing.
        self.video_path = video_path or (cache_data or {}).get('video_path')
        self._thumb_cache = None
        self._filmstrip_item = None
        self._filmstrip_repaint_pending = False
        # Side-by-side footage shows the left eye only, like every other view of
        # a frame in the app. Set from the window's VR checkbox (which the
        # detector in modules/media/vr_detect ticks for itself when it can tell).
        self._vr_mode = False
        
        # Waveform visualization
        self.waveform = waveform or []
        self.waveform_opacity = 0.7

        # Waveform peak navigation — the ◀▶ arrows on the AUDIO WAVEFORM row
        # jump between local energy maxima whose normalized loudness clears this
        # sensitivity (0..1, as a fraction of the robust typical→peak range that
        # the waveform coloring uses). _min_gap collapses one loud passage into a
        # single stop. Derived live, so it works even when pipeline peak
        # detection was skipped (audio_peak_points == 0).
        self.waveform_peak_sensitivity = 0.75
        self.waveform_peak_min_gap = 1.0

        # Always generate colors — they're used by draw_waveform_layer
        # regardless of whether the waveform comes from the constructor
        # (cached path) or from set_waveform_data (extraction path)
        self.waveform_colors = self.generate_waveform_colors()

        print(f"🎵 SignalTimelineScene init: waveform={len(self.waveform)} points")
      
        # Dynamic zoom for short videos
        if video_duration < 30:
            self.pixels_per_second = 120.0
        elif video_duration < 120:
            self.pixels_per_second = 60.0
        else:
            self.pixels_per_second = 50.0
            
        self.layer_height = 40
        self.layer_spacing = 10

        # Actions row source: False = show ALL detections (default), True = only
        # the subset that was selected into the highlight.
        self.show_only_highlight_actions = False

        # Extract action and object types for better organization
        self.action_types = self._extract_action_types()
        self.object_classes = self._extract_object_classes()
        # Composition-rule events, split out of the object classes above so they
        # get their own filterable group instead of being mixed in with real
        # detections.
        self.event_types = self._extract_event_types()

        # FILTERS: Track which actions/objects are visible
        self.visible_actions = {action: True for action in self.action_types}
        self.visible_objects = {obj: True for obj in self.object_classes}
        self.visible_events = {ev: True for ev in self.event_types}
        
        # Confidence filters — separate for actions and objects
        self.min_action_confidence = 0.0
        self.max_action_confidence = 1.0
        self.min_object_confidence = 0.0
        self.max_object_confidence = 1.0

        # ── Visual Search Findings (LLM-driven / Visual Search panel scans) ──
        self.visual_findings: list[dict] = []
        self.visual_queries: list[str] = []
        self.visible_visual_queries: dict[str, bool] = {}
        self.min_visual_confidence = 0.0
        self.max_visual_confidence = 1.0
        self.visual_merge_gap = 2.0  # seconds — merge frame hits within this gap
        self._extract_visual_findings()  # populate from cache_data

        # ── Expressions — the face scan's per-second reading, one row per
        #    built-in class. It lives in its own file beside the cache
        #    (`<video>_faces.json`), not in cache_data, so it is read here and
        #    kept apart: reload_cache_data must not drop it.
        self.expressions: dict = {}
        # Per class, shown or hidden from the Layers panel; a class not in here
        # is shown, so a new scan's classes appear without a step.
        self.visible_expressions: dict = {}
        self.expression_merge_gap = 2.0  # seconds — one sample a second, so
        #                                  a single unread frame is not a cut
        self._load_expressions()

        # ── Capture — spans an npu_obs capture saw while OBS recorded this
        #    file, or a scan of it, from `<video>_capture.json`
        #    (video_ai_editor/capture_lane.py). Its own file.
        from video_ai_editor.capture_lane import CaptureLane
        self.capture_lane = CaptureLane(self.video_path)

        # Define logical groups (order matters). Events lead, because that is
        # where they are drawn — directly beneath the waveform, see
        # build_timeline. A panel that lists rows in a different order than the
        # timeline stacks them makes the checkbox for a row hard to find, which
        # is the one job the panel has.
        self.group_order = [
            ('events', [f"Event: {e}" for e in self.event_types]),
            ('capture', ['Capture']),
            ('transcript', ['Transcript']),
            ('actions', [f"Action: {a}" for a in self.action_types]),
            ('objects', [f"Object: {o}" for o in self.object_classes]),
            ('visual_search', [f"Search: {q}" for q in self.visual_queries]),
            ('expressions', ['Expressions']),
            ('scenes', ['Shots']),
            ('motion', ['Motion Events', 'Motion Peaks', 'Motion Stops']),
            ('audio', ['Audio Peaks']),
            ('highlights', ['Final Highlights']),
            # Last, so it sits at the bottom of the stack — as close as the
            # signal timeline gets to the edit timeline directly beneath it,
            # which is the strip you are comparing it against.
            ('filmstrip', ['Filmstrip']),
        ]
        
        # Layer visibility - initialize all to visible
        self.visible_layers = {}
        for _, tracks in self.group_order:
            for track in tracks:
                key = track.lower().replace(' ', '_')
                if 'action:' in key:
                    key = 'actions'
                elif 'object:' in key:
                    key = 'objects'
                elif 'event:' in key:
                    key = 'events'
                elif 'search:' in key:
                    key = 'visual_search'
                elif 'final highlights' in key.lower():
                    key = 'highlights'
                self.visible_layers[key] = True

        # Always make visual_search toggleable, even when no findings yet
        self.visible_layers.setdefault('visual_search', True)
        # Events appear only once composition rules have run — keep the toggle
        # present either way so it doesn't pop in and out of the Layers panel.
        self.visible_layers.setdefault('events', True)
        # Waveform is a regular layer — visible by default when data exists
        self.visible_layers['waveform'] = bool(self.waveform)
        
        # Color scheme
        self.colors = {
            'transcript': QColor(100, 150, 255),
            'actions': QColor(100, 255, 100),
            'objects': QColor(255, 100, 100),
            'scenes': QColor(200, 200, 100),
            'motion_events': QColor(255, 150, 50),
            'motion_peaks': QColor(255, 200, 100),
            'motion_stops': QColor(120, 190, 255),
            'audio_peaks': QColor(150, 100, 255),
            'highlights': QColor(50, 200, 50),
            'visual_search': QColor(255, 100, 255),
        }
        # Fixed per class rather than hashed: there are five, they never
        # change, and a colour that means the same thing in every video is
        # readable without the label. Neutral is grey on purpose — it is most
        # of any scan and the least worth looking at.
        self.expression_colors = {
            'neutral': QColor(130, 130, 140),
            'happy': QColor(255, 205, 70),
            'sad': QColor(90, 150, 255),
            'surprise': QColor(255, 130, 220),
            'anger': QColor(255, 90, 70),
        }
        
        # Create color palettes
        self.action_colors = self._color_palette(len(self.action_types), start_hue=100)
        self.object_colors = self._color_palette(len(self.object_classes), start_hue=340)
        # Distinct hue band from objects (340) so a derived event never looks like
        # a detection at a glance — that distinction is the point of the group.
        self.event_colors = self._color_palette(len(self.event_types), start_hue=45)
        
        # Merge threshold (seconds) — 0 = no merging
        # Joins hits that touch or nearly touch; the Merge Signals slider
        # starts here too, so the two never disagree on first open.
        self.merge_threshold = 0.5
        self.bars = []
        self.row_labels = []
        self.avoid_ranges = []  # [(start, end)] user-marked ranges excluded from highlights
        self._last_drag_emit = 0  # throttle for time_dragged signal

        # Range selection state
        self._selection_rect_item = None   # QGraphicsRectItem — the blue highlight
        self._selection_label_item = None  # QGraphicsTextItem — time label
        self._selection_start_time = None  # float seconds
        self._selection_end_time = None    # float seconds
        self._selection_active = False     # True = selection exists and can be dragged

        # Layer ticks the user set by hand, saved with the filters (see
        # save_filters); the Layers panel starts from these.
        self.chosen_layers: dict = {}
        self._saved_rows: dict = {}
        self.load_filters()
        self.build_timeline()

    def choose_layer(self, layer_name, visible):
        """A layer ticked or unticked by hand: shown or hidden, and remembered."""
        self.visible_layers[layer_name] = bool(visible)
        self.chosen_layers[layer_name] = bool(visible)
        self.save_filters()

    def generate_waveform_colors(self):
        """Generate color gradient for waveform based on amplitude"""
        colors = []
        for i in range(256):
            # Create gradient from dark blue to bright cyan to yellow to red
            if i < 64:  # Quiet: dark blue to cyan
                r = int(50 + (i / 64) * 100)
                g = int(100 + (i / 64) * 155)
                b = 200
            elif i < 128:  # Medium: cyan to yellow
                r = int(150 + ((i-64) / 64) * 105)
                g = 255
                b = int(200 - ((i-64) / 64) * 200)
            else:  # Loud: yellow to red
                r = 255
                g = int(255 - ((i-128) / 128) * 155)
                b = 0
            colors.append(QColor(r, g, b, int(150 * self.waveform_opacity)))
        return colors

    
    def set_waveform_data(self, waveform_data):
            """Set waveform data for visualization"""
            self.waveform = waveform_data or []
            has_data = bool(self.waveform)

            # Enable the layer when data arrives; respect user toggle otherwise
            self.visible_layers['waveform'] = has_data

            # Recompute colors with current opacity
            self.waveform_colors = self.generate_waveform_colors()

            print(f"✅ SignalTimelineScene.set_waveform_data: {len(self.waveform)} points, visible={has_data}")

            # Rebuild timeline to include waveform
            self.build_timeline()

    
    def draw_waveform_layer(self, y_pos, height):
        """Draw the waveform visualization layer"""
        if not self.waveform or not self.visible_layers.get('waveform', False):
            # IMPORTANT: Return the SAME y_pos when not drawing
            return y_pos  # Don't add any height
        
        print(f"🎵 draw_waveform_layer: Drawing at y={y_pos} with height={height}, {len(self.waveform)} points")
        
        # Draw waveform background
        waveform_y = y_pos
        self.addRect(0, waveform_y, self.sceneRect().width(), height, 
                    QPen(Qt.NoPen), QBrush(QColor(12, 12, 12, 50)))
        
        # Draw waveform label
        self.row_labels.append(("AUDIO WAVEFORM", waveform_y))
        
        # Draw the actual waveform: one painted item, each bin across its own
        # time span (video_ai_editor/waveform_lane.py).
        if len(self.waveform) > 0 and self.video_duration > 0:
            total_width = self.sceneRect().width()
            lane = WaveformLane(self.waveform, self.video_duration, self.pixels_per_second,
                                total_width, height, self.waveform_colors)
            lane.setPos(0, waveform_y)
            self.addItem(lane)

            # Peak markers — small amber triangles above every peak the AUDIO
            # WAVEFORM ◀▶ arrows will jump to, so the sensitivity is visible as
            # you drag its slider.
            marker_brush = QBrush(QColor(255, 196, 0))
            marker_pen = QPen(Qt.NoPen)
            for t in self._waveform_peaks():
                px = t * self.pixels_per_second
                if px > total_width:
                    continue
                tri = QPolygonF([
                    QPointF(px - 4, waveform_y + 1),
                    QPointF(px + 4, waveform_y + 1),
                    QPointF(px,     waveform_y + 8),
                ])
                self.addPolygon(tri, marker_pen, marker_brush)

        return y_pos + height + self.layer_spacing



    def _actions_list(self):
        """Action detections for the ACTIONS row. Default = ALL detections;
        when show_only_highlight_actions is on, just the highlight-selected
        subset."""
        if self.show_only_highlight_actions:
            return self.cache_data.get('actions', [])

        # Show all: prefer the cached full stream...
        all_actions = self.cache_data.get('actions_all')
        if all_actions:
            return all_actions

        # ...else derive from action_bboxes (same source the overlay uses, so the
        # row matches the boxes and works on existing caches with no re-analysis)...
        bboxes = self.cache_data.get('action_bboxes')
        if bboxes:
            return [
                {
                    'timestamp': b.get('timestamp', 0),
                    'action_name': b.get('action_name') or b.get('action') or 'action',
                    'confidence': b.get('confidence', 0.5),
                }
                for b in bboxes
            ]

        # ...finally the selected list.
        return self.cache_data.get('actions', [])

    def set_show_only_highlight_actions(self, value: bool):
        """Toggle the ACTIONS row between all detections and highlight-only."""
        value = bool(value)
        if value == self.show_only_highlight_actions:
            return
        self.show_only_highlight_actions = value
        self.action_types = self._extract_action_types()
        self.visible_actions = {a: self.visible_actions.get(a, True) for a in self.action_types}
        self.action_colors = self._color_palette(len(self.action_types), start_hue=100)
        self.build_timeline()

    def _extract_action_types(self):
        """Extract unique action names from cache data"""
        actions = set()
        for item in self._actions_list():
            name = item.get('action_name') or item.get('action') or item.get('class') or 'unknown'
            if isinstance(name, str):
                actions.add(name.strip().title())
        return sorted(list(actions)) if actions else ['Unknown']
    
    def _composed_names_normalised(self) -> set:
        """Composition-rule event names from the cache, normalised the same way
        object names are, so the two can be compared.

        Composed events live inside `objects` because that is what object scoring
        reads — so without this list a derived event is indistinguishable from a
        detected class, and they end up mixed together in one OBJECTS group.
        """
        return {str(n).strip().title()
                for n in (self.cache_data.get('composed_event_names') or [])
                if isinstance(n, str) and str(n).strip()}

    def _extract_object_classes(self):
        """Unique object classes from the cache, EXCLUDING composed events —
        those get their own group (see _extract_event_types)."""
        composed = self._composed_names_normalised()
        objs = set()
        for item in self.cache_data.get('objects', []):
            for obj in item.get('objects', []):
                if isinstance(obj, str):
                    name = obj.strip().title()
                    if name not in composed:
                        objs.add(name)
        return sorted(list(objs)) if objs else ['Unknown']

    def _extract_event_types(self):
        """Composed event names that actually occur in the cache.

        Filtered to what occurred rather than every rule name, so a rule that
        matched nothing does not leave an empty row on the timeline.
        """
        composed = self._composed_names_normalised()
        if not composed:
            return []
        seen = set()
        for item in self.cache_data.get('objects', []):
            for obj in item.get('objects', []):
                if isinstance(obj, str):
                    name = obj.strip().title()
                    if name in composed:
                        seen.add(name)
        return sorted(seen)
    
    def reload_cache_data(self, cache_data=None):
        """Re-ingest cache_data after an on-demand analysis added detections.

        The draw_* layers read `self.cache_data` live, but the derived type
        lists and their per-type visibility maps are built once in __init__ —
        so a freshly-run actions/objects pass wouldn't appear until these are
        recomputed. Rebuild them (preserving any still-relevant visibility
        choices) and redraw."""
        if cache_data is not None:
            self.cache_data = cache_data

        prev_actions = getattr(self, "visible_actions", {})
        prev_objects = getattr(self, "visible_objects", {})
        prev_events = getattr(self, "visible_events", {})

        self.action_types = self._extract_action_types()
        self.object_classes = self._extract_object_classes()
        self.event_types = self._extract_event_types()
        # Keep prior show/hide for types that persist; a type that was not
        # there when the filters were read takes its saved choice, and only a
        # type never seen before defaults to shown.
        saved = getattr(self, "_saved_rows", {})
        self.visible_actions = {a: prev_actions.get(a, saved.get("actions", {}).get(a, True))
                                for a in self.action_types}
        self.visible_objects = {o: prev_objects.get(o, saved.get("objects", {}).get(o, True))
                                for o in self.object_classes}
        self.visible_events = {e: prev_events.get(e, saved.get("events", {}).get(e, True))
                               for e in self.event_types}
        # Palettes are indexed by position in these lists, so they have to be
        # rebuilt alongside them or colours shift onto the wrong rows.
        self.object_colors = self._color_palette(len(self.object_classes), start_hue=340)
        self.event_colors = self._color_palette(len(self.event_types), start_hue=45)

        self.build_timeline()

    def _color_palette(self, count, start_hue=0):
        """Generate a color palette"""
        if count == 0:
            return []
        return [QColor.fromHsvF((start_hue + i * 0.618) % 1.0, 0.85, 0.92) 
                for i in range(count)]
    
    def set_merge_threshold(self, seconds):
        """Set the merge threshold and rebuild timeline"""
        self.merge_threshold = max(0.0, seconds)
        self.build_timeline()

    # ── Waveform peak navigation ────────────────────────────────────────────
    def _waveform_energy_series(self):
        """(time, norm_energy) per waveform bin. Normalized against the same
        robust percentile range the waveform coloring uses (10th → 97th), so a
        sensitivity of e.g. 0.7 lines up with what the colors show."""
        wf = self.waveform
        n = len(wf)
        if n == 0 or self.video_duration <= 0:
            return []

        energies = [pt[2] if len(pt) > 2 else (abs(pt[0]) + abs(pt[1])) / 2 for pt in wf]
        levels = bin_levels(energies)                  # as the lane colours them
        times = (np.arange(n) + 0.5) / n * self.video_duration   # bin centre
        return list(zip(times.tolist(), levels.tolist()))

    def _waveform_peaks(self):
        """Peak times in the waveform whose normalized energy clears the
        sensitivity threshold, after non-maximum suppression so each loud region
        contributes a single, loudest stop (min_gap seconds apart)."""
        series = self._waveform_energy_series()
        if not series:
            return []

        thr = self.waveform_peak_sensitivity
        n = len(series)

        # Local maxima above threshold.
        cands = []
        for i, (t, norm) in enumerate(series):
            if norm < thr:
                continue
            prev_n = series[i - 1][1] if i > 0 else -1.0
            next_n = series[i + 1][1] if i < n - 1 else -1.0
            if norm >= prev_n and norm >= next_n:
                cands.append((t, norm))
        if not cands:
            return []

        # Non-max suppression: loudest first, drop anything within min_gap of a
        # peak already kept.
        gap = self.waveform_peak_min_gap
        cands.sort(key=lambda c: c[1], reverse=True)
        kept = []
        for t, _norm in cands:
            if all(abs(t - kt) > gap for kt in kept):
                kept.append(t)
        kept.sort()
        return kept

    def set_waveform_peak_sensitivity(self, value):
        """0..1 loudness cutoff for the AUDIO WAVEFORM peak arrows + markers."""
        self.waveform_peak_sensitivity = max(0.0, min(1.0, float(value)))
        self.build_timeline()

    # ── Navigation timestamp helpers ────────────────────────────────────────
    def _nav_timestamps_actions(self):
        ts = []
        for item in self._actions_list():
            if not self.should_show_action(item):
                continue
            t = item.get('timestamp') or item.get('start_time') or item.get('time')
            if t is not None:
                ts.append(float(t))
        return self._run_starts(ts, self.merge_threshold)

    def _nav_timestamps_objects(self):
        ts = []
        for item in self.cache_data.get('objects', []):
            if not self.should_show_object(item):
                continue
            t = item.get('timestamp') or item.get('time')
            if t is not None:
                ts.append(float(t))
        return self._run_starts(ts, self.merge_threshold)

    def _nav_timestamps_scenes(self):
        ts = []
        for s in self.cache_data.get('scenes', []):
            t = s.get('start_time') or s.get('start')
            if t is not None:
                ts.append(float(t))
        return ts

    def _nav_timestamps_motion_events(self):
        """Starts of the bars the MOTION EVENTS row draws.

        The cache holds one float per sampled frame that moved -- thousands,
        several a second -- so stepping through those would crawl through each
        bar a sixth of a second at a time. This used to call .get() on those
        floats, which raised, and the label column swallows a failing track:
        the row simply had no arrows."""
        times = []
        for e in self.cache_data.get('motion_events', []):
            t = e.get('time', e.get('timestamp')) if isinstance(e, dict) else e
            if t is not None:
                times.append(float(t))
        merged = self._merge_intervals([(t, t + 0.5) for t in times])
        return [start for start, _end, _meta in merged]

    def _nav_timestamps_motion_peaks(self):
        return [float(p) if not isinstance(p, dict) else float(p.get('time', 0))
                for p in self.cache_data.get('motion_peaks', [])]

    def _nav_timestamps_motion_stops(self):
        return [float(p) for p in self.cache_data.get('motion_stops', [])]

    def _nav_timestamps_audio_peaks(self):
        return [float(p) if not isinstance(p, dict) else float(p.get('time', 0))
                for p in self.cache_data.get('audio_peaks', [])]

    def _nav_timestamps_waveform_peaks(self):
        """Peak times the AUDIO WAVEFORM ◀▶ arrows jump between — derived live
        from the waveform energy at the current sensitivity."""
        return self._waveform_peaks()

    def _nav_timestamps_highlights(self):
        # Mirror draw_highlights_layer's sources + formats (pipeline writes
        # 'highlight_segments'; segments may be dicts or [start, end, score]).
        segments = (
            self.cache_data.get('highlight_segments')
            or self.cache_data.get('final_segments')
            or self.cache_data.get('highlights')
            or self.cache_data.get('analysis', {}).get('final_segments')
            or []
        )
        ts = []
        for seg in segments:
            if isinstance(seg, dict):
                t = seg.get('start', seg.get('start_time'))
            elif isinstance(seg, (list, tuple)) and len(seg) >= 1:
                t = seg[0]
            else:
                continue
            if t is not None:
                ts.append(float(t))
        return ts

    def _nav_timestamps_transcript(self):
        # With a keyword search active, the ◀▶ arrows step between the spoken
        # hits only; otherwise between every transcript segment.
        kws = [k.lower() for k in getattr(self, "transcript_keywords", []) if k]
        ts = []
        for seg in self.cache_data.get('transcript', {}).get('segments', []):
            t = seg.get('start')
            if t is None:
                continue
            if kws and not any(k in seg.get('text', '').lower() for k in kws):
                continue
            ts.append(float(t))
        return ts

    def layer_has_data(self, key: str) -> bool:
        """Whether a layer currently has anything to show. Used to start its
        visibility toggle unchecked when the signal type produced no detections."""
        if key == 'waveform':
            return bool(self.waveform)
        nav = {
            'actions': self._nav_timestamps_actions,
            'objects': self._nav_timestamps_objects,
            'scenes': self._nav_timestamps_scenes,
            'motion_events': self._nav_timestamps_motion_events,
            'motion_peaks': self._nav_timestamps_motion_peaks,
            'motion_stops': self._nav_timestamps_motion_stops,
            'audio_peaks': self._nav_timestamps_audio_peaks,
            'highlights': self._nav_timestamps_highlights,
            'transcript': self._nav_timestamps_transcript,
            'visual_search': self._nav_timestamps_visual_search,
            'expressions': lambda: self.expressions,
            'capture': lambda: self.capture_lane.has_spans(),
            # NOT _nav_timestamps_events: that honours visible_events, so hiding
            # every event would make the layer report "no detections", get
            # switched off automatically, and be labelled as having no data. This
            # question is whether the DATA exists, not whether it is on screen.
            'events': lambda: self.event_types,
        }.get(key)
        if nav is None:
            return True  # unknown layer → leave it visible
        try:
            return bool(nav())
        except Exception:
            return True

    def _run_starts(self, times, gap):
        """One timestamp per drawn bar, not one per contributing detection.

        The ◀ ▶ arrows and the counter beside them are supposed to step through
        what is on screen. They were stepping through the raw hits instead, so a
        layer whose bars are merged reported far more stops than it draws — a
        composed event holding for two minutes counted as 120, and walking it
        took 120 presses to cross one bar.

        The gap is the caller's, so each layer groups the way it draws: events by
        EVENT_RUN_GAP, detections by the user's merge threshold. A layer that
        does not merge passes 0 and gets every hit back, which is still one per
        bar.
        """
        ordered = sorted(float(t) for t in times if t is not None)
        if not ordered:
            return []
        starts = [ordered[0]]
        last = ordered[0]
        for t in ordered[1:]:
            if t - last > max(float(gap), 0.0) + 1.0:
                starts.append(t)
            last = t
        return starts

    def _nav_timestamps_capture(self):
        return self.capture_lane.nav_timestamps()

    def set_capture(self, rebuild=True):
        """Re-read the captured spans (after an import or a removal)."""
        self.capture_lane.reload()
        if rebuild:
            self.build_timeline()

    def _nav_timestamps_events(self):
        """Timestamps of currently-visible composed events, so ◀ ▶ navigation and
        the layer's has-data check match the bars actually drawn."""
        composed = self._composed_names_normalised()
        if not composed:
            return []
        ts = []
        for item in self.cache_data.get('objects', []):
            for name in item.get('objects', []):
                if isinstance(name, str):
                    n = name.strip().title()
                    if n in composed and self.visible_events.get(n, True):
                        ts.append(item.get('timestamp', 0))
                        break
        return self._run_starts(ts, self.EVENT_RUN_GAP)

    def _nav_timestamps_visual_search(self):
        """Timestamps of currently-visible visual-search findings (same query +
        confidence filters as draw_visual_findings_layer, so ◀ ▶ matches the bars)."""
        ts = []
        for f in self.visual_findings:
            query = f.get('query', '').strip()
            if query and not self.visible_visual_queries.get(query, True):
                continue
            conf = f.get('confidence', 0)
            if conf < self.min_visual_confidence or conf > self.max_visual_confidence:
                continue
            t = f.get('timestamp')
            if t is not None:
                ts.append(float(t))
        return ts

    def _merge_intervals(self, intervals, threshold=None):
        """
        Merge (start, end, metadata) tuples that are within threshold seconds.
        
        Args:
            intervals: list of (start, end) or (start, end, metadata) tuples
            threshold: override threshold (uses self.merge_threshold if None)
        
        Returns:
            list of (start, end, merged_metadata) tuples
            merged_metadata contains:
            - 'merged_count': how many original intervals were merged
            - 'original_labels': list of labels from merged intervals
            - any metadata from the first interval in the group
        """
        if threshold is None:
            threshold = self.merge_threshold
        
        if not intervals or threshold <= 0:
            # Return with metadata wrapper if not already present
            result = []
            for iv in intervals:
                if len(iv) == 2:
                    result.append((iv[0], iv[1], {'merged_count': 1}))
                else:
                    meta = iv[2] if isinstance(iv[2], dict) else {'merged_count': 1}
                    meta.setdefault('merged_count', 1)
                    result.append((iv[0], iv[1], meta))
            return result
        
        # Normalize to (start, end, metadata)
        normalized = []
        for iv in intervals:
            if len(iv) == 2:
                normalized.append((iv[0], iv[1], {}))
            else:
                normalized.append((iv[0], iv[1], iv[2] if isinstance(iv[2], dict) else {}))
        
        # Sort by start time
        sorted_iv = sorted(normalized, key=lambda x: x[0])
        
        # Merge
        merged = []
        current_start, current_end, current_meta = sorted_iv[0]
        merged_count = 1
        original_labels = [current_meta.get('label', '')]
        
        confidences = [current_meta.get('confidence', 0)]

        for start, end, meta in sorted_iv[1:]:
            if start - current_end <= threshold:
                current_end = max(current_end, end)
                merged_count += 1
                original_labels.append(meta.get('label', ''))
                confidences.append(meta.get('confidence', 0))
            else:
                # Gap too large: finalize current group, start new one
                result_meta = dict(current_meta)
                result_meta['merged_count'] = merged_count
                result_meta['original_labels'] = [l for l in original_labels if l]
                result_meta['avg_confidence'] = sum(confidences) / len(confidences) if confidences else 0
                result_meta['max_confidence'] = max(confidences) if confidences else 0
                merged.append((current_start, current_end, result_meta))
                
                current_start = start
                current_end = end
                current_meta = meta
                merged_count = 1
                original_labels = [meta.get('label', '')]
                confidences = [meta.get('confidence', 0)]
        
        # Don't forget the last group
        result_meta = dict(current_meta)
        result_meta['merged_count'] = merged_count
        result_meta['original_labels'] = [l for l in original_labels if l]
        result_meta['avg_confidence'] = sum(confidences) / len(confidences) if confidences else 0
        result_meta['max_confidence'] = max(confidences) if confidences else 0
        merged.append((current_start, current_end, result_meta))
        
        return merged
        
    # Filter methods
    def set_action_filter(self, action_name, visible):
        """Set visibility for a specific action"""
        if action_name in self.visible_actions:
            self.visible_actions[action_name] = visible
            self.save_filters()
            self.build_timeline()
            self.filter_changed.emit({
                'actions': self.visible_actions.copy(),
                'objects': self.visible_objects.copy()
            })

    def set_object_filter(self, object_name, visible):
        """Set visibility for a specific object"""
        if object_name in self.visible_objects:
            self.visible_objects[object_name] = visible
            self.save_filters()
            self.build_timeline()
            self.filter_changed.emit({
                'actions': self.visible_actions.copy(),
                'objects': self.visible_objects.copy()
            })

    def set_event_filter(self, event_name, visible):
        """Set visibility for a single composed event row."""
        if event_name in self.visible_events:
            self.visible_events[event_name] = visible
            self.save_filters()
            self.build_timeline()
            self.filter_changed.emit({
                'actions': self.visible_actions.copy(),
                'objects': self.visible_objects.copy(),
                'events': self.visible_events.copy(),
            })

    def set_all_events_visible(self, visible):
        """Set every composed event visible or hidden."""
        for event in self.visible_events:
            self.visible_events[event] = visible
        self.save_filters()
        self.build_timeline()

    def set_all_actions_visible(self, visible):
        """Set all actions visible or hidden"""
        for action in self.visible_actions:
            self.visible_actions[action] = visible
        self.save_filters()
        self.build_timeline()
        self.filter_changed.emit({
            'actions': self.visible_actions.copy(),
            'objects': self.visible_objects.copy()
        })

    def set_all_objects_visible(self, visible):
        """Set all objects visible or hidden"""
        for obj in self.visible_objects:
            self.visible_objects[obj] = visible
        self.save_filters()
        self.build_timeline()
        self.filter_changed.emit({
            'actions': self.visible_actions.copy(),
            'objects': self.visible_objects.copy()
        })
    
    def get_filtered_actions(self):
        """Get list of currently visible actions"""
        return [action for action, visible in self.visible_actions.items() if visible]
    
    def get_filtered_objects(self):
        """Get list of currently visible objects"""
        return [obj for obj, visible in self.visible_objects.items() if visible]
    
    def build_timeline(self):
        """Rebuild the timeline with waveform"""
        with repaint_trace.rebuild("build_timeline",
                                   duration=self.video_duration,
                                   pps=self.pixels_per_second):
            self._build_timeline()

    def _build_timeline(self):
        print(f"🔄 SignalTimelineScene.build_timeline() called")
        print(f"   - Waveform data: {self.waveform is not None}, length: {len(self.waveform)}")

        # Which references into the scene are still backed by a live C++ object
        # *before* clear() runs. Anything reported dangling here outlived a
        # previous rebuild, and is a crash already queued up rather than one
        # about to be caused.
        repaint_trace.note("rebuild.items_before", **repaint_trace.probe(
            self, "current_time_line", "current_time_caret",
            "_selection_rect_item", "_selection_label_item"))

        # Clear selection state — items are about to be wiped by self.clear()
        self._selection_rect_item  = None
        self._selection_label_item = None
        self._selection_active     = False

        # The playhead needs the same treatment, and used not to get it. clear()
        # deletes the C++ objects behind these two but leaves the attributes
        # pointing at the corpses, and the rebuild below repositions the playhead
        # before it returns — so every confidence adjustment reached through a
        # dead wrapper. Touching a deleted QGraphicsItem is undefined behaviour
        # rather than a defined no-op: it survived on some builds, which is why
        # this took a crash with no traceback to find. Dropping the references
        # makes set_current_time recreate the playhead instead of resurrecting it.
        self.current_time_line = None
        self.current_time_caret = None
        # Same reason: clear() deletes the lane, and a thumbnail arriving after
        # that would otherwise repaint through a dead wrapper.
        self._filmstrip_item = None
        # And the ruler's, which is where this actually killed the process:
        # repaint_trace.log has an access violation inside draw_time_markers,
        # on the loop that removes the previous pass's markers. clear() had
        # already deleted them, and the RuntimeError guard there only catches
        # the case where PySide noticed — when it doesn't, asking a corpse for
        # its scene() is undefined behaviour, and here it was fatal. Nothing
        # below needs the old list: clear() has taken every one of them.
        self._time_marker_items = []
        self._ruler_drawn = None

        # If we have a view connected, store its current transform
        views = self.views()
        old_transform = None
        old_h_scroll = None
        if views:
            view = views[0]
            old_transform = view.transform()
            old_h_scroll = view.horizontalScrollBar().value()
            QTimer.singleShot(0, views[0]._fit_vertical)
        
        # Calculate width based on video duration
        width = self.video_duration * self.pixels_per_second
        
        # The scene is sized from what the layers actually drew — see the
        # setSceneRect after them. It used to be sized from a height budget
        # computed up here, which was a second copy of the layout and drifted
        # from the first: the budget reserved a lane per *track name* (one per
        # object class, per action, per query), while the drawing collapses each
        # of those groups into a single lane. A run with a dozen detected
        # classes therefore claimed several hundred pixels that nothing was ever
        # drawn in, and _fit_vertical dutifully squashed the real lanes to fit a
        # scene that was mostly padding — rows stacked on top of each other
        # under a huge empty band, with the ruler stranded at the bottom of it.
        # Deriving the height from the drawing is the only version of this that
        # cannot drift again.
        #
        # Only the width matters while drawing (the waveform spans it), so the
        # height in this first rect is a placeholder.
        self.setSceneRect(0, 0, width, self.TOP_MARGIN)
        self.clear()
        self.bars = []

        # Start drawing below time markers
        current_y = self.TOP_MARGIN
        self.row_labels = []
        
        # Draw waveform if visible
        if self.visible_layers.get('waveform', False) and self.waveform:
            current_y = self.draw_waveform_layer(current_y, 80)

        # Composed events sit directly under the waveform.
        #
        # They used to be drawn down beside the objects, on the reasoning that
        # objects were what they were derived from. That reasoning expired when
        # rules gained signal conditions: an event can now come from the audio
        # and never touch a detection, and for those the waveform immediately
        # above is the evidence a person checks the row against. Reading a bar
        # against the curve that produced it is the whole reason to have both on
        # one timeline, and it cannot be done with eight rows in between.
        if self.visible_layers.get('events', True) and self.event_types:
            current_y = self.draw_events_layer(current_y)

        # Captured spans: what a detector saw while the file was recorded.
        if self.visible_layers.get('capture', True) and self.capture_lane.has_spans():
            current_y = self.capture_lane.draw(self, current_y)

        # Draw other layers
        # Layer 1: Transcript. Special-cased vs other layers: when toggled off
        # but a transcript exists, it's drawn *greyed* rather than hidden, so a
        # disabled transcript still reads as a ghost track on the timeline.
        if self.visible_layers.get('transcript', True):
            current_y = self.draw_transcript_layer(current_y)
        elif self.cache_data.get('transcript', {}).get('segments'):
            current_y = self.draw_transcript_layer(current_y, dimmed=True)

        # Layer 2: Actions (with better naming)
        if self.visible_layers.get('actions', True):
            current_y = self.draw_improved_actions_layer(current_y)
        
        # Layer 3: Objects (organized by class)
        if self.visible_layers.get('objects', True):
            current_y = self.draw_improved_objects_layer(current_y)

        # Layer 3.5: Visual Search Findings (LLM scans / Visual Search panel)
        if self.visible_layers.get('visual_search', True) and self.visual_findings:
            current_y = self.draw_visual_findings_layer(current_y)

        # Layer 3.7: Expressions (the face scan, one row per class)
        if self.visible_layers.get('expressions', True) and self.expressions:
            current_y = self.draw_expressions_layer(current_y)

        # Layer 4: Scenes
        if self.visible_layers.get('scenes', True):
            current_y = self.draw_scenes_layer(current_y)
        
        # Layer 5: Motion Events
        if self.visible_layers.get('motion_events', True):
            current_y = self.draw_motion_events_layer(current_y)
        
        # Layer 6: Motion Peaks
        if self.visible_layers.get('motion_peaks', True):
            current_y = self.draw_motion_peaks_layer(current_y)

        # Layer 6b: Sudden stops (movement that ends in stillness)
        if self.visible_layers.get('motion_stops', True) and self.cache_data.get('motion_stops'):
            current_y = self.draw_motion_stops_layer(current_y)
        
        # Layer 7: Audio Peaks
        if self.visible_layers.get('audio_peaks', True):
            current_y = self.draw_audio_peaks_layer(current_y)
        
        # Layer 8: Highlight Segments
        if self.visible_layers.get('highlights', True):
            current_y = self.draw_highlights_layer(current_y)

        # Layer 9: the footage itself, last so it sits nearest the edit
        # timeline below — the two then read as one continuous strip.
        if self.visible_layers.get('filmstrip', True):
            current_y = self.draw_filmstrip_layer(current_y, width)

        # Now that the lanes exist, the scene is exactly as tall as they made it,
        # plus a strip at the bottom for the ruler's labels — those hang below
        # the content, and without room reserved for them they would be painted
        # over the last lane.
        self.setSceneRect(0, 0, width, current_y + self.RULER_BAND)

        # Background last of the full-width fills, but z=-10 keeps it behind
        # everything; it has to come after the rect above, since it is sized
        # from it.
        self.draw_background()

        # Alternating lane bands behind every other row, so the tracks read as
        # lanes instead of floating in open space. Between the flat background
        # (z=-10) and the row content (z=0).
        band = QBrush(QColor(255, 255, 255, 7))
        for i, (_, y) in enumerate(self.row_labels):
            if i % 2 == 0:
                continue
            if i + 1 < len(self.row_labels):
                band_h = self.row_labels[i + 1][1] - y - self.layer_spacing
            else:
                band_h = self.layer_height
            r = self.addRect(0, y, width, band_h, QPen(Qt.PenStyle.NoPen), band)
            r.setZValue(-9)

        # Draw time markers. Afresh: a scroll during the rebuild may already
        # have drawn them, underneath everything added since.
        self._ruler_drawn = None
        self.draw_time_markers()
        # (avoid ranges are painted in drawForeground so a repaint can't drop them)

        # Restore playhead
        if hasattr(self, 'current_time_seconds'):
            self.set_current_time(self.current_time_seconds)
        
        # Restore view zoom/scroll. The view's zoom was set for the
        # pixels-per-second the scene was last drawn at, so what to keep is
        # what the view showed - pixels per second on screen. When the scene's
        # own scale has not changed, the transform is already right and is
        # left alone.
        #
        # This used to compare the new scene's width with that width divided
        # by the zoom, which differ whenever the view is zoomed at all, and
        # then multiply the zoom by itself: every rebuild squared it (0.66,
        # 0.43, 0.19, 0.03). A filter toggle, a layer, a search result or the
        # waveform arriving each rebuild, so a few of them shrank a zoomed-out
        # video to a few pixels - its bars gone from the timeline - or blew a
        # zoomed-in one past anything on it, and the wheel took dozens of
        # notches to undo it.
        if views and old_transform is not None:
            view = views[0]
            drawn_for = getattr(self, "_view_pps", None) or self.pixels_per_second
            if self.pixels_per_second > 0 and drawn_for != self.pixels_per_second:
                view.setTransform(old_transform.scale(
                    drawn_for / self.pixels_per_second, 1.0))
                view.horizontalScrollBar().setValue(old_h_scroll)
                # Zoom changed — re-pick the ruler interval for it.
                self.draw_time_markers()
        self._view_pps = self.pixels_per_second

        print(f"✅ Timeline rebuilt successfully, "
              f"{len(self.row_labels)} lanes, final height={self.sceneRect().height()}")
        self.timeline_rebuilt.emit()

    def _ensure_thumb_cache(self):
        """The shared thumbnail source for the filmstrip lane, built on demand.

        Deferred rather than built in __init__ because a scene is constructed
        before anyone knows whether the lane will be shown, and opening the
        video costs a decoder. Failure is not fatal: the lane simply draws
        placeholders, which is a better outcome than a timeline that will not
        open because a thumbnail source could not start.
        """
        if getattr(self, '_thumb_cache', None) is not None:
            return self._thumb_cache
        if not getattr(self, 'video_path', None):
            return None
        try:
            from .thumbnail_cache import ThumbnailCache
            self._thumb_cache = ThumbnailCache(self.video_path,
                                               vr_mode=self._vr_mode)
            # A frame arriving late has to repaint the strip, or it stays a
            # placeholder until something else happens to invalidate it.
            self._thumb_cache.thumbnail_ready.connect(self._on_thumbnail_ready)
        except Exception as e:
            print(f"⚠️ Filmstrip disabled — no thumbnail source: {e}")
            self._thumb_cache = None
        return self._thumb_cache

    def set_vr_mode(self, enabled: bool):
        """Show the left eye of side-by-side footage in the filmstrip.

        Two things have to move together. The cache has to crop, or the strip
        is every moment twice at half the size — and the slots have to be
        reshaped, or they stay 16:9 while the frames arriving are square, and
        the painter fills the difference with placeholder bars.
        """
        enabled = bool(enabled)
        if self._vr_mode == enabled:
            return
        self._vr_mode = enabled
        if self._thumb_cache is not None:
            self._thumb_cache.set_vr_mode(enabled)
        item = self._filmstrip_item
        if item is not None:
            try:
                item.set_aspect(self._filmstrip_aspect())
            except RuntimeError:
                # Deleted by a rebuild since it was drawn; the next one asks
                # the cache for the shape itself.
                self._filmstrip_item = None

    def _filmstrip_aspect(self) -> float:
        """Shape of the frames the strip will be drawing.

        Asked of the cache rather than remembered here, so the crop and the
        slot it is drawn into cannot disagree.
        """
        cache = self._thumb_cache
        aspect = cache.frame_aspect() if cache is not None else None
        return aspect or DEFAULT_FILMSTRIP_ASPECT

    def _on_thumbnail_ready(self, *_args):
        """Coalesce arriving frames into one repaint.

        Thumbnails land one at a time and a screenful is a few dozen, so
        repainting per frame means dozens of full-lane repaints in a second,
        each re-walking every visible slot. Collapsing them into a single
        deferred update makes the strip fill in visibly without competing with
        the interaction that is drawing it.
        """
        if getattr(self, '_filmstrip_item', None) is None:
            return
        if getattr(self, '_filmstrip_repaint_pending', False):
            return
        self._filmstrip_repaint_pending = True
        QTimer.singleShot(120, self._repaint_filmstrip)

    def _repaint_filmstrip(self):
        self._filmstrip_repaint_pending = False
        item = getattr(self, '_filmstrip_item', None)
        if item is None:
            return
        try:
            item.update()
        except RuntimeError:
            # Deleted by a rebuild's clear() between the request and the frame
            # coming back. The new lane will ask again for what it needs.
            self._filmstrip_item = None

    def draw_filmstrip_layer(self, y_pos, width):
        """Thumbnails of the whole video, as the bottom lane."""
        self.row_labels.append(("FILMSTRIP", y_pos))
        cache = self._ensure_thumb_cache()
        item = FilmstripLane(width, self.video_duration, cache,
                             height=FILMSTRIP_LANE_HEIGHT,
                             aspect=self._filmstrip_aspect())
        item.setPos(0, y_pos)
        # Under the playhead and the bars, above the background bands.
        item.setZValue(-5)
        self.addItem(item)
        self._filmstrip_item = item
        return y_pos + FILMSTRIP_LANE_HEIGHT + self.layer_spacing

    def drawForeground(self, painter, rect):
        """Paint user-marked avoid ranges on every repaint. Painting (rather than
        adding scene items) means a partial viewport update on click can never
        leave them un-drawn, and self.clear() in build_timeline can't remove them."""
        super().drawForeground(painter, rect)
        ranges = getattr(self, "avoid_ranges", None)
        if not ranges:
            return
        h = self.sceneRect().height()
        painter.save()
        painter.setPen(QPen(QColor(220, 40, 40, 200), 1))
        painter.setBrush(QColor(220, 40, 40, 55))
        painter.setFont(QFont("Arial", 9))
        for start, end in ranges:
            x = start * self.pixels_per_second
            w = max(2.0, (end - start) * self.pixels_per_second)
            painter.drawRect(QRectF(x, 0, w, h))
            painter.drawText(QPointF(x + 2, 14), "🚫")
        painter.restore()

    def draw_background(self):
        """Flat canvas. The old version stacked a vertical gradient plus its own
        fixed 5s gridlines on top of draw_time_markers' adaptive grid — two grids
        at once, and the fixed one turned into stripes when zoomed out. One flat
        fill here; the ruler owns all gridlines. z=-10 so the lane bands
        (build_timeline) can sit between the fill and the content."""
        bg = self.addRect(self.sceneRect(), QPen(Qt.PenStyle.NoPen),
                          QBrush(QColor(18, 18, 18)))
        bg.setZValue(-10)

    def set_transcript_keywords(self, keywords):
        """Set the words to mark on the TRANSCRIPT row and rebuild. When set,
        the row draws an amber marker over every spoken segment that contains a
        word, and the ◀▶ arrows step between those hits (see
        _nav_timestamps_transcript). Empty clears the marking."""
        self.transcript_keywords = [k.strip() for k in (keywords or []) if k and k.strip()]
        self.build_timeline()

    def _transcript_keyword_hit(self, text):
        kws = [k.lower() for k in getattr(self, "transcript_keywords", []) if k]
        return bool(kws) and any(k in text.lower() for k in kws)

    def draw_transcript_layer(self, y_pos, dimmed=False):
        """Draw transcript segments with improved labeling.

        `dimmed` renders the whole row greyed (used when the transcript layer is
        toggled off but data exists — a disabled/ghost track). Keyword marks are
        skipped while dimmed."""
        self.row_labels.append(("TRANSCRIPT", y_pos))

        keywords_active = bool(getattr(self, "transcript_keywords", [])) and not dimmed
        if 'transcript' in self.cache_data and self.cache_data['transcript'].get('segments'):
            for segment in self.cache_data['transcript']['segments']:
                start = segment.get('start', 0)
                end = segment.get('end', start + 1)
                text = segment.get('text', '').strip()

                if text:
                    # Calculate visual weight based on text density
                    words = len(text.split())
                    duration = max(0.1, end - start)
                    density = words / duration
                    intensity = min(10, density * 2)

                    # Disabled → flat grey; else transcript colour, dimming the
                    # non-matching segments when a keyword search is active.
                    is_hit = (not dimmed) and self._transcript_keyword_hit(text)
                    if dimmed:
                        color = QColor(120, 120, 120, 60)
                    else:
                        color = QColor(self.colors['transcript'])
                        if keywords_active and not is_hit:
                            color.setAlpha(70)

                    bar = TimelineBar(
                        start, end, y_pos, self.layer_height,
                        color, text[:30] + "..." if len(text) > 30 else text,
                        confidence=intensity,
                        metadata={'full_text': text, 'words': words}
                    )
                    self.draw_bar(bar)
                    self.bars.append(bar)

                    if is_hit:
                        # Amber marker at the top of the band over the hit.
                        x = start * self.pixels_per_second
                        tri = QPolygonF([
                            QPointF(x - 4, y_pos), QPointF(x + 4, y_pos),
                            QPointF(x, y_pos + 7),
                        ])
                        m = self.addPolygon(tri, QPen(Qt.PenStyle.NoPen),
                                            QBrush(QColor(255, 196, 0)))
                        m.setZValue(60)

        return y_pos + self.layer_height + self.layer_spacing
    
    def draw_improved_actions_layer(self, y_pos):
        """Draw action detections with organized classification and filtering"""
        self.row_labels.append(("ACTIONS", y_pos))
        
        # Group actions by type
        action_groups = defaultdict(list)
        for action in self._actions_list():
            # Apply confidence filter
            if not self.should_show_action(action):
                continue
                
            action_name = action.get('action_name') or action.get('action') or 'Unknown'
            action_name = action_name.strip().title()
            if action_name in self.visible_actions and self.visible_actions[action_name]:
                action_groups[action_name].append(action)
        
        # If no visible actions, still show the layer but empty
        if not action_groups:
            # Show filter status message
            if self.min_action_confidence > 0 or self.max_action_confidence < 1:
                text = self.addText(f"(filtered: confidence {self.min_action_confidence:.0%}-{self.max_action_confidence:.0%})",
                                   QFont("Arial", 9))
            else:
                text = self.addText("(no actions)", QFont("Arial", 9))
            text.setPos(150, y_pos + 15)
            text.setDefaultTextColor(QColor(150, 150, 150))
            return y_pos + self.layer_height + self.layer_spacing
        
        # Calculate y offset for each action type
        type_height = self.layer_height // max(1, len(action_groups))
        current_type_y = y_pos
        
        for idx, (action_type, actions) in enumerate(sorted(action_groups.items())):
            # Get color from palette
            if action_type in self.action_types:
                try:
                    color_idx = self.action_types.index(action_type)
                    color = self.action_colors[color_idx]
                except (ValueError, IndexError):
                    color = QColor(180, 220, 120)
            else:
                color = QColor(180, 220, 120)

            # Merge nearby intervals of the same type
            merged = self._merge_intervals(self._action_intervals(action_type, actions))

            for start, end, meta in merged:
                count = meta.get('merged_count', 1)
                confidence = meta.get('confidence', 0.5)
                if count > 1:
                    avg_conf = meta.get('avg_confidence', confidence)
                    bar_label = f"{action_type} x{count} ({avg_conf:.0%})"
                else:
                    bar_label = f"{action_type} ({confidence:.0%})"

                bar = TimelineBar(
                    start, end,
                    current_type_y, type_height,
                    color, bar_label,
                    confidence=confidence,
                    metadata={'type': action_type, 'confidence': confidence,
                            'merged_count': count,
                            'avg_confidence': meta.get('avg_confidence', confidence),
                            'max_confidence': meta.get('max_confidence', confidence)}
                )
                self.draw_bar(bar)
                self.bars.append(bar)

            current_type_y += type_height
        
        return y_pos + self.layer_height + self.layer_spacing
    
    @staticmethod
    def _action_intervals(action_type, actions):
        """One (start, end, meta) per detection — what the ACTIONS row merges."""
        intervals = []
        for action in actions:
            timestamp = action.get('timestamp', 0)
            intervals.append((timestamp, timestamp + 0.5, {
                'label': action_type,
                'type': action_type,
                'confidence': action.get('confidence', 0.5),
            }))
        return intervals

    def action_bar_counts(self):
        """How many bars each action category draws at the current merge gap.

        Built from the same intervals and merge as the ACTIONS row, so the
        number beside a category in the Layers panel is what the row shows.
        Hidden categories are counted too: their number says what ticking them
        would bring back. The confidence filter does apply, as it does to bars.
        """
        groups = defaultdict(list)
        for action in self._actions_list():
            if not self._action_confidence_ok(action):
                continue
            name = (action.get('action_name') or action.get('action') or 'Unknown')
            groups[name.strip().title()].append(action)
        return {name: len(self._merge_intervals(self._action_intervals(name, acts)))
                for name, acts in groups.items()}

    def draw_improved_objects_layer(self, y_pos):
        """Draw object detections organized by class with filtering"""
        self.row_labels.append(("OBJECTS", y_pos))
        
        # Group objects by class
        object_groups = defaultdict(list)
        for obj_data in self.cache_data.get('objects', []):
            # Apply confidence filter
            if not self.should_show_object(obj_data):
                continue
                
            timestamp = obj_data.get('timestamp', 0)
            for obj_name in obj_data.get('objects', []):
                if isinstance(obj_name, str):
                    obj_name = obj_name.strip().title()
                    if obj_name in self.visible_objects and self.visible_objects[obj_name]:
                        object_groups[obj_name].append((timestamp, obj_data.get('confidence', 0.5)))
        
        # If no visible objects, still show the layer but empty
        if not object_groups:
            # Show filter status message
            if self.min_object_confidence > 0 or self.max_object_confidence < 1:
                text = self.addText(f"(filtered: confidence {self.min_object_confidence:.0%}-{self.max_object_confidence:.0%})",
                                   QFont("Arial", 9))
            else:
                text = self.addText("(no objects)", QFont("Arial", 9))
            text.setPos(150, y_pos + 15)
            text.setDefaultTextColor(QColor(150, 150, 150))
            return y_pos + self.layer_height + self.layer_spacing
        
        # Calculate y offset for each object type
        type_height = self.layer_height // max(1, len(object_groups))
        current_type_y = y_pos
        
        for idx, (obj_type, detections) in enumerate(sorted(object_groups.items())):
            # Get color from palette
            if obj_type in self.object_classes:
                try:
                    color_idx = self.object_classes.index(obj_type)
                    color = self.object_colors[color_idx]
                except (ValueError, IndexError):
                    color = QColor(220, 140, 180)
            else:
                color = QColor(220, 140, 180)

            # Build intervals for this object type
            intervals = []
            for timestamp, confidence in detections:
                intervals.append((timestamp, timestamp + 0.3, {
                    'label': obj_type,
                    'type': obj_type,
                    'confidence': confidence
                }))

            # Merge nearby intervals of the same type
            merged = self._merge_intervals(intervals)

            for start, end, meta in merged:
                count = meta.get('merged_count', 1)
                confidence = meta.get('confidence', 0.5)
                if count > 1:
                    avg_conf = meta.get('avg_confidence', confidence)
                    bar_label = f"{obj_type} x{count} ({avg_conf:.0%})"
                else:
                    bar_label = f"{obj_type} ({confidence:.0%})"

                bar = TimelineBar(
                    start, end,
                    current_type_y, type_height,
                    color, bar_label,
                    confidence=confidence,
                    metadata={'type': obj_type, 'confidence': confidence,
                            'merged_count': count,
                            'avg_confidence': meta.get('avg_confidence', confidence),
                            'max_confidence': meta.get('max_confidence', confidence)}
                )
                self.draw_bar(bar)
                self.bars.append(bar)

            current_type_y += type_height
        
        return y_pos + self.layer_height + self.layer_spacing
    
    def draw_events_layer(self, y_pos):
        """Draw composition-rule events as their own group, one row per event.

        Reads the same `objects` list as the object layer — composed events have
        to live there to be scored — but shows only the names the cache marks as
        derived, which the object layer correspondingly excludes. No confidence
        filter is applied: an event is a rule either holding or not, so the
        confidence sliders (which threshold detector scores) do not apply to it.
        """
        self.row_labels.append(("EVENTS", y_pos))

        composed = self._composed_names_normalised()
        groups = defaultdict(list)
        for obj_data in self.cache_data.get('objects', []):
            timestamp = obj_data.get('timestamp', 0)
            for name in obj_data.get('objects', []):
                if not isinstance(name, str):
                    continue
                name = name.strip().title()
                if name in composed and self.visible_events.get(name, True):
                    groups[name].append(timestamp)

        if not groups:
            text = self.addText("(no composed events)", QFont("Arial", 9))
            text.setPos(150, y_pos + 15)
            text.setDefaultTextColor(QColor(150, 150, 150))
            return y_pos + self.layer_height + self.layer_spacing

        type_height = self.layer_height // max(1, len(groups))
        current_type_y = y_pos

        for event_type, timestamps in sorted(groups.items()):
            try:
                color = self.event_colors[self.event_types.index(event_type)]
            except (ValueError, IndexError):
                color = QColor(230, 170, 60)

            # Group consecutive seconds into runs. A rule is evaluated per
            # sampled second, so adjacent hits are one continuous event and
            # drawing them as separate one-second bars misrepresents it. Done
            # here rather than via _merge_intervals because that honours
            # self.merge_threshold, which is a user setting (0 = no merging) and a
            # display preference for detections — event contiguity is not
            # optional. The tolerance absorbs sampling gaps when object detection
            # ran with a frame skip coarser than one second.
            merged = []
            run_start = run_end = None
            for t in sorted(timestamps):
                if run_start is None:
                    run_start, run_end = t, t
                elif t - run_end <= self.EVENT_RUN_GAP:
                    run_end = t
                else:
                    merged.append((run_start, run_end + 1.0, {}))
                    run_start, run_end = t, t
            if run_start is not None:
                merged.append((run_start, run_end + 1.0, {}))

            # Underscores are how rules are named in YAML but read badly as a
            # label; the visibility key stays the normalised name.
            pretty = event_type.replace('_', ' ')
            for start, end, meta in merged:
                span = end - start
                bar_label = f"{pretty} ({span:.0f}s)" if span > 1.5 else pretty
                bar = TimelineBar(
                    start, end,
                    current_type_y, type_height,
                    color, bar_label,
                    confidence=1.0,
                    metadata={'type': event_type, 'composed': True,
                              'duration': span}
                )
                # draw_bar() already appends to self.bars; the other layers pair
                # it with a second append and so register every bar twice. Not
                # replicated here.
                self.draw_bar(bar)

            current_type_y += type_height

        return y_pos + self.layer_height + self.layer_spacing

    def draw_scenes_layer(self, y_pos):
        """Draw the shots, one bar each."""
        self.row_labels.append(("SHOTS", y_pos))
        
        if 'scenes' in self.cache_data:
            for i, scene in enumerate(self.cache_data['scenes']):
                start = scene.get('start', 0)
                end = scene.get('end', start + 1)
                
                # Alternate colors for scene differentiation
                scene_color = QColor(200, 200, 100)
                if i % 2 == 0:
                    scene_color = QColor(180, 180, 80)
                
                bar = TimelineBar(
                    start, end, y_pos, self.layer_height,
                    scene_color, f"Shot {i+1}",
                    metadata={'scene_index': i, 'duration': end - start}
                )
                self.draw_bar(bar)
                self.bars.append(bar)
        
        return y_pos + self.layer_height + self.layer_spacing
    
    def draw_motion_events_layer(self, y_pos):
        """Draw motion events as spikes, with optional merging"""
        self.row_labels.append(("MOTION EVENTS", y_pos))

        # Build intervals
        intervals = []
        for timestamp in self.cache_data.get('motion_events', []):
            intervals.append((timestamp, timestamp + 0.5, {'label': 'Motion'}))

        # Merge nearby intervals
        merged = self._merge_intervals(intervals)

        curve = self._motion_curve()
        self.draw_motion_envelope(y_pos, self.layer_height,
                                  self.colors['motion_events'], curve)
        strengths = [motion_curve.strength(curve, s, e) for s, e, _m in merged]
        alphas = self._motion_alphas(strengths)

        for (start, end, meta), strength, alpha in zip(merged, strengths, alphas):
            count = meta.get('merged_count', 1)
            if strength is not None:
                bar_label = (f"Motion x{count} {strength:.1f}×" if count > 1
                             else f"Motion {strength:.1f}×")
            elif count > 1:
                avg_conf = meta.get('avg_confidence', 0)
                bar_label = f"Motion x{count} ({avg_conf:.0%})"
            else:
                conf = meta.get('confidence', 0)
                bar_label = f"Motion ({conf:.0%})" if conf else "Motion"

            bar_meta = {'timestamp': start, 'merged_count': count}
            if strength is not None:
                bar_meta['strength'] = f"{strength:.1f}× video average"
            bar = TimelineBar(
                start, end,
                y_pos, self.layer_height,
                QColor(self.colors['motion_events']), bar_label,
                confidence=7,
                metadata=bar_meta,
                alpha=alpha,
            )
            self.draw_bar(bar)
            self.bars.append(bar)

        return y_pos + self.layer_height + self.layer_spacing
   
    def draw_motion_stops_layer(self, y_pos):
        """Sudden stops: movement that ends in stillness - what the peaks row
        showed before 2026-11-20 (modules/segments/motion_curve.py)."""
        self.row_labels.append(("SUDDEN STOPS", y_pos))
        merged = self._merge_intervals(
            [(float(t), float(t) + 0.5, {'label': 'Stop'})
             for t in self.cache_data.get('motion_stops', [])])
        for start, end, meta in merged:
            count = meta.get('merged_count', 1)
            bar = TimelineBar(
                start, end, y_pos, self.layer_height,
                QColor(self.colors['motion_stops']),
                f"Stop x{count}" if count > 1 else "Stop",
                confidence=9,
                metadata={'timestamp': start, 'merged_count': count,
                          'meaning': "movement that ends in stillness"},
            )
            self.draw_bar(bar)
            self.bars.append(bar)
        return y_pos + self.layer_height + self.layer_spacing

    def draw_motion_peaks_layer(self, y_pos):
        """Draw motion peaks, with optional merging"""
        self.row_labels.append(("MOTION PEAKS", y_pos))

        intervals = []
        for timestamp in self.cache_data.get('motion_peaks', []):
            intervals.append((timestamp, timestamp + 0.5, {'label': 'Peak'}))

        merged = self._merge_intervals(intervals)

        curve = self._motion_curve()
        self.draw_motion_envelope(y_pos, self.layer_height,
                                  self.colors['motion_peaks'], curve)
        back = self.MOTION_PEAK_LOOKBACK
        strengths = [motion_curve.strength(curve, max(0.0, s - back), e)
                     for s, e, _m in merged]
        alphas = self._motion_alphas(strengths)
        ranked = motion_curve.ranks(strengths, self.TOP_MOTION_PEAKS)

        for i, ((start, end, meta), strength, alpha) in enumerate(
                zip(merged, strengths, alphas)):
            count = meta.get('merged_count', 1)
            rank = ranked.get(i)
            if strength is not None:
                # No rank here: the label travels with the bar into the edit
                # timeline, where "the 2nd strongest in that video" means
                # nothing. The rank is drawn on the curve instead.
                bar_label = (f"Peak x{count} {strength:.1f}×" if count > 1
                             else f"Peak {strength:.1f}×")
            elif count > 1:
                avg_conf = meta.get('avg_confidence', 0)
                bar_label = f"Peak x{count} ({avg_conf:.0%})" if avg_conf else f"Peak x{count}"
            else:
                bar_label = "Peak"

            bar_meta = {'timestamp': start, 'merged_count': count,
                        'avg_confidence': meta.get('avg_confidence'),
                        'max_confidence': meta.get('max_confidence')}
            if strength is not None:
                bar_meta['strength'] = f"{strength:.1f}× video average"
            if rank:
                bar_meta['rank'] = f"{rank} of {len(merged)}"
                self._draw_rank_marker(curve, max(0.0, start - back), end, y_pos,
                                       self.layer_height, rank, strength)
            bar = TimelineBar(
                start, end,
                y_pos, self.layer_height,
                QColor(self.colors['motion_peaks']), bar_label,
                confidence=9,
                metadata=bar_meta,
                alpha=alpha,
            )
            self.draw_bar(bar)
            self.bars.append(bar)

        return y_pos + self.layer_height + self.layer_spacing

    def _motion_curve(self):
        """The cache's binned motion levels, or None for a cache written before
        the motion pass kept them (those rows draw exactly as they used to)."""
        curve = (self.cache_data or {}).get('motion_curve')
        if isinstance(curve, dict) and curve.get('values'):
            return curve
        return None

    def _motion_alphas(self, strengths):
        """Bar opacity per strength, weakest to strongest across the row's own
        range. None where there is no strength, so get_alpha falls back to the
        bar's confidence and an old cache looks as it always did."""
        known = [s for s in strengths if s is not None]
        if not known:
            return [None] * len(strengths)
        lo, hi = min(known), max(known)
        a_lo, a_hi = self.MOTION_ALPHA_RANGE
        span = hi - lo
        return [None if s is None
                else int(a_hi if span <= 0 else a_lo + (s - lo) / span * (a_hi - a_lo))
                for s in strengths]

    def draw_motion_envelope(self, y_pos, height, color, curve):
        """How much motion there is, as a filled shape behind a row's bars.

        The fill sits below the bars (z=-4, above the lane bands and
        filmstrip). The outline is drawn again *above* them (z=5): a peak bar
        sits exactly where the curve is highest, so with the outline behind
        it the bar hid the one part worth seeing. Both take no mouse buttons,
        and the view finds bars beneath them (see _bar_at), so presses and
        drags still reach the bar.

        Reduced to about one point per pixel with the report's max-bucket
        downsample, which keeps the spikes that a mean would smooth away. The
        dashed line is the video's average -- the 1x every bar's label is
        measured against.
        """
        if not curve or self.video_duration <= 0:
            return
        from modules.report.highlight_report import downsample

        values = curve['values']
        step = float(curve.get('step') or motion_curve.STEP)
        span_s = min(self.video_duration, len(values) * step)
        width_px = span_s * self.pixels_per_second
        if width_px <= 1:
            return
        pts = downsample(values[:int(round(span_s / step)) or 1],
                         points=max(2, int(width_px)))
        # Full height is the highest ordinary value, not a single freak bin
        # (motion_curve.display_top); anything above it is drawn clipped.
        top = motion_curve.display_top(values) or 1.0
        usable = height * 0.9
        bottom = y_pos + height
        dx = width_px / len(pts)

        points = [QPointF((i + 0.5) * dx, bottom - min(v / top, 1.0) * usable)
                  for i, v in enumerate(pts)]

        area = QPainterPath(QPointF(0, bottom))
        for pt in points:
            area.lineTo(pt)
        area.lineTo(QPointF(width_px, bottom))
        area.closeSubpath()
        fill = QColor(color)
        fill.setAlpha(55)
        item = self.addPath(area, QPen(Qt.PenStyle.NoPen), QBrush(fill))
        item.setZValue(-4)
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

        outline = QPainterPath(points[0])
        for pt in points[1:]:
            outline.lineTo(pt)
        edge = QColor(color).lighter(125)
        edge.setAlpha(230)
        line_item = self.addPath(outline, QPen(edge, 1.5), QBrush(Qt.BrushStyle.NoBrush))
        line_item.setZValue(5)
        line_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

        avg = motion_curve.mean_level(curve)
        if avg > 0:
            y_avg = bottom - min(avg / top, 1.0) * usable
            pen = QPen(QColor(255, 255, 255, 60), 1, Qt.PenStyle.DashLine)
            line = self.addLine(0, y_avg, width_px, y_avg, pen)
            line.setZValue(-4)
            line.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def _draw_rank_marker(self, curve, start, end, y_pos, height, rank, strength):
        """Where a top-ranked peak tops out: a dot on the curve at its highest
        moment, a dashed line down through its bar, and "★1 9.9×" beside the
        dot. Drawn over the bar and taking no clicks, like the outline."""
        at = motion_curve.peak_time(curve, start, end)
        level = motion_curve.level_at(curve, at)
        top = motion_curve.display_top(curve['values']) or 1.0
        x = at * self.pixels_per_second
        bottom = y_pos + height
        y = bottom - min(level / top, 1.0) * height * 0.9

        accent = QColor(255, 214, 90)
        items = [
            self.addLine(x, y, x, bottom,
                         QPen(QColor(255, 214, 90, 170), 1, Qt.PenStyle.DashLine)),
            self.addEllipse(x - 3.5, y - 3.5, 7, 7,
                            QPen(QColor(18, 18, 18), 1), QBrush(accent)),
        ]
        text = self.addText(f"★{rank} {strength:.1f}×", QFont("Arial", 7))
        text.setDefaultTextColor(accent)
        text.setPos(x + 4, max(y_pos - 4, y - 14))
        items.append(text)
        for item in items:
            item.setZValue(6)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def draw_audio_peaks_layer(self, y_pos):
        """Draw audio peaks, with optional merging"""
        self.row_labels.append(("AUDIO PEAKS", y_pos))

        intervals = []
        for timestamp in self.cache_data.get('audio_peaks', []):
            intervals.append((timestamp, timestamp + 0.5, {'label': 'Audio'}))

        merged = self._merge_intervals(intervals)

        for start, end, meta in merged:
            count = meta.get('merged_count', 1)
            if count > 1:
                avg_conf = meta.get('avg_confidence', 0)
                bar_label = f"Audio x{count} ({avg_conf:.0%})" if avg_conf else f"Audio x{count}"
            else:
                bar_label = "Audio"

            bar = TimelineBar(
                start, end,
                y_pos, self.layer_height,
                self.colors['audio_peaks'], bar_label,
                confidence=8,
                metadata={'timestamp': start, 'merged_count': count,
                        'avg_confidence': meta.get('avg_confidence'),
                        'max_confidence': meta.get('max_confidence')}
            )
            self.draw_bar(bar)
            self.bars.append(bar)

        return y_pos + self.layer_height + self.layer_spacing
    
    def draw_highlights_layer(self, y_pos):
        """Draw final highlight segments with improved labeling"""
        self.row_labels.append(("HIGHLIGHTS", y_pos))

        # Pipeline writes 'highlight_segments'; keep older keys as fallback
        segments = (
            self.cache_data.get('highlight_segments')
            or self.cache_data.get('final_segments')
            or self.cache_data.get('highlights')
            or self.cache_data.get('analysis', {}).get('final_segments')
            or []
        )

        # Parallel scores array (same order as segments) if available
        scores_meta = (
            self.cache_data.get('highlight_metadata', {}).get('segments_metadata')
            or []
        )

        if not segments:
            text = self.addText(
                "(no highlights — run highlight detection to populate)",
                QFont("Arial", 9)
            )
            text.setPos(150, y_pos + 15)
            text.setDefaultTextColor(QColor(150, 150, 150))
            return y_pos + self.layer_height + self.layer_spacing

        for i, segment in enumerate(segments):
            if isinstance(segment, dict):
                start = segment.get('start', segment.get('start_time'))
                end   = segment.get('end',   segment.get('end_time'))
                score = segment.get('score', segment.get('confidence'))
            elif isinstance(segment, (list, tuple)) and len(segment) >= 2:
                start, end = segment[0], segment[1]
                score = segment[2] if len(segment) > 2 else None
            else:
                continue

            if start is None or end is None or end <= start:
                continue

            # Pull score from the parallel metadata array if not embedded
            if score is None and i < len(scores_meta):
                score = scores_meta[i].get('score')

            duration = end - start
            if score is not None:
                label = f"Highlight {i + 1} ({duration:.1f}s, score {score:.2f})"
            else:
                label = f"Highlight {i + 1} ({duration:.1f}s)"

            bar = TimelineBar(
                start, end, y_pos, self.layer_height,
                self.colors['highlights'], label,
                confidence=10,
                # 'layer' marks this bar as a chosen clip rather than a
                # detection, which is what lets the right-click menu offer to
                # replace it.
                metadata={'index': i, 'duration': duration, 'score': score,
                          'layer': 'highlights'}
            )
            self.draw_bar(bar)
            self.bars.append(bar)

        return y_pos + self.layer_height + self.layer_spacing
    
    def draw_bar(self, bar):
        """Draw a single timeline bar with gradient and INTELLIGENTLY SCALED LABELS"""
        x = bar.start_time * self.pixels_per_second
        width = max(2, (bar.end_time - bar.start_time) * self.pixels_per_second)
        
        # Create gradient for 3D effect
        gradient = QLinearGradient(x, bar.y_position, x, bar.y_position + bar.height)
        
        color = bar.color
        color.setAlpha(bar.get_alpha())
        
        # Lighter at top, darker at bottom
        light_color = color.lighter(130)
        light_color.setAlpha(bar.get_alpha())
        
        gradient.setColorAt(0, light_color)
        gradient.setColorAt(1, color)
        
        # Create draggable item instead of regular rectangle
        bar.scene = self  # Set reference to scene
        draggable_item = DraggableTimelineBar(bar, x, width)
        self.addItem(draggable_item)
        
        # ADVANCED SCALING: Intelligently decide what to show based on available space
        if width > 2:
            # Calculate text metrics based on available width
            # The key is to scale with both width AND pixels_per_second (zoom)
            
            # Determine if this is a "high zoom" scenario (zoomed in)
            is_high_zoom = self.pixels_per_second > 80  # More detailed when zoomed in
            
            # Calculate minimum readable width based on font
            min_readable_width = 10  # Minimum width to show any text
            
            if width >= min_readable_width:
                # Create font based on available space
                font = QFont("Arial")
                
                # Scale font size based on multiple factors
                base_size = 8
                
                # Factor 1: Width scaling
                width_factor = min(1.5, width / 40)  # Normalize to 40px = factor 1
                
                # Factor 2: Zoom level scaling (more detail when zoomed in)
                zoom_factor = min(1.2, self.pixels_per_second / 70)
                
                # Factor 3: Duration scaling (longer bars can have bigger text)
                duration = bar.end_time - bar.start_time
                duration_factor = min(1.3, duration / 3)
                
                # Combine factors
                scale_factor = width_factor * zoom_factor * duration_factor
                font_size = max(6, min(12, int(base_size * scale_factor)))
                font.setPointSize(font_size)
                
                # Also consider making font bold for better visibility
                if width > 50 and zoom_factor > 0.8:
                    font.setBold(True)
                
                # Prepare label text
                label_text = bar.label
                
                # Estimate text width with this font
                fm = QFontMetrics(font)
                estimated_text_width = fm.horizontalAdvance(label_text)
                
                # If text is too wide for the bar, try to fit it
                if estimated_text_width > width * 0.9:  # Leave 10% margin
                    # Strategy 1: Try smaller font
                    smaller_font_size = max(6, font_size - 1)
                    font.setPointSize(smaller_font_size)
                    fm = QFontMetrics(font)
                    estimated_text_width = fm.horizontalAdvance(label_text)
                    
                    # Strategy 2: If still too wide, truncate
                    if estimated_text_width > width * 0.9:
                        # Calculate how many characters we can fit
                        avg_char_width = fm.horizontalAdvance("W")  # Wide character
                        max_chars = max(1, int((width * 0.8) / avg_char_width))
                        
                        if max_chars >= 3:
                            # Truncate with ellipsis
                            label_text = bar.label[:max_chars - 1] + "…"
                        elif max_chars >= 1:
                            # Just show first character
                            label_text = bar.label[0] if bar.label else "•"
                        else:
                            # Not enough space for any text
                            label_text = ""
                elif width < 20 and len(label_text) > 3:
                    # Very narrow bar - show abbreviation
                    label_text = bar.label[:2] + "…" if len(bar.label) > 2 else bar.label
                
                # Create and position text if we have something to show
                if label_text:
                    # Parented with setParentItem, not the constructor: on
                    # PySide 6.10 a parent passed to the constructor does not
                    # take ownership, so the label was deleted with its Python
                    # wrapper when this method returned and no bar had one.
                    text = BarLabel(label_text)
                    text.setParentItem(draggable_item)
                    text.setFont(font)
                    
                    # Choose text color based on bar brightness
                    bar_brightness = (color.red() + color.green() + color.blue()) / 3
                    if bar_brightness > 150:  # Light bar
                        text_color = QColor(30, 30, 30, 220)  # Dark text
                    else:
                        text_color = QColor(255, 255, 255, 220)  # Light text
                    
                    text.setDefaultTextColor(text_color)
                    
                    # Center text in bar
                    text_rect = text.boundingRect()
                    text_x = (width - text_rect.width()) / 2
                    text_y = (bar.height - text_rect.height()) / 2
                    
                    # Ensure text stays within bar bounds
                    text_x = max(1, min(text_x, width - text_rect.width() - 1))
                    text_y = max(1, min(text_y, bar.height - text_rect.height() - 1))
                    
                    text.setPos(text_x, text_y)
                    
                    # Always add comprehensive tooltip
                    self.add_bar_tooltip(bar, draggable_item, text)
                else:
                    # Bar too small for text, just add tooltip
                    self.add_bar_tooltip(bar, draggable_item)
            else:
                # Bar too small for any text, just add tooltip
                self.add_bar_tooltip(bar, draggable_item)
        else:
            # Extremely narrow bar (just a line), only tooltip
            self.add_bar_tooltip(bar, draggable_item)
        
        # Store reference to bar for hit testing
        bar.graphics_rect = draggable_item
        
        # Store in bars list
        self.bars.append(bar)

    def add_bar_tooltip(self, bar, draggable_item, text_item=None):
        """Add comprehensive tooltip to bar and text item"""
        # Create detailed tooltip
        duration = bar.end_time - bar.start_time
        tooltip_lines = [
            f"Label: {bar.label}",
            f"Time: {bar.start_time:.2f}s - {bar.end_time:.2f}s",
            f"Duration: {duration:.2f}s"
        ]
        
        # Add confidence if available
        if bar.confidence is not None:
            if bar.confidence <= 1.0:
                tooltip_lines.append(f"Confidence: {bar.confidence:.0%}")
            else:
                tooltip_lines.append(f"Confidence: {bar.confidence:.1f}/10")
        
        # Add metadata
        if bar.metadata:
            for key, value in bar.metadata.items():
                tooltip_lines.append(f"{key}: {value}")
            # A composed event is only as clear as its name: say what its rule
            # checked (modules/rules/rule_explain.py).
            if bar.metadata.get('composed'):
                try:
                    from modules.rules.rule_explain import explain_event
                    why = explain_event(bar.metadata.get('type'))
                except Exception:  # noqa: BLE001 - a tooltip never breaks drawing
                    why = []
                if why:
                    tooltip_lines += [""] + why
                # ...and what those conditions read over this bar's seconds.
                try:
                    from modules.rules import rule_evidence
                    run = rule_evidence.for_bar(
                        (self.cache_data or {}).get('composed_evidence'),
                        bar.metadata.get('type'), bar.start_time, bar.end_time)
                    if run:
                        tooltip_lines += [""] + rule_evidence.describe(run)
                except Exception:  # noqa: BLE001
                    pass
        
        tooltip = "\n".join(tooltip_lines)
        
        # Set tooltip on draggable item
        draggable_item.setToolTip(tooltip)
        
        # Also set on text item if provided
        if text_item:
            text_item.setToolTip(tooltip)

            
    # "Nice" intervals in seconds — labels/gridlines always land on one of these
    # so the axis stays readable at any zoom level.
    _NICE_INTERVALS = (
        1, 2, 5, 10, 15, 30,
        60, 120, 300, 600, 900, 1800,
        3600, 7200, 10800, 21600, 43200, 86400,
    )

    def _nice_interval(self, min_seconds):
        """Smallest 'nice' interval >= min_seconds (falls back to the largest)."""
        for iv in self._NICE_INTERVALS:
            if iv >= min_seconds:
                return iv
        return self._NICE_INTERVALS[-1]

    #: On-screen gap between the bottom of the timeline and the top of a time
    #: label, in viewport pixels. Big enough for the 9pt Consolas glyphs the
    #: ruler draws, so the text sits inside the band rather than across its edge.
    LABEL_BAND_PX = 20.0

    @staticmethod
    def _format_time_label(second):
        """H:MM:SS once we're past an hour, MM:SS otherwise."""
        return clock(int(second))

    def draw_time_markers(self):
        """Draw the time ruler. The interval adapts to the *effective* zoom
        (scene pixels-per-second × the view's horizontal scale) so labels never
        collide when zoomed out, and the labels ignore the view transform so the
        horizontal-only zoom can't squish the glyphs together.

        Two things keep this cheap, because it runs on every wheel step and a
        mark is a scene item. It draws only the stretch the view can reach
        without the ruler being asked again - what is on screen and as much
        again to either side - and it does nothing at all when what is drawn is
        still right. It used to redraw the whole video's marks each time: on a
        76-minute film that was 1,800 labels and 4,300 lines, 210 ms of every
        wheel step, for a view showing two dozen of them."""
        plan = self._ruler_plan()
        if (plan is not None and getattr(self, "_time_marker_items", None)
                and getattr(self, "_ruler_drawn", None) is not None):
            drawn = self._ruler_drawn
            if (drawn["look"] == plan["look"] and drawn["first"] <= plan["need"][0]
                    and drawn["last"] >= plan["need"][1]):
                return

        # Remove markers from a previous pass (this method is re-run on zoom).
        # build_timeline's self.clear() may have already deleted the underlying
        # C++ objects, leaving these refs dangling — hence the guard.
        for item in getattr(self, "_time_marker_items", []):
            try:
                if item.scene() is self:
                    self.removeItem(item)
            except RuntimeError:
                pass  # C++ object already deleted by clear()
        self._time_marker_items = []
        self._ruler_drawn = None
        if plan is None:
            return

        label_iv, minor_iv = plan["label_iv"], plan["minor_iv"]
        h, label_y = plan["h"], plan["label_y"]
        first, last = plan["first"], plan["last"]

        # Minor gridlines (skip the ones that coincide with a label line).
        # Solid faint hairlines — the old dashes added a lot of visual noise
        # over a dark canvas.
        minor_pen = QPen(QColor(255, 255, 255, 14), 0, Qt.PenStyle.SolidLine)
        minor_pen.setCosmetic(True)  # stay 1px regardless of horizontal zoom
        second = (first // minor_iv) * minor_iv
        while second <= last:
            if second % label_iv != 0:
                x = second * self.pixels_per_second
                line = self.addLine(x, 0, x, h, minor_pen)
                self._time_marker_items.append(line)
            second += minor_iv

        # Major gridlines + labels.
        major_pen = QPen(QColor(255, 255, 255, 34), 0, Qt.PenStyle.SolidLine)
        major_pen.setCosmetic(True)
        second = (first // label_iv) * label_iv
        while second <= last:
            x = second * self.pixels_per_second
            line = self.addLine(x, 0, x, h, major_pen)
            self._time_marker_items.append(line)

            text = self.addText(self._format_time_label(second), QFont("Consolas", 9))
            text.setDefaultTextColor(QColor(150, 150, 150))
            # Constant on-screen size + anchored at x so the zoom can't distort it.
            text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            text.setPos(x, label_y)
            self._time_marker_items.append(text)
            second += label_iv
        self._ruler_drawn = plan

    def _ruler_plan(self):
        """What the ruler should be for the view as it stands, or None when
        there is nothing to draw: its intervals and heights ("look"), the
        seconds the view shows now ("need"), and the stretch worth drawing."""
        import math

        if self.video_duration <= 0:
            return None

        # Effective on-screen pixels per second = scene scale × view horizontal scale.
        views = self.views()
        m11 = views[0].transform().m11() if views else 1.0
        m22 = views[0].transform().m22() if views else 1.0
        eff_pps = self.pixels_per_second * (m11 or 1.0)
        if eff_pps <= 0:
            return None

        # Aim for ~80px between labels and ~12px between minor gridlines.
        label_iv = self._nice_interval(80.0 / eff_pps)
        minor_iv = self._nice_interval(12.0 / eff_pps)
        # Keep minors a clean subdivision of labels, and never denser than labels.
        if minor_iv >= label_iv:
            minor_iv = label_iv

        h = self.sceneRect().height()
        duration = int(self.video_duration)

        # Where the labels sit above the bottom edge. They ignore the view
        # transform, so their glyphs stay ~16px tall however the scene is
        # scaled vertically — but the position anchoring them is a scene
        # coordinate, which does scale. A fixed scene offset therefore shrinks
        # on screen as the view squashes the scene (many lanes in a short view,
        # which is exactly a freshly opened window), until the text hangs off
        # the bottom and is drawn cut in half. Convert the on-screen band into
        # scene units so the gap is what it looks like, at any scale.
        label_offset = self.LABEL_BAND_PX / (m22 or 1.0)
        label_y = max(0.0, h - min(label_offset, h))

        # The whole video where there is no view to say otherwise.
        first, last, need = 0, duration, (0, duration)
        shown = self._seconds_in_view(views)
        if shown is not None:
            reach = shown[1] - shown[0]
            need = (max(0, int(shown[0])), min(duration, int(math.ceil(shown[1]))))
            first = max(0, int(shown[0] - reach))
            last = min(duration, int(math.ceil(shown[1] + reach)))
        return {
            "look": (label_iv, minor_iv, round(label_y, 3), round(h, 3),
                     self.pixels_per_second, duration),
            "label_iv": label_iv, "minor_iv": minor_iv, "h": h, "label_y": label_y,
            "need": need, "first": first, "last": last,
        }

    def _seconds_in_view(self, views):
        """(from, to) in seconds of what the first view shows, or None."""
        if not views or self.pixels_per_second <= 0:
            return None
        try:
            view = views[0]
            shown = view.mapToScene(view.viewport().rect()).boundingRect()
        except RuntimeError:
            return None
        if shown.width() <= 0:
            return None
        return (shown.left() / self.pixels_per_second,
                shown.right() / self.pixels_per_second)

    def set_zoom(self, zoom_level):
        """Change zoom level (pixels per second)"""
        self.pixels_per_second = zoom_level
        self.build_timeline()
    
    def _holds(self, item) -> bool:
        """True if `item` is alive and in this scene.

        The scene's own items, like the playhead, outlive nothing: a rebuild's
        clear() deletes them under any reference still held. This asks the
        wrapper whether its C++ object is alive before touching it, then asks
        the item which scene it is in. The old test, `item in self.items()`,
        listed every item in the scene to answer the same question; with a
        film's worth of shots that was 4,000 items on every playback tick and
        every mouse move of a range drag.
        """
        if item is None:
            return False
        try:
            from shiboken6 import isValid
            if not isValid(item):
                return False
            return item.scene() is self
        except Exception:
            return False

    def set_current_time(self, seconds):
        """Set current time indicator — moves existing line instead of recreating"""
        self.current_time_seconds = seconds
        # Ten call sites move the playhead — playback ticks, seeks, clip jumps,
        # arrow navigation. Anything that renders relative to "where am I now"
        # has to hear about all of them, so it is announced once from here
        # rather than remembered at each caller.
        self.current_time_changed.emit(float(seconds))
        
        x = seconds * self.pixels_per_second
        x = max(0, min(x, self.sceneRect().width() - 1))
        h = self.sceneRect().height()
        
        # Silent on the happy path — this runs on every playback tick. But
        # `current_time_line` is not among the references build_timeline resets,
        # so after a rebuild's clear() it can point at a deleted C++ object, and
        # the membership test below is the first thing to touch it. Recording
        # the state *first* means the breadcrumb is already on disk even when
        # that touch is what ends the process.
        _items = repaint_trace.probe(self, "current_time_line", "current_time_caret")
        if any(state == "dangling" for state in _items.values()):
            repaint_trace.note("playhead.stale_item", seconds=seconds, **_items)

        # Move existing line or create if missing. None is now an expected state
        # rather than an absent attribute — build_timeline drops the reference
        # when it wipes the scene — so test for it directly.
        if self._holds(getattr(self, 'current_time_line', None)):
            self.current_time_line.setLine(x, 0, x, h)
            self.current_time_caret.setPos(x, 0)
        else:
            # Solid cosmetic hairline + caret cap: the modern editor playhead.
            # (The old 2px dashed red line read as another gridline.)
            line_pen = QPen(QColor(255, 70, 70, 230), 0, Qt.PenStyle.SolidLine)
            line_pen.setCosmetic(True)   # 1px at any horizontal zoom
            self.current_time_line = self.addLine(x, 0, x, h, line_pen)
            self.current_time_line.setZValue(100)

            # Caret at the top edge. ItemIgnoresTransformations keeps its shape
            # under the horizontal-only zoom (a plain polygon would smear).
            caret = QPolygonF([QPointF(-5.0, 0.0), QPointF(5.0, 0.0), QPointF(0.0, 7.0)])
            self.current_time_caret = self.addPolygon(
                caret, QPen(Qt.PenStyle.NoPen), QBrush(QColor(255, 70, 70, 230)))
            self.current_time_caret.setFlag(
                QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            self.current_time_caret.setZValue(101)
            self.current_time_caret.setPos(x, 0)

    def update_selection_rect(self, start_time: float, end_time: float):
        """
        Draw or update the blue selection highlight while the user is dragging.
        Called on every mouse-move during a range drag.
        """
        t0 = min(start_time, end_time)
        t1 = max(start_time, end_time)

        self._selection_start_time = t0
        self._selection_end_time   = t1

        x0     = t0 * self.pixels_per_second
        width  = max(2.0, (t1 - t0) * self.pixels_per_second)
        height = self.sceneRect().height()

        if self._holds(self._selection_rect_item):
            self._selection_rect_item.setRect(x0, 0, width, height)
        else:
            pen   = QPen(QColor(47, 129, 247, 200), 1.5)
            brush = QBrush(QColor(47, 129, 247, 40))
            self._selection_rect_item = self.addRect(x0, 0, width, height, pen, brush)
            self._selection_rect_item.setZValue(90)

        self._update_selection_label(t0, t1, x0)

    def _update_selection_label(self, t0: float, t1: float, x0: float):
        """Update the time-range label that floats above the selection rect."""
        def fmt(t):
            return clock(t, 2)

        duration = t1 - t0
        text = f"{fmt(t0)} → {fmt(t1)}  ({duration:.2f}s)  — drag to add"

        font = QFont("Consolas", 9, QFont.Weight.Bold)

        if self._holds(self._selection_label_item):
            self._selection_label_item.setPlainText(text)
            self._selection_label_item.setPos(x0 + 4, 2)
        else:
            self._selection_label_item = self.addText(text, font)
            self._selection_label_item.setDefaultTextColor(QColor(90, 160, 250))
            self._selection_label_item.setPos(x0 + 4, 2)
            self._selection_label_item.setZValue(91)

    def finalise_selection(self):
        """
        Called on mouse-release after a range drag.
        Keeps the selection rect visible and marks it as ready to drag.
        Returns (start, end) if the selection is valid, else None.
        """
        t0 = self._selection_start_time
        t1 = self._selection_end_time

        if t0 is None or t1 is None or abs(t1 - t0) < 0.3:
            # Too short — discard silently
            self.clear_selection()
            return None

        # Make the rect visually distinct ("ready to drag")
        if self._holds(self._selection_rect_item):
            # Brighter border, slightly more opaque fill
            self._selection_rect_item.setPen(QPen(QColor(47, 129, 247, 255), 2))
            self._selection_rect_item.setBrush(QBrush(QColor(47, 129, 247, 60)))

        # Update label to show drag hint
        x0 = min(t0, t1) * self.pixels_per_second
        self._update_selection_label(min(t0, t1), max(t0, t1), x0)

        self._selection_active = True
        return (min(t0, t1), max(t0, t1))

    def clear_selection(self):
        """Remove the selection overlay entirely."""
        for attr in ('_selection_rect_item', '_selection_label_item'):
            item = getattr(self, attr, None)
            if self._holds(item):
                try:
                    self.removeItem(item)
                except RuntimeError:
                    pass
            setattr(self, attr, None)

        self._selection_start_time = None
        self._selection_end_time   = None
        self._selection_active     = False

    def selection_rect_contains(self, scene_pos) -> bool:
        """
        Returns True if scene_pos is inside the current selection rect.
        Used by SignalTimelineView to decide whether a press starts a DnD
        or clears the selection.
        """
        if not self._selection_active:
            return False
        if not self._holds(self._selection_rect_item):
            return False
        return self._selection_rect_item.contains(
            self._selection_rect_item.mapFromScene(scene_pos)
        )
       
    def set_action_confidence_filter(self, min_conf, max_conf=1.0):
        self.min_action_confidence = max(0.0, min(min_conf, 1.0))
        self.max_action_confidence = min(1.0, max(max_conf, 0.0))
        repaint_trace.note("filter.action_confidence",
                           min=self.min_action_confidence,
                           max=self.max_action_confidence)
        self.save_filters()
        self.build_timeline()

    def set_object_confidence_filter(self, min_conf, max_conf=1.0):
        self.min_object_confidence = max(0.0, min(min_conf, 1.0))
        self.max_object_confidence = min(1.0, max(max_conf, 0.0))
        repaint_trace.note("filter.object_confidence",
                           min=self.min_object_confidence,
                           max=self.max_object_confidence)
        self.save_filters()
        self.build_timeline()

    def _filters_path(self):
        try:
            from modules.system.app_paths import user_data_dir
            import os
            return os.path.join(user_data_dir(), "timeline_filters.json")
        except Exception:
            return None

    def save_filters(self):
        path = self._filters_path()
        if not path:
            return
        data = {
            "min_action_confidence": self.min_action_confidence,
            "max_action_confidence": self.max_action_confidence,
            "min_object_confidence": self.min_object_confidence,
            "max_object_confidence": self.max_object_confidence,
            "visible_actions": self.visible_actions,
            "visible_objects": self.visible_objects,
            "visible_events": self.visible_events,
            "visible_expressions": self.visible_expressions,
            # Only the layers someone ticked or unticked: an empty layer starts
            # hidden, and saving that would keep it hidden once it has data.
            "visible_layers": self.chosen_layers,
        }
        # Rows not in view now keep the choice the file had for them.
        for key, current in (("visible_actions", self.visible_actions),
                             ("visible_objects", self.visible_objects),
                             ("visible_events", self.visible_events)):
            data[key] = {**getattr(self, "_saved_rows", {}).get(key.split("_", 1)[1], {}),
                         **current}
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"⚠️ Could not save timeline filters: {e}")

    def load_filters(self):
        path = self._filters_path()
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.min_action_confidence = float(data.get("min_action_confidence", 0.0))
            self.max_action_confidence = float(data.get("max_action_confidence", 1.0))
            self.min_object_confidence = float(data.get("min_object_confidence", 0.0))
            self.max_object_confidence = float(data.get("max_object_confidence", 1.0))
            # Restore visibility only for types present in the current data
            saved_actions = data.get("visible_actions", {})
            for k in self.visible_actions:
                if k in saved_actions:
                    self.visible_actions[k] = bool(saved_actions[k])
            saved_objects = data.get("visible_objects", {})
            for k in self.visible_objects:
                if k in saved_objects:
                    self.visible_objects[k] = bool(saved_objects[k])
            saved_events = data.get("visible_events", {})
            for k in self.visible_events:
                if k in saved_events:
                    self.visible_events[k] = bool(saved_events[k])
            # Kept whole: the scan is loaded separately and may name its
            # classes only after this runs.
            self.visible_expressions.update(
                {str(k): bool(v) for k, v in (data.get("visible_expressions") or {}).items()})
            # The rows a later reload may bring (events after the rules run,
            # classes after a detection pass) take these instead of "shown".
            self._saved_rows = {
                kind: {str(k): bool(v) for k, v in (data.get(f"visible_{kind}") or {}).items()}
                for kind in ("actions", "objects", "events")}
            self.chosen_layers.update(
                {str(k): bool(v) for k, v in (data.get("visible_layers") or {}).items()})
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"⚠️ Could not load timeline filters: {e}")
    
    def should_show_action(self, action_data):
        action_name = action_data.get('action_name') or action_data.get('action') or 'Unknown'
        action_name = action_name.strip().title()
        if not self.visible_actions.get(action_name, True):
            return False
        return self._action_confidence_ok(action_data)

    def _action_confidence_ok(self, action_data):
        confidence = action_data.get('confidence')
        if confidence is not None:
            if confidence > 1.0:
                confidence = confidence / 10.0
            if confidence < self.min_action_confidence or confidence > self.max_action_confidence:
                return False
        return True
    
    def should_show_object(self, obj_data):
        objects = obj_data.get('objects', [])
        for obj_name in objects:
            if isinstance(obj_name, str):
                obj_name = obj_name.strip().title()
                if obj_name in self.visible_objects and self.visible_objects[obj_name]:
                    confidence = obj_data.get('confidence')
                    if confidence is not None:
                        if confidence > 1.0:
                            confidence = confidence / 10.0
                        if confidence >= self.min_object_confidence and confidence <= self.max_object_confidence:
                            return True
                    else:
                        return True
        return False

# ─────────────────────────────────────────────────────────────────
    # Visual Search Findings — public API
    # ─────────────────────────────────────────────────────────────────
    def _extract_visual_findings(self):
        """Load visual_findings from cache and register unique queries."""
        findings = self.cache_data.get('visual_findings', []) or []
        self.visual_findings = list(findings)
        queries = {f.get('query', '').strip() for f in self.visual_findings}
        queries.discard('')
        self.visual_queries = sorted(queries)
        self.visible_visual_queries = {q: True for q in self.visual_queries}

    def _query_color(self, query: str) -> QColor:
        """Deterministic color per search query (stable across sessions)."""
        import hashlib
        h = int(hashlib.md5(query.encode('utf-8')).hexdigest(), 16) % 360
        return QColor.fromHsv(h, 200, 235, 255)

    def _rebuild_group_order_for_visual(self):
        """Refresh visual_search tracks in group_order with current queries."""
        for i, (name, tracks) in enumerate(self.group_order):
            if name == 'visual_search':
                self.group_order[i] = (
                    'visual_search',
                    [f"Search: {q}" for q in self.visual_queries]
                )
                return

    def add_visual_findings(self, findings: list, rebuild: bool = True):
        """
        Append findings from a scan. Each finding is a dict:
            {timestamp, query, confidence, model?, scan_id?}
        Auto-registers new queries. Updates cache_data so the window's
        save_visual_findings_to_cache() picks them up.
        """
        if not findings:
            return

        for f in findings:
            if 'timestamp' not in f:
                continue
            f.setdefault('confidence', 1.0)
            f.setdefault('query', 'unknown')
            f.setdefault('model', '')
            f.setdefault('scan_id', '')
            self.visual_findings.append(f)

        # Refresh query registry
        queries = {f.get('query', '').strip() for f in self.visual_findings}
        queries.discard('')
        new_queries = queries - set(self.visual_queries)
        self.visual_queries = sorted(queries)
        for q in new_queries:
            self.visible_visual_queries[q] = True

        self._rebuild_group_order_for_visual()
        self.cache_data['visual_findings'] = self.visual_findings

        if rebuild:
            # Debounced: a live scan pushes findings one-at-a-time (see
            # llm_chat_widget._on_frame_analyzed). Rebuilding synchronously per
            # hit redraws the whole scene — including the waveform point-by-point
            # — hundreds of times. Coalesce bursts into a single rebuild instead.
            self._schedule_rebuild()

    def _schedule_rebuild(self, delay_ms: int = 150):
        """Coalesce rapid rebuild requests into one build_timeline().

        Each call restarts a single-shot timer, so a burst of streaming updates
        (e.g. 200 visual-search hits arriving back-to-back) triggers just one
        repaint after the burst settles, rather than one per update. A lone call
        still rebuilds after the short delay — imperceptible for one-off adds."""
        timer = getattr(self, '_rebuild_timer', None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self.build_timeline)
            self._rebuild_timer = timer
        timer.start(delay_ms)  # restart → debounce

    def clear_visual_findings(self, query: str | None = None,
                              scan_id: str | None = None,
                              rebuild: bool = True):
        """
        Clear findings. No args = all. With query/scan_id = filtered clear.
        """
        if query is None and scan_id is None:
            self.visual_findings.clear()
            self.visual_queries = []
            self.visible_visual_queries.clear()
        else:
            def drop(f):
                if query is not None and f.get('query') == query:
                    return True
                if scan_id is not None and f.get('scan_id') == scan_id:
                    return True
                return False
            self.visual_findings = [f for f in self.visual_findings if not drop(f)]
            remaining = {f.get('query', '').strip() for f in self.visual_findings}
            remaining.discard('')
            self.visual_queries = sorted(remaining)
            # Keep each survivor's show/hide state — removing one query must not
            # silently un-hide the others. Default new/unknown queries to visible.
            self.visible_visual_queries = {
                q: self.visible_visual_queries.get(q, True) for q in self.visual_queries
            }

        self._rebuild_group_order_for_visual()
        self.cache_data['visual_findings'] = self.visual_findings

        if rebuild:
            self.build_timeline()

    def get_visual_findings(self, query: str | None = None) -> list:
        """Return findings (optionally filtered by query)."""
        if query is None:
            return list(self.visual_findings)
        return [f for f in self.visual_findings if f.get('query') == query]

    def set_visual_query_filter(self, query: str, visible: bool,
                                rebuild: bool = True):
        """Show/hide a specific search query row."""
        if query in self.visible_visual_queries:
            self.visible_visual_queries[query] = visible
            if rebuild:
                self.build_timeline()

    def set_visual_confidence_filter(self, min_c: float, max_c: float = 1.0):
        """Confidence range for visual findings."""
        self.min_visual_confidence = max(0.0, min(min_c, 1.0))
        self.max_visual_confidence = min(1.0, max(max_c, 0.0))
        self.build_timeline()

    # ─────────────────────────────────────────────────────────────────
    # Visual Search Findings — rendering
    # ─────────────────────────────────────────────────────────────────
    def draw_visual_findings_layer(self, y_pos):
        """Draw visual search findings: one row per query, merged into intervals."""
        self.row_labels.append(("VISUAL SEARCH", y_pos))

        # Group findings by query, applying filters
        query_groups = defaultdict(list)
        for f in self.visual_findings:
            query = f.get('query', '').strip()
            if not query:
                continue
            if not self.visible_visual_queries.get(query, True):
                continue
            conf = f.get('confidence', 0)
            if conf < self.min_visual_confidence or conf > self.max_visual_confidence:
                continue
            query_groups[query].append(f)

        # Empty state
        if not query_groups:
            msg = ("(no visual search results — search via the Visual Search "
                   "panel or ask the LLM Assistant)") if not self.visual_findings \
                  else "(visual findings filtered out)"
            text = self.addText(msg, QFont("Arial", 9))
            text.setPos(150, y_pos + 15)
            text.setDefaultTextColor(QColor(150, 150, 150))
            return y_pos + self.layer_height + self.layer_spacing

        # One row per query
        query_height = self.layer_height // max(1, len(query_groups))
        current_y = y_pos
        half_win = 0.75  # seconds around each frame hit → 1.5s baseline bar

        for query in sorted(query_groups.keys()):
            findings = query_groups[query]
            color = self._query_color(query)

            # Build per-finding intervals, then merge
            intervals = []
            for f in findings:
                ts = f.get('timestamp', 0)
                conf = f.get('confidence', 0.5)
                intervals.append((
                    max(0, ts - half_win),
                    min(self.video_duration, ts + half_win),
                    {
                        'label': query,
                        'confidence': conf,
                        'frame_timestamp': ts,
                        'model': f.get('model', ''),
                        'scan_id': f.get('scan_id', ''),
                    }
                ))

            merged = self._merge_intervals(intervals, threshold=self.visual_merge_gap)

            for start, end, meta in merged:
                count = meta.get('merged_count', 1)
                max_conf = meta.get('max_confidence', meta.get('confidence', 0))
                avg_conf = meta.get('avg_confidence', max_conf)

                if count > 1:
                    bar_label = f"🔍 {query} ×{count} ({max_conf:.0%})"
                else:
                    bar_label = f"🔍 {query} ({max_conf:.0%})"

                bar = TimelineBar(
                    start, end,
                    current_y, query_height,
                    color, bar_label,
                    confidence=max_conf,
                    metadata={
                        'type': 'visual_search',
                        'query': query,
                        'merged_count': count,
                        'avg_confidence': avg_conf,
                        'max_confidence': max_conf,
                        'model': meta.get('model', ''),
                    }
                )
                self.draw_bar(bar)
                self.bars.append(bar)

            current_y += query_height

        return y_pos + self.layer_height + self.layer_spacing

    # ─────────────────────────────────────────────────────────────────
    # Expressions (face scan) rows
    # ─────────────────────────────────────────────────────────────────
    def _load_expressions(self):
        """Read this video's face scan, if one has been run."""
        if not self.video_path:
            return
        try:
            from modules.vision.face_scan import cache_path_for, load
            self.expressions = load(cache_path_for(self.video_path)) or {}
        except Exception as e:
            print(f"⚠️ expressions layer: face scan not loaded: {e}")
            self.expressions = {}

    def set_expressions(self, seconds, rebuild=True):
        """Replace the scan (after an on-demand run) and redraw."""
        self.expressions = {int(k): v for k, v in (seconds or {}).items()}
        if rebuild:
            self.build_timeline()

    def _expression_runs(self):
        """``{label: [(start, end, meta)]}`` in the classifier's own order.

        One sample is one second, so a hit is drawn a second wide and hits
        closer than the merge gap become one bar: an expression that holds for
        ten seconds is one thing to look at, not ten.
        """
        from modules.vision.face_emotions import EMOTION_LABELS

        by_label = defaultdict(list)
        for sec, value in self.expressions.items():
            label = str((value or {}).get('label') or '')
            if not label:
                continue
            start = float(sec)
            by_label[label].append((
                start, min(float(self.video_duration), start + 1.0),
                {'label': label,
                 'confidence': float((value or {}).get('confidence') or 0.0)}))
        order = [l for l in EMOTION_LABELS if l in by_label]
        order += sorted(l for l in by_label if l not in EMOTION_LABELS)
        return {label: self._merge_intervals(by_label[label],
                                             threshold=self.expression_merge_gap)
                for label in order}

    def _nav_timestamps_expressions(self):
        """Bar starts, neutral left out: ◀ ▶ step through the moments a face
        shows something, and neutral is most of any scan."""
        runs = self._shown_expression_runs()
        named = [label for label in runs if label != 'neutral'] or list(runs)
        return sorted(start for label in named for start, _e, _m in runs[label])

    def _shown_expression_runs(self):
        """``_expression_runs`` without the classes hidden in the Layers panel."""
        return {label: merged for label, merged in self._expression_runs().items()
                if self.visible_expressions.get(label, True)}

    def expression_seconds(self) -> dict:
        """``{label: seconds}`` the scan read each class, in display order."""
        counts: dict = {}
        for label in self._expression_runs():
            counts[label] = 0
        for value in self.expressions.values():
            label = str((value or {}).get('label') or '')
            if label in counts:
                counts[label] += 1
        return counts

    def expression_moments(self) -> dict:
        """``{label: bars}`` - the moments ◀ ▶ step through for each class, so
        the number beside a class in the Layers panel is the arrows' count."""
        return {label: len(merged) for label, merged in self._expression_runs().items()}

    def set_expression_filter(self, label, visible):
        """Show or hide one expression class's row."""
        self.visible_expressions[label] = bool(visible)
        self.save_filters()
        self.build_timeline()

    def set_all_expressions_visible(self, visible):
        for label in self._expression_runs():
            self.visible_expressions[label] = bool(visible)
        self.save_filters()
        self.build_timeline()

    def draw_expressions_layer(self, y_pos):
        """One row per expression class the scan found."""
        self.row_labels.append(("EXPRESSIONS", y_pos))
        runs = self._shown_expression_runs()
        if not runs:
            return y_pos + self.layer_height + self.layer_spacing

        row_height = self.layer_height // max(1, len(runs))
        current_y = y_pos
        for label, merged in runs.items():
            color = self.expression_colors.get(label) or self._query_color(label)
            for start, end, meta in merged:
                count = meta.get('merged_count', 1)
                max_conf = meta.get('max_confidence', meta.get('confidence', 0))
                bar_label = (f"{label} ×{count} ({max_conf:.0%})" if count > 1
                             else f"{label} ({max_conf:.0%})")
                bar = TimelineBar(
                    start, end,
                    current_y, row_height,
                    color, bar_label,
                    confidence=max_conf,
                    # query=label so the generic row menu reads "Add all “<label>”"
                    metadata={'type': 'expression', 'query': label,
                              'merged_count': count,
                              'avg_confidence': meta.get('avg_confidence', max_conf),
                              'max_confidence': max_conf},
                )
                self.draw_bar(bar)   # also records it in self.bars
            current_y += row_height

        return y_pos + self.layer_height + self.layer_spacing

# How far the wheel zooms. Out: until the whole video fills the view, and no
# further - past that the timeline only shrinks into empty space and the next
# zoom in takes a dozen notches to get back. In: until a second is this many
# screen pixels - a 25 fps frame is then 40 px and a 50 ms waveform bin 50 px;
# deeper than that shows nothing the media has.
MAX_PX_PER_SECOND = 1000.0


def clamp_zoom(current_pps: float, factor: float, view_width: float,
               duration: float, max_pps: float = MAX_PX_PER_SECOND) -> float:
    """The zoom factor to apply instead of ``factor``, so the effective
    pixels per second stays between the whole video in ``view_width`` and
    ``max_pps``. 1.0 means: already at the limit, do nothing."""
    if current_pps <= 0:
        return factor
    lo = view_width / duration if duration > 0 and view_width > 0 else 0.0
    hi = max(max_pps, lo)
    wanted = min(hi, max(lo, current_pps * factor))
    # Moving away from a limit is always allowed, even from outside it.
    if (factor > 1 and current_pps >= hi) or (factor < 1 and current_pps <= lo):
        return 1.0
    return wanted / current_pps


class SignalTimelineView(QGraphicsView):
    """Custom view with smooth zooming and panning"""

    # A lane may be scaled down to fit the viewport, but not into a smear. The
    # row names are painted in the gutter beside the timeline at a fixed font
    # size, so they do not shrink along with the lanes they label: past a
    # certain pitch they simply overlap each other, and the timeline becomes
    # unreadable at exactly the moment you have enabled enough signals to want
    # it. Below this the view scrolls instead — the vertical scrollbar is always
    # on and drag-panning already moves vertically.
    MIN_LANE_PITCH_PX = 28.0

    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        
        # Start with no drag mode (we'll handle it manually)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        
        # Semi-transparent background.
        #
        # The horizontal bar is deliberately fatter than the app-wide 10px in
        # theme.py. That width is right for a panel you scroll occasionally
        # with the wheel; this is the one people *drag*, repeatedly, to move
        # along a video that can be hours long, and a 10px target is a hard
        # thing to catch and an easy thing to lose halfway through a drag. The
        # handle also gets a real minimum length, so a long video cannot shrink
        # it to a sliver that is impossible to grab at all.
        self.setStyleSheet("""
            QGraphicsView {
                background-color: rgba(18, 18, 18, 200);
                border: 2px solid rgba(90, 90, 90, 150);
                border-radius: 5px;
            }
            QScrollBar:horizontal {
                background: rgba(28, 28, 28, 200);
                height: 18px;
                margin: 0;
                border-radius: 9px;
            }
            QScrollBar::handle:horizontal {
                background: rgba(130, 130, 130, 220);
                border-radius: 7px;
                min-width: 48px;
                margin: 2px;
            }
            QScrollBar::handle:horizontal:hover {
                background: rgba(180, 180, 180, 240);
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0; height: 0;
            }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
                background: transparent;
            }
        """)
        
        # Enable mouse tracking for better drag experience
        self.setMouseTracking(True)

        # The ruler is drawn for what the view can reach, so moving along the
        # video has to ask for more. Nearly always a comparison and nothing
        # else: it only redraws once the view has left what was drawn.
        self.horizontalScrollBar().valueChanged.connect(self._ruler_follows_scroll)
        
        # Track mouse state for manual panning
        self.panning = False
        self.last_pan_point = QPoint()
        self._range_selecting = False   # True while left-drag on background
        self._range_dragging  = False   # True while dragging the selection rect
        self._range_start_time = None   # seconds — where the drag started
        self._drag_press_pos   = None
        self._dnd_started      = False

        # Auto-follow playhead during playback
        self.follow_playhead = True
        self.follow_anchor = 0.35       # keep playhead ~35% from left
        self.follow_margin_left = 0.10  # scroll when playhead < 10% from left
        self.follow_margin_right = 0.85 # scroll when playhead > 85% from left

        # Edge auto-scroll while drawing a range selection: holding the cursor
        # near/past a viewport edge keeps the view scrolling so the selection
        # can grow beyond what's visible (the standard editor behaviour).
        # Timer-driven, because a held-still mouse produces no move events —
        # move-driven scrolling would stall exactly when the user parks the
        # cursor at the edge and waits.
        self._edge_scroll_zone = 28     # px from the viewport edge
        self._edge_scroll_dx = 0        # px per tick; sign = direction
        self._edge_scroll_timer = QTimer(self)
        self._edge_scroll_timer.setInterval(30)
        self._edge_scroll_timer.timeout.connect(self._edge_scroll_tick)
        self._last_move_pos = QPoint()

    def resizeEvent(self, event):
        """When view is resized, fit the scene vertically"""
        super().resizeEvent(event)
        self._fit_vertical()

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_opened_at_playhead", False):
            self._opened_at_playhead = True
            # After the layout has given the view its real width.
            QTimer.singleShot(0, self._open_at_playhead)

    def _open_at_playhead(self):
        """Open on the playhead, not on the middle of the video.

        A QGraphicsView shows a scene wider than itself centred, so a film
        opened on its middle: 621-632 s of a 1249 s video, with the playhead
        at 0 and the clips at the start out of sight until something scrolled.
        Nothing did before Play or a click, and the timeline read as empty.
        Deliberately not ensure_time_visible: that honours the Follow
        Playhead toggle, which is about playback, not where the view opens.
        """
        scene = self.scene()
        if scene is None:
            return
        pps = float(getattr(scene, "pixels_per_second", 0) or 0)
        if pps <= 0:
            return
        x = float(getattr(scene, "current_time_seconds", 0) or 0) * pps
        vp = self.viewport().rect()
        left = self.mapToScene(vp.topLeft()).x()
        right = self.mapToScene(vp.topRight()).x()
        width = right - left
        if width <= 0 or left <= x <= right:
            return
        # The playhead 35% in from the left, as ensure_time_visible puts it;
        # at 0 the scroll bar stops at the start.
        self.centerOn(x + width * 0.15, self.mapToScene(vp.center()).y())

    def _fit_vertical(self):
        """Scale scene to fit view height, down to MIN_LANE_PITCH_PX per lane"""
        scene = self.scene()
        if not scene:
            return
        scene_rect = scene.sceneRect()
        if scene_rect.height() <= 0:
            return
        view_height = self.viewport().height()
        scale_y = view_height / scene_rect.height()
        # Squashing stops where the rows would start colliding; scrolling takes
        # over from there.
        pitch = (getattr(scene, 'layer_height', 40)
                 + getattr(scene, 'layer_spacing', 10))
        if pitch > 0:
            scale_y = max(scale_y, self.MIN_LANE_PITCH_PX / pitch)
        # Only adjust vertical scale, keep horizontal untouched
        current = self.transform()
        if current.m22() == scale_y:
            return
        self.setTransform(
            current.__class__(
                current.m11(), current.m12(),
                current.m21(), scale_y,
                current.dx(),  current.dy()
            )
        )
        # The ruler's labels are anchored a fixed number of *screen* pixels
        # above the bottom, which is a scene distance that depends on the scale
        # just changed. Without this they keep the spacing of whatever size the
        # window happened to be when they were drawn — at startup, the size
        # before the layout settled, which is why they opened cut in half.
        if hasattr(scene, "draw_time_markers"):
            scene.draw_time_markers()

    def ensure_time_visible(self, time_seconds, during_playback=False):
        """Auto-scroll so the playhead stays visible. Two regimes:

        * ``during_playback=True`` — the classic follow: pre-scroll via the
          comfort-zone margins so the view flips before the playhead walks off
          the right edge while watching.
        * user seeks (clicks, nav arrows, search jumps) — scroll ONLY if the
          target is actually off-screen. A click on a visible spot must never
          move the view: the old behaviour re-centred on any click landing in
          the outer margins, which yanked the timeline mid-drag and made
          selecting a range near either edge impossible.

        Never scrolls while a range selection/drag is in progress, whatever the
        regime — the view shifting under an active selection breaks it.
        """
        if not self.follow_playhead:
            return
        if getattr(self, '_range_selecting', False) or getattr(self, '_range_dragging', False):
            return
        scene = self.scene()
        if not scene:
            return

        pps = getattr(scene, 'pixels_per_second', 50)
        playhead_x = time_seconds * pps

        vp = self.viewport().rect()
        left = self.mapToScene(vp.topLeft()).x()
        right = self.mapToScene(vp.topRight()).x()
        width = right - left
        if width <= 0:
            return

        rel = (playhead_x - left) / width

        if during_playback:
            # Inside comfort zone → do nothing
            if self.follow_margin_left <= rel <= self.follow_margin_right:
                return
        else:
            # Visible at all → do nothing
            if 0.0 <= rel <= 1.0:
                return

        # Use Qt's centerOn — keep vertical position, shift horizontal
        center_y = self.mapToScene(vp.center()).y()
        # Offset so playhead lands at 35% from left (center = 50%, so shift by +15%)
        self.centerOn(playhead_x + width * 0.15, center_y)

    def _ruler_follows_scroll(self, _value=None):
        scene = self.scene()
        if scene is not None and hasattr(scene, "draw_time_markers"):
            scene.draw_time_markers()

    def wheelEvent(self, event):
        """Wheel = zoom (anchored at cursor); Shift+wheel = horizontal scroll.

        Shift+wheel is the standard timeline nudge (Premiere/Resolve/Audacity
        all ship it). It replaces what edge-click re-centring used to do by
        accident — moving the view along — without stealing clicks from range
        selection.
        """
        if event.modifiers() & Qt.ShiftModifier:
            bar = self.horizontalScrollBar()
            # Most wheels still report the delta on y with Shift held; some
            # trackpads/tilt-wheels use x — take whichever is non-zero.
            delta = event.angleDelta().y() or event.angleDelta().x()
            bar.setValue(bar.value() - delta)
            event.accept()
            return

        zoom_factor = 1.15

        old_anchor = self.transformationAnchor()
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

        factor = zoom_factor if event.angleDelta().y() > 0 else 1.0 / zoom_factor
        scene = self.scene()
        if scene is not None:
            factor = clamp_zoom(
                float(getattr(scene, "pixels_per_second", 0) or 0) * self.transform().m11(),
                factor, float(self.viewport().width()),
                float(getattr(scene, "video_duration", 0) or 0))
        if abs(factor - 1.0) > 1e-6:
            self.scale(factor, 1.0)

        self.setTransformationAnchor(old_anchor)

        # Re-pick the ruler interval for the new effective zoom so labels stay
        # readable and evenly spaced instead of colliding as you zoom out.
        scene = self.scene()
        if scene is not None and hasattr(scene, "draw_time_markers"):
            scene.draw_time_markers()

        event.accept()
    
    def _item_is_bar(self, pos) -> bool:
        """True if a DraggableTimelineBar is under pos (walks parent chain)."""
        return self._bar_at(pos) is not None

    def _pos_in_selection(self, pos) -> bool:
        """True if view pos is inside the active selection rect."""
        scene = self.scene()
        if scene is None:
            return False
        scene_pos = self.mapToScene(pos)
        return scene.selection_rect_contains(scene_pos)

    def _bar_at(self, pos):
        """The DraggableTimelineBar under view pos (walking parent chain), or None.

        Looks through items that take no mouse buttons -- the motion curve's
        outline and peak markers are drawn over the bars -- the same way the
        scene does when it delivers the press, so the two never disagree about
        which bar was hit."""
        for item in self.items(pos):
            if item.acceptedMouseButtons() == Qt.MouseButton.NoButton:
                continue
            while item is not None:
                if isinstance(item, DraggableTimelineBar):
                    return item
                item = item.parentItem()
            return None
        return None

    # ── bar context menu ───────────────────────────────────────────────
    def _bar_context_menu(self, event, bar_item):
        """Right-click a signal bar: add this clip — or every clip in its row
        (same query/layer) — to the edit timeline. Complements drag-and-drop
        (precise placement) with a fast append + bulk-add path."""
        scene = self.scene()
        if scene is None:
            return
        bar = bar_item.bar
        start, end = float(bar.start_time), float(bar.end_time)

        # All bars sharing this bar's row (same y) belong to the same query /
        # layer. Row is a universal group key: it works for visual-search
        # queries, actions, objects, scenes, etc. regardless of what metadata
        # each layer happens to attach. Dedupe + sort into (start, end) pairs.
        row_clips = sorted({
            (float(b.start_time), float(b.end_time))
            for b in getattr(scene, "bars", [])
            if abs(b.y_position - bar.y_position) < 0.5
        })

        meta = bar.metadata or {}
        group_name = meta.get("query") or meta.get("type") or "row"

        menu = QMenu(self)
        act_one = menu.addAction("➕  Add this clip to edit timeline")
        act_all = None
        if len(row_clips) > 1:
            act_all = menu.addAction(f"➕  Add all “{group_name}” clips  ({len(row_clips)})")

        # A chosen clip can also be exchanged for the best moment that lost to
        # it. Costs a re-select, not a re-analysis, so it is offered inline.
        act_swap = act_undo = None
        if meta.get("layer") == "highlights" and meta.get("index") is not None:
            menu.addSeparator()
            act_swap = menu.addAction("🔀  Swap for the next best moment")
            act_undo = menu.addAction("↩  Undo last swap")
            act_undo.setEnabled(bool(getattr(scene, "highlight_swaps_done", 0)))

        chosen = menu.exec(event.globalPosition().toPoint())
        if chosen is act_one:
            scene.add_clip_to_edit_requested.emit(start, end)
        elif act_all is not None and chosen is act_all:
            scene.add_clips_to_edit_requested.emit(row_clips)
        elif act_swap is not None and chosen is act_swap:
            scene.swap_highlight_requested.emit(int(meta["index"]))
        elif act_undo is not None and chosen is act_undo:
            scene.undo_highlight_swap_requested.emit()

    # ── avoid-range context menu ───────────────────────────────────────
    def _avoid_context_menu(self, event):
        """Right-click menu on a selection: exclude the range from highlights."""
        scene = self.scene()
        menu = QMenu(self)
        act_avoid = menu.addAction("🚫  Avoid this range in highlights")
        act_clear = menu.addAction("Clear all avoid ranges")
        if not getattr(scene, "avoid_ranges", None):
            act_clear.setEnabled(False)
        chosen = menu.exec(event.globalPosition().toPoint())
        if chosen is act_avoid:
            self._add_selection_to_avoid()
        elif chosen is act_clear and scene is not None:
            scene.avoid_ranges = []
            scene.build_timeline()

    def _add_selection_to_avoid(self):
        scene = self.scene()
        if scene is None:
            return
        t0 = getattr(scene, "_selection_start_time", None)
        t1 = getattr(scene, "_selection_end_time", None)
        if t0 is None or t1 is None or abs(t1 - t0) < 0.2:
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

    def _avoid_range_at(self, pos):
        """Index of the avoid range under the cursor, or None."""
        scene = self.scene()
        if scene is None or not getattr(scene, "avoid_ranges", None):
            return None
        pps = getattr(scene, "pixels_per_second", 0) or 0
        if pps <= 0:
            return None
        t = self.mapToScene(pos).x() / pps
        for i, (a, b) in enumerate(scene.avoid_ranges):
            if a <= t <= b:
                return i
        return None

    def _avoid_range_menu(self, event, index):
        """Right-click menu on an existing red avoid range: remove one / clear all."""
        scene = self.scene()
        menu = QMenu(self)
        act_remove = menu.addAction("🗑  Remove this avoid range")
        act_clear = menu.addAction("Clear all avoid ranges")
        chosen = menu.exec(event.globalPosition().toPoint())
        if chosen is act_remove:
            try:
                del scene.avoid_ranges[index]
            except (IndexError, TypeError, AttributeError):
                pass
            scene.build_timeline()
        elif chosen is act_clear:
            scene.avoid_ranges = []
            scene.build_timeline()

    # ── mouse events ───────────────────────────────────────────────────

    def mousePressEvent(self, event):
        """
        Priority:
          1. Left on active selection rect  → start DnD
          2. Left on a signal bar           → pass to item (existing bar DnD)
          3. Right / middle                 → pan
          4. Left on background             → start range selection
                                              (clears any existing selection)
        """
        scene = self.scene()

        # ── 1. Press inside the active selection rect ─────────────────
        # We record the press position; the actual QDrag is started
        # in mouseMoveEvent once the drag threshold is exceeded.
        if event.button() == Qt.LeftButton and self._pos_in_selection(event.pos()):
            self._range_dragging   = True   # "intent to drag" flag
            self._range_selecting  = False
            self._drag_press_pos   = event.pos()   # ← record where press happened
            self._dnd_started      = False          # ← DnD not yet fired
            self.setCursor(QCursor(Qt.ClosedHandCursor))
            event.accept()
            return

        # ── 2. Signal bar ─────────────────────────────────────────────
        if event.button() == Qt.LeftButton and self._item_is_bar(event.pos()):
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self._range_selecting = False
            self._range_dragging  = False
            if scene:
                scene.clear_selection()
            super().mousePressEvent(event)
            return

        # ── 2.5 Right-click: avoid menus (don't pan over selections/ranges) ──
        if event.button() == Qt.RightButton:
            hit = self._avoid_range_at(event.pos())
            if hit is not None:
                self._avoid_range_menu(event, hit)
                event.accept()
                return
            if self._pos_in_selection(event.pos()):
                self._avoid_context_menu(event)
                event.accept()
                return
            bar_item = self._bar_at(event.pos())
            if bar_item is not None:
                self._bar_context_menu(event, bar_item)
                event.accept()
                return

        # ── 3. Pan ────────────────────────────────────────────────────
        if event.button() in (Qt.RightButton, Qt.MiddleButton):
            # Manual panning via self.panning (handled in mouseMoveEvent), NOT
            # Qt's ScrollHandDrag: that mode only drags with the LEFT button,
            # so setting it here showed the hand cursor and then ignored the
            # right/middle drag entirely — pan looked armed but did nothing.
            self.panning          = True
            self.last_pan_point   = event.pos()
            self.setCursor(QCursor(Qt.ClosedHandCursor))
            self._follow_was_on   = self.follow_playhead
            self.follow_playhead  = False
            self._range_selecting = False
            self._range_dragging  = False
            event.accept()
            return

        # ── 4. Background — start range selection ─────────────────────
        if event.button() == Qt.LeftButton:
            # Clear any existing selection first
            if scene:
                scene.clear_selection()

            self._range_selecting = True
            self._range_dragging  = False
            self._left_press_pos  = event.pos()
            self.last_pan_point   = event.pos()

            if scene and hasattr(scene, 'pixels_per_second'):
                scene_pos = self.mapToScene(event.pos())
                t = scene_pos.x() / scene.pixels_per_second
                self._range_start_time = t
                # Also seek the video to the click point
                scene.time_clicked.emit(t)

            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        scene = self.scene()

        # ── Intent to drag the selection rect ────────────────────────
        if self._range_dragging and not getattr(self, '_dnd_started', False):
            # Wait until the cursor has moved past the drag threshold
            press_pos = getattr(self, '_drag_press_pos', event.pos())
            dist = (event.pos() - press_pos).manhattanLength()

            if dist < QApplication.startDragDistance():
                # Not moved enough yet — just update cursor
                event.accept()
                return

            # ── Threshold crossed: fire the real QDrag ────────────────
            # Mark as started so we don't fire twice
            self._dnd_started = True

            t0 = scene._selection_start_time if scene else None
            t1 = scene._selection_end_time   if scene else None

            if t0 is not None and t1 is not None:
                self._start_range_dnd(min(t0, t1), max(t0, t1), event)
                # drag.exec() is blocking — returns here when drop completes
                # or is cancelled.  Clean up regardless of outcome.

            self._range_dragging = False
            self._dnd_started    = False
            self.setCursor(QCursor(Qt.ArrowCursor))
            if scene:
                scene.clear_selection()

            event.accept()
            return

        # ── Drawing the range selection rect ──────────────────────────
        if self._range_selecting:
            if scene and hasattr(self, '_range_start_time'):
                # Near/past an edge? Arm the auto-scroll: speed scales with how
                # deep into the zone the cursor sits, clamped so a fling past
                # the edge doesn't teleport. The timer does the scrolling (and
                # keeps updating the rect) even while the mouse holds still.
                vp = self.viewport().rect()
                x = event.pos().x()
                zone = self._edge_scroll_zone
                if x > vp.right() - zone:
                    self._edge_scroll_dx = min(40, max(4, x - (vp.right() - zone)))
                elif x < vp.left() + zone:
                    self._edge_scroll_dx = -min(40, max(4, (vp.left() + zone) - x))
                else:
                    self._edge_scroll_dx = 0
                self._last_move_pos = event.pos()
                if self._edge_scroll_dx and not self._edge_scroll_timer.isActive():
                    self._edge_scroll_timer.start()

                scene_pos = self.mapToScene(event.pos())
                current_t = scene_pos.x() / scene.pixels_per_second
                scene.update_selection_rect(self._range_start_time, current_t)

                # Update video preview during drag (throttled to ~20fps)
                import time as _time
                now = _time.time()
                if now - scene._last_drag_emit > 0.05:
                    scene._last_drag_emit = now
                    scene.time_dragged.emit(current_t)
            event.accept()
            return

        # ── Panning ───────────────────────────────────────────────────
        if self.panning:
            delta = event.pos() - self.last_pan_point
            self.last_pan_point = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y())
            event.accept()
            return

        # Threshold check: switch to pan if left held and moved far enough
        if event.buttons() & Qt.LeftButton and hasattr(self, '_left_press_pos'):
            if (event.pos() - self._left_press_pos).manhattanLength() > QApplication.startDragDistance():
                if not self._range_selecting:
                    self.panning = True
                    self.setCursor(QCursor(Qt.ClosedHandCursor))
                    event.accept()
                    return

        super().mouseMoveEvent(event)

    def _edge_scroll_tick(self):
        """One auto-scroll step while a selection drag sits at a viewport edge.

        Scroll, then re-extend the selection to the (stationary) cursor — the
        scroll moved the scene under it, so the same widget position now maps to
        a later/earlier time. Stops itself when the drag ends, the cursor leaves
        the zone, or the scrollbar hits its end stop.
        """
        if not self._range_selecting or self._edge_scroll_dx == 0:
            self._edge_scroll_timer.stop()
            return
        bar = self.horizontalScrollBar()
        old = bar.value()
        bar.setValue(old + self._edge_scroll_dx)
        if bar.value() == old:          # end of the timeline — nothing to scroll
            self._edge_scroll_timer.stop()
            return
        scene = self.scene()
        if scene and self._range_start_time is not None:
            current_t = self.mapToScene(self._last_move_pos).x() / scene.pixels_per_second
            scene.update_selection_rect(self._range_start_time, current_t)

    def mouseReleaseEvent(self, event):
        scene = self.scene()
        self._edge_scroll_dx = 0
        self._edge_scroll_timer.stop()

        if event.button() == Qt.LeftButton:

            # ── Release while in drag-intent state ────────────────────
            # If the user pressed inside the selection but released
            # without moving far enough to trigger DnD, just clear flags.
            if self._range_dragging:
                self._range_dragging = False
                self._dnd_started    = False
                self.setCursor(QCursor(Qt.ArrowCursor))
                # Leave the selection rect visible — user can try again
                event.accept()
                return

            # ── Release after drawing the range ───────────────────────
            if self._range_selecting:
                self._range_selecting = False
                self.setCursor(QCursor(Qt.ArrowCursor))

                if scene:
                    result = scene.finalise_selection()
                    if result:
                        # Selection is now active — show hint in status bar
                        # via the parent window
                        t0, t1 = result
                        duration = t1 - t0
                        # Find parent SignalTimelineWindow and update status
                        parent = self.parent()
                        while parent and not hasattr(parent, 'statusBar'):
                            parent = parent.parent()
                        if parent and hasattr(parent, 'statusBar'):
                            parent.statusBar().showMessage(
                                f"Selected {duration:.2f}s  "
                                f"({t0:.2f}s → {t1:.2f}s)  "
                                "— drag selection into edit timeline to add",
                                0
                            )

                if hasattr(self, '_left_press_pos'):
                    del self._left_press_pos
                event.accept()
                return

            # ── Normal left release ────────────────────────────────────
            if self.panning:
                self.panning = False
                self.setCursor(QCursor(Qt.ArrowCursor))

            if hasattr(self, '_left_press_pos'):
                del self._left_press_pos

            event.accept()
            return

        # Right / middle — end the manual pan and restore playhead-follow
        if event.button() in (Qt.RightButton, Qt.MiddleButton) and self.panning:
            self.panning = False
            self.setCursor(QCursor(Qt.ArrowCursor))
            if hasattr(self, '_follow_was_on'):
                self.follow_playhead = self._follow_was_on
                del self._follow_was_on
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def _start_range_dnd(self, start_time: float, end_time: float, event):
        """
        Fire a QDrag with the same MIME format that DraggableTimelineBar uses,
        so the existing EditTimelineScene.dropEvent handles it transparently.
        """
        import json

        mime_data = QMimeData()
        bar_data = {
            'type':       'timeline_bar',
            'start_time': start_time,
            'end_time':   end_time,
            'duration':   end_time - start_time,
            'label':      f"Range {start_time:.2f}s–{end_time:.2f}s",
            'metadata':   {'source': 'range_selection'}
        }
        mime_data.setText(json.dumps(bar_data))

        drag = QDrag(self.viewport())
        drag.setMimeData(mime_data)

        # Build a small pixmap that looks like a clip chip
        pps = self.scene().pixels_per_second if self.scene() else 50
        chip_w = min(200, max(60, int((end_time - start_time) * pps)))
        chip_h = 30

        pixmap = QPixmap(chip_w, chip_h)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Gradient fill — same blue as the selection rect
        grad = QLinearGradient(0, 0, 0, chip_h)
        grad.setColorAt(0, QColor(90, 160, 250, 220))
        grad.setColorAt(1, QColor(47, 129, 247, 220))
        painter.setBrush(QBrush(grad))
        painter.setPen(QPen(QColor(47, 129, 247), 1.5))
        painter.drawRoundedRect(1, 1, chip_w - 2, chip_h - 2, 4, 4)

        # Duration label
        painter.setPen(QPen(Qt.white))
        painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        painter.drawText(
            pixmap.rect(),
            Qt.AlignCenter,
            f"{end_time - start_time:.2f}s"
        )
        painter.end()

        drag.setPixmap(pixmap)
        drag.setHotSpot(QPoint(chip_w // 2, chip_h // 2))

        # exec_ is blocking — returns when drop completes or is cancelled
        drag.exec(Qt.CopyAction)