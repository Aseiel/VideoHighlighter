"""Objects detected live next to OBS, placed on the recording they belong to.

Samples arrive as ``(wall_time, seen)``, ``seen`` mapping a class label to the
best confidence in that frame (:class:`modules.capture.object_runner.ObjectRunner`
produces them). Each sample is placed at its **position in the recording**
with the rule ``npu_obs live`` uses for ``record_ms``: the newest ``GetRecordStatus`` poll's
``outputDuration`` plus the wall time since that poll. Samples taken while OBS
is not recording, or is paused, are counted and not placed.

Spans are tracked in recording seconds with ``npu_obs``'s
:class:`~npu_obs.spans.SpanTracker`, one tracker per take, so a span's start
and end are already positions in the file. Every span event is also written at
once to a live log in ``npu_obs live``'s format (``objects_<time>.jsonl``), so
nothing is lost if the app stops and the log imports into any video by hand
(Analyze ▸ Capture spans…). When OBS stops, the take is saved as the video's
``_capture.json`` (:mod:`modules.capture.capture_spans`), which the timeline
draws as the CAPTURE lane.

Labels are whatever the detector's model calls its classes; nothing here names
any of them. No Qt here; the window is ``modules.ui.capture_window``.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from modules.capture import capture_spans as cs
from npu_obs.spans import Span, SpanTracker

MIN_HITS = 2          # samples in a row before a span opens (npu_obs live's default)


def default_max_gap(interval: float) -> float:
    """Seconds a class may vanish before its span ends: npu_obs live's rule."""
    return max(1.5, 4 * interval)


@dataclass
class ObjectTake:
    """One OBS recording seen by the session."""
    started: float                         # wall clock when the file began
    tracker: SpanTracker
    samples: int = 0                       # samples placed on this recording
    stopped: Optional[float] = None
    paused_seen: bool = False
    path: str = ""
    saved: str = ""

    @property
    def spans(self) -> list[Span]:
        return sorted(self.tracker.closed, key=lambda s: (s.start, s.label))

    @property
    def open_spans(self) -> int:
        return sum(1 for tr in self.tracker._tracks.values() if tr.open)


class ObjectSession:
    def __init__(self, out_dir: str, detector: Optional[dict] = None,
                 min_hits: int = MIN_HITS, max_gap: float = 1.5,
                 clock: Callable[[], float] = time.time):
        self.out_dir = out_dir
        self.detector = dict(detector or {})
        self.min_hits = int(min_hits)
        self.max_gap = float(max_gap)
        self._clock = clock
        os.makedirs(out_dir, exist_ok=True)
        stamp = dt.datetime.fromtimestamp(clock()).strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(out_dir, f"objects_{stamp}.jsonl")
        self._fh = open(self.log_path, "a", encoding="utf-8")
        self.samples = 0                       # every sample, placed or not
        self.outside = 0                       # samples with no place in a file
        self.takes: list[ObjectTake] = []
        self._take: Optional[ObjectTake] = None
        self._poll: Optional[tuple] = None     # (wall, active, paused, duration_s)

    # -- samples -------------------------------------------------------------
    def add(self, wall: float, seen: dict) -> Optional[float]:
        """Feed one detector sample; returns its position in the recording, or
        None when OBS is not recording (or paused, or not connected)."""
        self.samples += 1
        at = self.position(wall)
        if at is None or self._take is None:
            self.outside += 1
            return None
        self._take.samples += 1
        for kind, span in self._take.tracker.update(at, dict(seen)):
            self._log(kind, span, wall)
        return at

    def position(self, wall: float) -> Optional[float]:
        if self._poll is None or self._take is None:
            return None
        t, active, paused, duration = self._poll
        if not active or paused:
            return None
        return max(0.0, duration + (wall - t))

    # -- OBS -----------------------------------------------------------------
    def obs_status(self, wall: float, active: bool, paused: bool,
                   duration_ms: Optional[float]) -> Optional[tuple]:
        """Feed one GetRecordStatus answer. Returns ("started", take) or
        ("stopped", take) when the recording state changed, else None."""
        duration = float(duration_ms or 0) / 1000
        self._poll = (wall, bool(active), bool(paused), duration)
        if active and self._take is None:
            self._take = ObjectTake(started=wall - duration,
                                    tracker=SpanTracker(self.min_hits, self.max_gap))
            self.takes.append(self._take)
            return ("started", self._take)
        if active and paused and self._take is not None:
            self._take.paused_seen = True
        if not active and self._take is not None:
            return ("stopped", self._end_take(wall))
        return None

    def obs_lost(self) -> Optional[ObjectTake]:
        """OBS went away mid-recording: the take ends where the last poll saw it."""
        self._poll = None
        if self._take is None:
            return None
        return self._end_take(self._clock())

    def _end_take(self, wall: float) -> ObjectTake:
        take, self._take = self._take, None
        take.stopped = wall
        for kind, span in take.tracker.finish():
            self._log(kind, span, wall)
        return take

    @property
    def recording(self) -> bool:
        return self._take is not None

    @property
    def current(self) -> Optional[ObjectTake]:
        return self._take

    # -- the live log --------------------------------------------------------
    def _log(self, kind: str, span: Span, wall: float) -> None:
        """One event in ``npu_obs live``'s format. ``start``/``end`` are already
        recording seconds here, so ``record_ms`` is the span's own edge — what
        :func:`capture_spans.read_live_log` reads back into this recording."""
        if self._fh is None:
            return
        edge = span.start if kind == "start" else span.end
        row = {"event": kind,
               "wall": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(wall)),
               **span.to_dict(), "record_ms": int(round(edge * 1000))}
        self._fh.write(json.dumps(row) + "\n")
        self._fh.flush()

    # -- saving --------------------------------------------------------------
    def save_take(self, take: ObjectTake, video_path: str, duration: float = 0.0) -> str:
        """Write ``take``'s spans as ``video_path``'s ``_capture.json``."""
        spans = [cs.CapturedSpan(s.label, s.start, s.end, s.peak, s.hits)
                 for s in take.spans]
        if not spans:
            raise ValueError("no object spans were seen during that recording")
        record = cs.make_record(spans, self.log_path, cs.LIVE, "captured live with OBS",
                                duration, self.detector or None,
                                recording_started=take.started)
        if take.paused_seen:
            record["paused"] = True
        take.path = video_path
        take.saved = cs.save(video_path, record)
        return take.saved

    def close(self) -> None:
        if self._take is not None:
            self.obs_lost()
        if self._fh is not None:
            empty = self._fh.tell() == 0
            self._fh.close()
            self._fh = None
            if empty:                # a start that never ran: leave no stub log
                try:
                    os.remove(self.log_path)
                except OSError:
                    pass
