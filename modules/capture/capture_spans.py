"""Spans captured by ``npu_obs`` brought onto the recording they belong to.

``npu_obs`` writes two kinds of file:

* **A live log** (``npu_live_<time>.jsonl``, from ``npu_obs live``): one line
  per span event, ``{"event": "start" | "end", "wall", "label", "start",
  "end", "peak", "hits", "record_ms"}``. ``start``/``end`` are seconds since
  the capture began; ``record_ms`` is where the event falls in the file OBS was
  recording at that moment, or null when OBS was not recording. One capture
  can see several recordings (stop and start again in OBS), and ``record_ms``
  starts from 0 in each.
* **A scan** (``<name>.npu.json``, from ``npu_obs video``): spans already in the
  video's own time.

This module turns either into the spans of one video, saved beside it as
``<video>_capture.json``, which the timeline draws as a CAPTURE lane
(``video_ai_editor/capture_lane.py``).

Which recording is this video?
------------------------------
A live log is split into recordings where ``record_ms`` restarts. Each one's
start on the wall clock is the event's wall time minus its ``record_ms``. The
video's start comes from what the file says about itself, most reliable first:
OBS's default file name (``2026-11-25 21-03-14.mp4``, the moment recording
started), the container's creation time, the file's creation time, and its last
write minus its length (OBS writes until the recording stops). A recording
lines up when its start is within :data:`MATCH_TOLERANCE_S` of the video's.
When nothing lines up the caller asks the user, with :func:`recordings` as the
choices; nothing is guessed silently.

Labels are whatever the detector's model calls its classes; nothing here names
any of them.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

VERSION = 1
SIDECAR_SUFFIX = "_capture.json"
MATCH_TOLERANCE_S = 10.0
# A new recording starts when the estimated recording start moves by more
# than this: record_ms restarted. Event wall times have 1-s resolution and an
# "end" is written up to max_gap after the span ended, so allow slack.
SPLIT_S = 8.0
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".flv", ".ts", ".m4v", ".mpg", ".webm")
FILE_MATCH_S = 90.0     # OBS's last write (or a remux) lands within this of the stop

LIVE = "live"
SCAN = "scan"

_OBS_NAME = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ _T](\d{2})[-.](\d{2})[-.](\d{2})")


@dataclass
class CapturedSpan:
    label: str
    start: float           # seconds in the video
    end: float
    peak: float = 0.0
    hits: int = 0
    complete: bool = True  # False when the log has a start but no end

    def to_dict(self) -> dict:
        d = {"label": self.label, "start": round(self.start, 3),
             "end": round(self.end, 3), "peak": round(self.peak, 3),
             "hits": int(self.hits)}
        if not self.complete:
            d["complete"] = False
        return d


@dataclass
class Recording:
    """One OBS recording seen by a live log."""
    started: float                       # wall clock, epoch seconds
    spans: list = field(default_factory=list)

    @property
    def end(self) -> float:
        return max((s.end for s in self.spans), default=0.0)

    def describe(self) -> str:
        labels = sorted({s.label for s in self.spans})
        shown = ", ".join(labels[:4]) + (" …" if len(labels) > 4 else "")
        return (f"recording started {_fmt_wall(self.started)} — "
                f"{len(self.spans)} spans over {_fmt_len(self.end)} ({shown})")


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def _parse_wall(text) -> Optional[float]:
    try:
        return _dt.datetime.strptime(str(text), "%Y-%m-%dT%H:%M:%S").timestamp()
    except (TypeError, ValueError):
        return None


def read_live_log(path: str) -> tuple[list[Recording], int]:
    """The recordings a live log saw, and how many spans fell outside any
    recording (OBS was not recording, or the source was a capture device)."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{os.path.basename(path)} line {n} is not JSON: {exc}") from None
            if isinstance(row, dict) and row.get("event") in ("start", "end") and row.get("label"):
                rows.append(row)
    if not rows:
        raise ValueError(f"{os.path.basename(path)} has no span events — "
                         "is it a log written by `python -m npu_obs live`?")

    # Pair each span's start with its end: the same span carries the same
    # label and start time in both.
    spans: dict = {}
    order: list = []
    for row in rows:
        key = (row["label"], round(float(row.get("start", 0.0)), 3))
        if key not in spans:
            spans[key] = {"start": None, "end": None}
            order.append(key)
        spans[key][row["event"]] = row

    recordings: list[Recording] = []
    outside = 0
    for key in order:
        s, e = spans[key]["start"], spans[key]["end"]
        last = e or s
        dur = max(0.0, float(last.get("end", 0.0)) - float(last.get("start", 0.0)))
        rec_s = s.get("record_ms") if s else None
        rec_e = e.get("record_ms") if e else None
        if rec_s is None and rec_e is None:
            outside += 1
            continue
        a = rec_s / 1000 if rec_s is not None else rec_e / 1000 - dur
        b = rec_e / 1000 if rec_e is not None else a + dur
        ref = s if rec_s is not None else e
        wall = _parse_wall(ref.get("wall"))
        if wall is None:
            outside += 1
            continue
        # A start event is written at the sample that opened the span, whose
        # time it carries as "end"; its record_ms was moved back to the span's
        # start. Undo that to get the recording's own start. (Wall times are
        # truncated to the second, hence the half.)
        lag = (float(ref.get("end", 0.0)) - float(ref.get("start", 0.0))
               if ref is s else 0.0)
        started = wall + 0.5 - ref["record_ms"] / 1000 - lag
        span = CapturedSpan(key[0], max(0.0, a), max(a, b), float(last.get("peak", 0.0)),
                            int(last.get("hits", 0)), complete=e is not None)
        rec = next((r for r in recordings if abs(r.started - started) <= SPLIT_S), None)
        if rec is None:
            rec = Recording(started)
            recordings.append(rec)
        rec.spans.append(span)
    for rec in recordings:
        rec.spans.sort(key=lambda sp: sp.start)
    recordings.sort(key=lambda r: r.started)
    return recordings, outside


def read_scan(path: str) -> tuple[list[CapturedSpan], dict]:
    """Spans of a ``npu_obs video`` result, and its header (video, detector)."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("spans"), list):
        raise ValueError(f"{os.path.basename(path)} is not a scan written by "
                         "`python -m npu_obs video`")
    spans = [CapturedSpan(str(s["label"]), float(s["start"]), float(s["end"]),
                          float(s.get("peak", 0.0)), int(s.get("hits", 0)))
             for s in data["spans"] if isinstance(s, dict) and s.get("label")]
    return spans, {k: data.get(k) for k in ("video", "detector", "sampling")}


def is_scan(path: str) -> bool:
    return path.lower().endswith(".json") and not path.lower().endswith(".jsonl")


# --------------------------------------------------------------------------- #
# Which recording is this video
# --------------------------------------------------------------------------- #
def container_creation_time(video_path: str) -> Optional[float]:
    """The ``creation_time`` the container carries (format or stream tags), as
    epoch seconds; None when there is none or the file cannot be probed."""
    try:
        from modules.media.ffmpeg_tools import probe
        try:
            data = probe(video_path, want_rotation=False)   # no frame decode
        except TypeError:                                   # a probe without the flag
            data = probe(video_path)
    except Exception as exc:  # noqa: BLE001
        print(f"capture_spans: no probe for {video_path}: {exc}")
        return None
    tag_sets = [(data.get("format") or {}).get("tags") or {}]
    tag_sets += [s.get("tags") or {} for s in data.get("streams") or []]
    for tags in tag_sets:
        raw = tags.get("creation_time")
        if not raw:
            continue
        try:
            return _dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
        except ValueError:
            continue
    return None


def find_recording_file(directory: str, stopped: float, started: float) -> Optional[str]:
    """The video OBS wrote for a recording that ran from ``started`` to
    ``stopped`` (wall clock): in ``directory``, the video file last written
    closest to the stop, within :data:`FILE_MATCH_S`, and not older than the
    recording itself. None when nothing qualifies."""
    best, best_d = None, None
    try:
        names = os.listdir(directory)
    except OSError:
        return None
    for name in names:
        if not name.lower().endswith(VIDEO_EXTS):
            continue
        path = os.path.join(directory, name)
        try:
            st = os.stat(path)
        except OSError:
            continue
        if st.st_mtime < started - 5:
            continue
        d = abs(st.st_mtime - stopped)
        if d <= FILE_MATCH_S and (best_d is None or d < best_d):
            best, best_d = path, d
    return best


def video_start_candidates(video_path: str, duration: float) -> list[tuple[str, float]]:
    """(how, epoch seconds) guesses at when this video started recording, most
    reliable first."""
    out: list[tuple[str, float]] = []
    m = _OBS_NAME.search(os.path.basename(video_path))
    if m:
        try:
            out.append(("file name", _dt.datetime(*map(int, m.groups())).timestamp()))
        except ValueError:
            pass
    if os.path.exists(video_path):
        try:
            created = container_creation_time(video_path)
        except Exception:  # noqa: BLE001 - no probe is no candidate
            created = None
        if created is not None:
            out.append(("creation time (metadata)", created))
        st = os.stat(video_path)
        out.append(("file created", st.st_ctime))
        if duration > 0:
            out.append(("last written minus length", st.st_mtime - duration))
    return out


def match_recording(recordings: Iterable[Recording], video_path: str,
                    duration: float) -> Optional[tuple[Recording, str]]:
    """The recording that lines up with this video, and how it was told; None
    when none does."""
    recordings = list(recordings)
    for how, t in video_start_candidates(video_path, duration):
        best = min(recordings, key=lambda r: abs(r.started - t), default=None)
        if best is not None and abs(best.started - t) <= MATCH_TOLERANCE_S:
            return best, how
    return None


# --------------------------------------------------------------------------- #
# The sidecar
# --------------------------------------------------------------------------- #
def sidecar_path(video_path: str) -> str:
    return os.path.splitext(video_path)[0] + SIDECAR_SUFFIX


def make_record(spans: Iterable[CapturedSpan], source: str, kind: str, method: str,
                duration: float = 0.0, detector: Optional[dict] = None,
                recording_started: Optional[float] = None) -> dict:
    kept = []
    for s in spans:
        if duration > 0:
            if s.start >= duration:
                continue
            s = CapturedSpan(s.label, s.start, min(s.end, duration), s.peak, s.hits,
                             s.complete)
        kept.append(s.to_dict())
    kept.sort(key=lambda d: (d["start"], d["label"]))
    rec = {"version": VERSION, "kind": kind, "source": os.path.basename(source),
           "method": method, "spans": kept}
    if detector:
        rec["detector"] = detector
    if recording_started is not None:
        rec["recording_started"] = _fmt_wall(recording_started)
    return rec


def save(video_path: str, record: dict) -> str:
    path = sidecar_path(video_path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def load(video_path: Optional[str]) -> Optional[dict]:
    if not video_path:
        return None
    path = sidecar_path(video_path)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            record = json.load(fh)
    except Exception as exc:  # noqa: BLE001
        print(f"capture: unreadable {path}: {exc}")
        return None
    if not isinstance(record, dict) or not isinstance(record.get("spans"), list):
        return None
    return record


def remove(video_path: str) -> bool:
    path = sidecar_path(video_path)
    if os.path.exists(path):
        os.remove(path)
        return True
    return False


def rows_by_label(record: Optional[dict]) -> dict[str, list[dict]]:
    """Spans per label, labels by total time on screen (most first)."""
    out: dict[str, list[dict]] = {}
    for s in (record or {}).get("spans") or []:
        try:
            out.setdefault(str(s["label"]), []).append(
                {"start": float(s["start"]), "end": float(s["end"]),
                 "peak": float(s.get("peak", 0.0)), "hits": int(s.get("hits", 0))})
        except (KeyError, TypeError, ValueError):
            continue
    total = {k: sum(r["end"] - r["start"] for r in v) for k, v in out.items()}
    return dict(sorted(out.items(), key=lambda kv: (-total[kv[0]], kv[0])))


# --------------------------------------------------------------------------- #
# One call for the viewer
# --------------------------------------------------------------------------- #
class NeedsChoice(Exception):
    """A live log whose recordings none lines up with the video: the caller
    asks the user which (``recordings``) and calls :func:`import_recording`."""

    def __init__(self, recordings: list[Recording], outside: int, tried: list):
        self.recordings = recordings
        self.outside = outside
        self.tried = tried
        super().__init__("no recording in the log lines up with this video")


def import_file(path: str, video_path: str, duration: float) -> dict:
    """Read ``path`` (a live log or a scan) for this video and return the record
    to save. Raises ``ValueError`` for a file with nothing usable and
    :class:`NeedsChoice` when the user has to say which recording it is."""
    if is_scan(path):
        spans, header = read_scan(path)
        scanned = header.get("video") or ""
        method = ("scan of this video"
                  if scanned and os.path.basename(scanned).lower()
                  == os.path.basename(video_path).lower()
                  else f"scan of {os.path.basename(scanned) or 'another file'}")
        return make_record(spans, path, SCAN, method, duration, header.get("detector"))
    recordings, outside = read_live_log(path)
    if not recordings:
        raise ValueError(
            f"None of the {outside} spans in {os.path.basename(path)} were captured "
            "while OBS was recording, so they have no place in a video file.")
    found = match_recording(recordings, video_path, duration)
    if found is None:
        raise NeedsChoice(recordings, outside, video_start_candidates(video_path, duration))
    rec, how = found
    return import_recording(rec, path, duration, f"matched by {how}")


def import_recording(rec: Recording, path: str, duration: float,
                     method: str = "chosen by hand") -> dict:
    return make_record(rec.spans, path, LIVE, method, duration,
                       recording_started=rec.started)


def _fmt_wall(t: float) -> str:
    return _dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_len(seconds: float) -> str:
    m, s = divmod(int(max(0.0, seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
