"""Bringing npu_obs captures onto a video (modules/capture/capture_spans.py).

The live logs here are written the way ``npu_obs live`` writes them (its
``emit``): a start event at the sample that opened the span, carrying that
sample's time as "end" and record_ms moved back to the span's start; an end
event when the span closed.
"""
from __future__ import annotations

import datetime as dt
import json
import os

import pytest

from modules.capture import capture_spans as cs

REC1 = dt.datetime(2026, 11, 25, 21, 3, 14)
REC2 = dt.datetime(2026, 11, 25, 21, 40, 2)


def _wall(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def _events(label, rec_start: dt.datetime, a: float, b: float, *,
            session_offset: float = 100.0, lag: float = 0.5, gap: float = 1.5,
            peak=0.8, hits=5, recording=True):
    """A span seen from recording second ``a`` to ``b`` (session time is
    recording time + ``session_offset``)."""
    s_start, s_end = a + session_offset, b + session_offset
    opened_at = rec_start + dt.timedelta(seconds=a + lag)
    closed_at = rec_start + dt.timedelta(seconds=b + gap)
    start = {"event": "start", "wall": _wall(opened_at), "label": label,
             "start": s_start, "end": s_start + lag, "peak": peak, "hits": 2,
             "record_ms": int(a * 1000) if recording else None}
    end = {"event": "end", "wall": _wall(closed_at), "label": label,
           "start": s_start, "end": s_end, "peak": peak, "hits": hits,
           "record_ms": int(b * 1000) if recording else None}
    return start, end


def _write_log(path, rows):
    rows = sorted(rows, key=lambda r: r["wall"])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def _video(tmp_path, name: str, duration: float = 600.0, mtime=None) -> str:
    p = tmp_path / name
    p.write_bytes(b"\0")
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return str(p)


@pytest.fixture(autouse=True)
def _no_probe(monkeypatch):
    # The test files are not videos: no ffprobe.
    monkeypatch.setattr(cs, "container_creation_time", lambda p: None)


def test_pairs_events_and_places_spans_in_recording_time(tmp_path):
    rows = [*_events("alpha", REC1, 10.0, 25.0), *_events("beta", REC1, 12.0, 14.0)]
    recs, outside = cs.read_live_log(_write_log(tmp_path / "a.jsonl", rows))
    assert outside == 0 and len(recs) == 1
    spans = {s.label: s for s in recs[0].spans}
    assert spans["alpha"].start == pytest.approx(10.0) and spans["alpha"].end == pytest.approx(25.0)
    assert spans["beta"].hits == 5 and spans["beta"].complete
    # The recording's start is recovered to within the wall clock's second.
    assert abs(recs[0].started - REC1.timestamp()) <= 1.0


def test_two_recordings_in_one_capture_are_split(tmp_path):
    rows = [*_events("alpha", REC1, 5.0, 9.0), *_events("alpha", REC2, 3.0, 8.0, session_offset=2300)]
    recs, _ = cs.read_live_log(_write_log(tmp_path / "a.jsonl", rows))
    assert len(recs) == 2
    assert [round(r.spans[0].start) for r in recs] == [5, 3]


def test_spans_outside_a_recording_are_counted_not_placed(tmp_path):
    rows = [*_events("alpha", REC1, 5.0, 9.0), *_events("beta", REC1, 50.0, 60.0, recording=False)]
    recs, outside = cs.read_live_log(_write_log(tmp_path / "a.jsonl", rows))
    assert outside == 1 and [s.label for s in recs[0].spans] == ["alpha"]


def test_a_span_without_its_end_is_kept_as_incomplete(tmp_path):
    start, _end = _events("alpha", REC1, 5.0, 9.0)
    recs, _ = cs.read_live_log(_write_log(tmp_path / "a.jsonl", [start]))
    span = recs[0].spans[0]
    assert not span.complete and span.start == pytest.approx(5.0)
    assert span.to_dict()["complete"] is False


def test_matches_obs_default_file_name(tmp_path):
    rows = [*_events("alpha", REC1, 10.0, 25.0), *_events("alpha", REC2, 1.0, 4.0, session_offset=2300)]
    log = _write_log(tmp_path / "a.jsonl", rows)
    video = _video(tmp_path, "2026-11-25 21-40-02.mp4")
    rec = cs.import_file(log, video, 600.0)
    assert rec["kind"] == cs.LIVE and rec["method"] == "matched by file name"
    assert [(s["start"], s["end"]) for s in rec["spans"]] == [(1.0, 4.0)]


def test_matches_by_last_write_minus_length(tmp_path):
    log = _write_log(tmp_path / "a.jsonl", list(_events("alpha", REC1, 10.0, 25.0)))
    duration = 300.0
    video = _video(tmp_path, "session.mp4", mtime=REC1.timestamp() + duration + 1)
    os.utime(video, (REC1.timestamp() + duration + 1,) * 2)
    rec = cs.import_file(log, video, duration)
    # ctime (file created) is "now" on the test machine and cannot match; the
    # last-write rule does.
    assert rec["method"] == "matched by last written minus length"


def test_no_match_asks_with_the_recordings(tmp_path):
    log = _write_log(tmp_path / "a.jsonl", list(_events("alpha", REC1, 10.0, 25.0)))
    video = _video(tmp_path, "2026-01-01 10-00-00.mp4")
    with pytest.raises(cs.NeedsChoice) as info:
        cs.import_file(log, video, 600.0)
    need = info.value
    assert len(need.recordings) == 1 and "recording started" in need.recordings[0].describe()
    rec = cs.import_recording(need.recordings[0], log, 600.0)
    assert rec["method"] == "chosen by hand" and rec["spans"][0]["label"] == "alpha"


def test_a_log_with_no_recording_at_all_says_so(tmp_path):
    log = _write_log(tmp_path / "a.jsonl", list(_events("alpha", REC1, 1, 2, recording=False)))
    with pytest.raises(ValueError, match="while OBS was recording"):
        cs.import_file(log, _video(tmp_path, "x.mp4"), 60.0)


def test_not_a_log(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"something": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no span events"):
        cs.read_live_log(str(p))


def test_scan_spans_are_video_time_and_clipped_to_duration(tmp_path):
    video = _video(tmp_path, "clip.mp4")
    scan = tmp_path / "clip.npu.json"
    scan.write_text(json.dumps({
        "video": os.path.abspath(video), "detector": {"model": "m", "device": "NPU"},
        "spans": [{"label": "a", "start": 1.0, "end": 5.0, "peak": 0.9, "hits": 8},
                  {"label": "b", "start": 55.0, "end": 70.0, "peak": 0.5, "hits": 3},
                  {"label": "c", "start": 80.0, "end": 90.0, "peak": 0.5, "hits": 3}]}),
        encoding="utf-8")
    rec = cs.import_file(str(scan), video, 60.0)
    assert rec["kind"] == cs.SCAN and rec["method"] == "scan of this video"
    assert [(s["label"], s["end"]) for s in rec["spans"]] == [("a", 5.0), ("b", 60.0)]
    assert rec["detector"]["device"] == "NPU"


def test_sidecar_round_trip_and_rows(tmp_path):
    video = _video(tmp_path, "v.mp4")
    rec = cs.make_record([cs.CapturedSpan("a", 1, 2, 0.5, 2), cs.CapturedSpan("b", 3, 13, 0.9, 9),
                          cs.CapturedSpan("a", 20, 21, 0.7, 2)], "x.jsonl", cs.LIVE, "m")
    path = cs.save(video, rec)
    assert path.endswith("v_capture.json")
    rows = cs.rows_by_label(cs.load(video))
    assert list(rows) == ["b", "a"]            # most time on screen first
    assert [r["start"] for r in rows["a"]] == [1.0, 20.0]
    assert cs.remove(video) and cs.load(video) is None


def test_record_carries_no_paths(tmp_path):
    """Only the source's file name is kept, never where it lived."""
    rec = cs.make_record([], str(tmp_path / "deep" / "npu_live_1.jsonl"), cs.LIVE, "m")
    assert rec["source"] == "npu_live_1.jsonl"
