"""What each MCP tool does, as plain functions — no MCP types in here.

``server.py`` registers these with FastMCP; tests call them through it with the
engine mocked. Engine imports stay inside the functions: importing ``pipeline``
pulls in torch, OpenVINO and Whisper, and ``list_tools`` should not wait on that.

Every result is JSON-able and carries paths, timestamps, scores and text only.
"""
from __future__ import annotations

import os
import time
from typing import Any, Optional, Sequence

from mcp_server.jobs import Job, JobCancelled, JobManager

LENGTHS = ("short", "medium", "long")
PRESETS = ("simple", "saved")


def _existing_file(path: str) -> str:
    path = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(path):
        raise ValueError(f"File not found: {path}")
    return path


# ── Quick, read-only ─────────────────────────────────────────────────────


def get_info(jobs: JobManager) -> dict:
    from modules.system.app_paths import config_path, user_data_dir
    try:
        from version import __edition__, __version__
    except Exception:
        __version__, __edition__ = "unknown", "unknown"
    current = jobs.current
    return {
        "app": "VideoHighlighter",
        "version": __version__,
        "edition": __edition__,
        "data_dir": user_data_dir(),
        "config_path": config_path("config.yaml"),
        "working_dir": os.getcwd(),
        "running_job": current.id if current else None,
        "queued_jobs": [j.id for j in jobs.all() if j.status == "queued"],
    }


def probe_video(path: str) -> dict:
    from modules.media.video_probe import probe_video as _probe

    path = _existing_file(path)
    info = dict(_probe(path))
    info["path"] = path
    info["size_bytes"] = os.path.getsize(path)
    return info


def scan_folder(path: str, recursive: bool = False, limit: int = 1000) -> dict:
    from modules.segments.simple_run import is_video_path

    root = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isdir(root):
        raise ValueError(f"Folder not found: {root}")
    found: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            if is_video_path(name):
                if len(found) >= limit:
                    truncated = True
                    break
                found.append(os.path.join(dirpath, name))
        if truncated or not recursive:
            break
    return {"folder": root, "videos": found, "count": len(found),
            "truncated": truncated}


def get_config() -> dict:
    import yaml
    from modules.system.app_paths import config_path

    path = config_path("config.yaml")
    if not os.path.exists(path):
        return {"path": path, "exists": False, "config": {}}
    with open(path, "r", encoding="utf-8") as f:
        return {"path": path, "exists": True, "config": yaml.safe_load(f) or {}}


# ── Jobs ─────────────────────────────────────────────────────────────────


def start_highlight_run(jobs: JobManager, video_paths: Sequence[str],
                        preset: str = "simple", length: str = "medium",
                        output_name: Optional[str] = None,
                        overrides: Optional[dict] = None) -> dict:
    paths = [_existing_file(p) for p in (video_paths or [])]
    if not paths:
        raise ValueError("No videos given.")
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}")
    if length not in LENGTHS:
        raise ValueError(f"length must be one of {LENGTHS}")

    # The pipeline reads config.yaml itself; gui_config holds only what this run
    # changes, exactly as the GUI's Worker hands it over.
    gui_config: dict = {}
    if preset == "simple":
        from modules.segments.simple_run import apply_simple_run
        apply_simple_run(gui_config, length)
    gui_config.update(overrides or {})
    if output_name:
        gui_config["output_base"] = output_name
    # As main.py does before every run: a None means "not set here, use
    # config.yaml", and the pipeline's .get() would hand the None through.
    gui_config = {k: v for k, v in gui_config.items() if v is not None}

    def run(job: Job) -> dict:
        from pipeline import run_highlighter

        # Always the batch form, even for one video: it names each output
        # beside its source (<stem>_highlight.mp4, or output_name), where the
        # single-video form would fall back to a relative highlight.mp4.
        out = run_highlighter(
            paths,
            gui_config=gui_config,
            log_fn=job.log,
            progress_fn=lambda cur, tot, task="", det="":
                job.set_progress(cur, tot, task, det),
            cancel_flag=job.cancel_flag,
        )
        outputs = []
        for src, dst in (out or []):
            entry = {"input": src, "output": dst or None,
                     "exists": bool(dst) and os.path.exists(dst)}
            # The run's own explanation (pipeline writes <output>_why.*): why
            # each moment was kept, and what scored well but was left out.
            if dst:
                for key, suffix in (("report_json", "_why.json"),
                                    ("report_html", "_why.html")):
                    path = os.path.splitext(dst)[0] + suffix
                    if os.path.exists(path):
                        entry[key] = path
            outputs.append(entry)
        if not job.cancel_flag.is_set() and not any(o["output"] for o in outputs):
            raise RuntimeError("The run finished without writing a highlight; "
                               "see log_tail for why.")
        return {"outputs": outputs}

    job = jobs.submit("highlight_run", {
        "video_paths": paths, "preset": preset, "length": length,
        "output_name": output_name, "overrides": overrides or {},
    }, run)
    return {"job_id": job.id, "status": job.status}


# One embedder for the server's life: loading CLIP costs seconds, and the job
# thread is the only user (jobs run one at a time).
_EMBEDDER: dict[str, Any] = {}


def _embedder(device: str = "AUTO"):
    if device not in _EMBEDDER:
        from llm.clip_index import ClipEmbedder
        emb = ClipEmbedder(device=device)
        emb.load()
        _EMBEDDER[device] = emb
    return _EMBEDDER[device]


def _progress(job: Job, task: str):
    """A (done, total) callback that also carries cancellation into index
    builds, which have no cancel flag of their own."""
    def cb(done, total):
        job.set_progress(done, total, task)
        job.check_cancel()
    return cb


# The frame index is shared with chapters and composition signals, and
# load_or_build replaces it whenever the interval differs, so searches keep the
# interval everything else builds it at rather than offering their own.
INDEX_INTERVAL = 1.0


def start_visual_search(jobs: JobManager, video_path: str, query: str,
                        top_k: int = 20) -> dict:
    """Text search over the video's whole-frame index (./cache/clip/)."""
    path = _existing_file(video_path)
    query = (query or "").strip()
    if not query:
        raise ValueError("query is empty")
    top_k = max(1, min(int(top_k), 500))
    interval = INDEX_INTERVAL

    def run(job: Job) -> dict:
        from llm.clip_index import (cache_path_for, load_or_build, log_odds,
                                    score_embeddings)

        emb = _embedder()
        job.log(f"🔎 Indexing {os.path.basename(path)} every {interval:g}s")
        idx = load_or_build(path, cache_path_for(path), interval=interval,
                            embedder=emb, model_id=emb.model_id,
                            progress=_progress(job, "Indexing frames"))
        job.check_cancel()
        if len(idx) == 0:
            return {"query": query, "frames_indexed": 0, "matches": []}
        emb.set_query(query)
        labels = emb.embed_query_labels()
        scale = idx.meta.get("logit_scale") or emb.logit_scale
        probs = score_embeddings(idx.embeddings, labels, scale)
        # Rank by margin: at a high logit scale many good frames round to a
        # probability of 1.0, and the margin still orders them.
        margins = log_odds(idx.embeddings, labels, scale)
        # As places, not frames: a match lasts seconds, so the best frames of
        # a ranking are mostly each other's neighbours and a list of them
        # shows far fewer different things than its length says.
        from llm.more_like_these import moments

        row = {round(float(t), 3): i for i, t in enumerate(idx.timestamps)}
        found = moments(idx.timestamps, margins, top_k)
        return {
            "query": query,
            "frames_indexed": len(idx),
            "matches": [{
                **_moment(m),
                "score": round(float(probs[row[round(m.timestamp, 3)]]), 4),
                "margin": round(m.score, 3),
            } for m in found],
        }

    job = jobs.submit("visual_search", {
        "video_path": path, "query": query, "top_k": top_k,
    }, run)
    return {"job_id": job.id, "status": job.status}


def _moment(m) -> dict:
    """A moment as numbers: where to look, and the stretch it covers."""
    return {"timestamp": round(m.timestamp, 3),
            "start": round(m.start, 3), "end": round(m.end, 3)}


def more_like_these(video_path: str, timestamps: Sequence[float],
                    top_k: int = 20) -> dict:
    """The moments of a video most like the frames at `timestamps`, from the
    whole-frame index a visual search saved. No model and no scan."""
    path = _existing_file(video_path)
    examples = [float(t) for t in (timestamps or ())]
    if not examples:
        raise ValueError("timestamps is empty: give at least one confirmed match")
    top_k = max(1, min(int(top_k), 500))

    from llm.clip_index import ClipFrameIndex, cache_path_for
    from llm.clip_prefilter import MODEL_ID
    from llm.more_like_these import example_rows, more_like

    cache = cache_path_for(path)
    index = ClipFrameIndex.load(cache) if os.path.exists(cache) else None
    if index is None or not len(index) or not index.matches(path, MODEL_ID):
        raise ValueError("this video has no frame index yet: run "
                         "start_visual_search on it first")
    outside = [t for t in examples if not example_rows(index, [t])]
    if outside:
        raise ValueError(f"not in the indexed part of the video: {outside} "
                         f"(indexed {float(index.timestamps.min()):g}"
                         f"-{float(index.timestamps.max()):g} s)")
    found = more_like(index, examples, top_k)
    return {
        "examples": examples,
        "frames_indexed": len(index),
        "matches": [{**_moment(m), "likeness": round(m.score, 4),
                     "frames": m.frames} for m in found],
    }


def start_expression_scan(jobs: JobManager, video_path: str,
                          labels: Optional[Sequence[str]] = None,
                          min_confidence: float = 0.0,
                          rescan: bool = False) -> dict:
    """The face scan (./cache/<video>_faces.json) as time ranges per class."""
    from modules.vision.face_emotions import EMOTION_LABELS

    path = _existing_file(video_path)
    wanted = [str(l).strip().lower() for l in (labels or ()) if str(l).strip()]
    unknown = sorted(set(wanted) - set(EMOTION_LABELS))
    if unknown:
        raise ValueError(f"Unknown expression(s): {', '.join(unknown)}. "
                         f"Known: {', '.join(EMOTION_LABELS)}")
    min_confidence = max(0.0, min(float(min_confidence), 1.0))

    def run(job: Job) -> dict:
        from modules.media.video_probe import probe_video as _probe
        from modules.vision import face_scan
        from modules.vision.face_emotions import EmotionClassifier

        if not EmotionClassifier().available():
            raise RuntimeError("The expression model is not installed "
                               "(emotions-recognition-retail-0003).")
        seconds = face_scan.scan_video(
            path, use_cache=not rescan, cancel_fn=job.cancel_flag.is_set,
            progress_fn=lambda sec, total: job.set_progress(
                int(sec), int(total), "Reading faces"),
            log_fn=job.log)
        job.check_cancel()
        duration = float(dict(_probe(path)).get("duration") or 0.0) or None
        counts = face_scan.label_counts(seconds)
        return {
            "video_path": path,
            "scan_file": os.path.abspath(face_scan.cache_path_for(path)),
            "duration": duration,
            "seconds_with_a_readable_face": len(seconds),
            "seconds_by_expression": counts,
            "ranges": {
                label: [
                    {"start": round(start, 2), "end": round(end, 2)}
                    for start, end in face_scan.segments_for(
                        seconds, label, min_confidence=min_confidence,
                        duration=duration)]
                for label in (wanted or [l for l in EMOTION_LABELS
                                         if l != "neutral" and counts.get(l)])
            },
        }

    job = jobs.submit("expression_scan", {
        "video_path": path, "labels": wanted, "min_confidence": min_confidence,
        "rescan": bool(rescan),
    }, run)
    return {"job_id": job.id, "status": job.status}


def _roi(roi: Sequence[float]) -> tuple:
    vals = tuple(float(v) for v in (roi or ()))
    if len(vals) != 4:
        raise ValueError("roi must be [x, y, width, height], each 0..1")
    x, y, w, h = vals
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1
            and x + w <= 1.0001 and y + h <= 1.0001):
        raise ValueError("roi must lie inside the frame: [x, y, width, height], each 0..1")
    return vals


def _edition_module(name: str):
    """Import a module that only some editions ship, by name.

    The package is the same in every edition, and the tools that need these
    modules are listed only where they exist (``has_example_search`` and the
    rest). A static import would be a promise this file cannot keep in an
    edition without the module, and the local-import check is right to fail
    it. Raises ImportError where the module is absent, as the import did.
    """
    import importlib
    return importlib.import_module(name)


def has_example_search() -> bool:
    """True where this edition ships search by example (llm/example_search.py).
    Looked up, not imported, so listing tools never loads CLIP."""
    import importlib.util
    try:
        return importlib.util.find_spec("llm.example_search") is not None
    except (ImportError, ValueError):
        return False


def start_example_search(jobs: JobManager, video_path: str, roi: Sequence[float],
                         name: str, example_timestamps: Sequence[float] = (),
                         interval: float = 1.5, threshold: Optional[float] = None,
                         top_k: int = 100) -> dict:
    """Find more like this: the region `roi` at `example_timestamps` is the
    example; every other sampled frame's same region is scored against it."""
    path = _existing_file(video_path)
    box = _roi(roi)
    name = (name or "").strip()
    if not name:
        raise ValueError("name is empty")
    examples = tuple(float(t) for t in (example_timestamps or ()))
    interval = float(interval)
    if interval <= 0:
        raise ValueError("interval must be positive")
    top_k = max(1, min(int(top_k), 1000))

    def run(job: Job) -> dict:
        example_search = _edition_module("llm.example_search")

        if threshold is None:
            thr = example_search.DEFAULT_THRESHOLD
        else:
            thr = float(threshold)
        # Same cache file the GUI's region search uses for this video and name.
        os.makedirs("./cache", exist_ok=True)
        safe = "".join(c if c.isalnum() else "_" for c in name)
        cache_path = os.path.join(
            "./cache", f"cropidx_{os.path.basename(path)}_{safe}.npz")
        findings, _category, index = example_search.search_region_in_video(
            path, box, name, example_timestamps=examples, interval=interval,
            threshold=thr, top_k=top_k, embedder=_embedder(),
            cache_path=cache_path, scan_id=f"region_{name}",
            progress=_progress(job, "Indexing region"))
        return {
            "name": name,
            "roi": list(box),
            "example_timestamps": list(examples),
            "threshold": thr,
            "frames_indexed": len(index),
            "matches": [{"timestamp": round(f["timestamp"], 3),
                         "score": round(f["confidence"], 4)} for f in findings],
        }

    job = jobs.submit("example_search", {
        "video_path": path, "roi": list(box), "name": name,
        "example_timestamps": list(examples), "interval": interval,
        "threshold": threshold, "top_k": top_k,
    }, run)
    return {"job_id": job.id, "status": job.status}


def has_counter_check() -> bool:
    """True where this edition ships the on-screen counter check
    (modules/vision/counter_detect.py)."""
    import importlib.util
    try:
        return importlib.util.find_spec("modules.vision.counter_detect") is not None
    except (ImportError, ValueError):
        return False


SENSITIVITIES = ("low", "medium", "high")


def _clips_from_report(report_json: str) -> list:
    import json

    with open(_existing_file(report_json), encoding="utf-8") as fh:
        report = json.load(fh)
    return [(float(s["start"]), float(s["end"]))
            for s in report.get("segments") or []]


def start_counter_check(jobs: JobManager, video_path: str, roi: Sequence[float],
                        clips: Optional[Sequence[Sequence[float]]] = None,
                        report_json: Optional[str] = None,
                        sensitivity: str = "medium") -> dict:
    """Read an on-screen tally in `roi`: every time it goes up, an event
    provably happened. Reports each tick's time and which ones the given clips
    (or a run's report) cover."""
    path = _existing_file(video_path)
    box = _roi(roi)
    if sensitivity not in SENSITIVITIES:
        raise ValueError(f"sensitivity must be one of {SENSITIVITIES}")
    if clips is not None:
        spans = [(float(a), float(b)) for a, b in clips]
    elif report_json:
        spans = _clips_from_report(report_json)
    else:
        spans = []

    def run(job: Job) -> dict:
        evaluate_counter = _edition_module("modules.vision.counter_detect").evaluate_counter

        def progress(fraction):
            job.set_progress(round(fraction * 100), 100, "Reading the counter")
            job.check_cancel()

        job.log(f"🔢 Reading the counter in {list(box)} against {len(spans)} clip(s)")
        rep = evaluate_counter(path, box, spans, sensitivity=sensitivity,
                               progress_cb=progress)
        values = rep.values if rep.values_confident else []
        ticks = []
        for i, t in enumerate(rep.increments):
            tick = {"time": round(float(t), 2),
                    "covered": any(abs(float(t) - h) < 1e-6 for h in rep.match.hits)}
            # values[0] is the state before the first tick.
            if values and i + 1 < len(values):
                tick["value"] = values[i + 1]
            ticks.append(tick)
        return {
            "roi": list(box),
            "ticks": ticks,
            "covered": len(rep.match.hits),
            "missed": len(rep.match.misses),
            "recall": round(rep.match.recall, 3),
            "values_read": rep.values_confident,
            "first_value": values[0] if values else None,
            "suggested_spans": [[round(a, 2), round(b, 2)]
                                for a, b in rep.suggested_spans],
            "samples": rep.sample_count,
        }

    job = jobs.submit("counter_check", {
        "video_path": path, "roi": list(box), "clips": len(spans),
        "report_json": report_json, "sensitivity": sensitivity,
    }, run)
    return {"job_id": job.id, "status": job.status}


def has_counter_guided() -> bool:
    """True where this edition ships counter-guided runs
    (modules/segments/counter_guided.py)."""
    import importlib.util
    try:
        return importlib.util.find_spec("modules.segments.counter_guided") is not None
    except (ImportError, ValueError):
        return False


def start_counter_guided_run(jobs: JobManager, video_path: str, roi: Sequence[float],
                             classes: Sequence[str], output_name: Optional[str] = None,
                             before_peak: float = 15.0, after_peak: float = 5.0,
                             search_before: float = 10.0, search_after: float = 60.0,
                             sensitivity: str = "medium") -> dict:
    """One clip per value of an on-screen counter, placed where the action
    model scores `classes` highest near that value."""
    path = _existing_file(video_path)
    box = _roi(roi)
    classes = [str(c).strip() for c in (classes or []) if str(c).strip()]
    if not classes:
        raise ValueError("classes is empty")
    if sensitivity not in SENSITIVITIES:
        raise ValueError(f"sensitivity must be one of {SENSITIVITIES}")
    before_peak, after_peak = float(before_peak), float(after_peak)
    if not (0 <= before_peak <= 120 and 0 <= after_peak <= 120
            and before_peak + after_peak >= 1):
        raise ValueError("before_peak and after_peak must be 0..120 seconds "
                         "and add up to at least 1")
    stem = (output_name or "").strip() or (
        os.path.splitext(os.path.basename(path))[0] + "_counted")
    stem = os.path.splitext(os.path.basename(stem))[0]
    output = os.path.join(os.path.dirname(path), stem + ".mp4")

    def run(job: Job) -> dict:
        counter_guided = _edition_module("modules.segments.counter_guided")

        try:
            record = counter_guided.run(
                path, box, classes, output, sensitivity=sensitivity,
                before_peak=before_peak, after_peak=after_peak,
                before=float(search_before),
                after=float(search_after), log=job.log,
                progress=lambda cur, tot, task: job.set_progress(cur, tot, task),
                cancel_flag=job.cancel_flag)
        except InterruptedError:
            raise JobCancelled()
        spans = [(e["start"], e["end"]) for e in record["events"]
                 if e.get("start") is not None]
        live = (show_live(path, spans, "counter-guided run") if spans
                else {"live": False, "why": "no clips"})
        return {
            "live": live,
            "output": record["output"],
            "clips_dir": record["clips_dir"],
            "events_json": record["events_json"],
            "values_read": record["values_read"],
            # Saved as the video's newest highlight version: the timeline
            # viewer opens on these clips.
            "in_timeline_viewer": bool(record.get("timeline")),
            "events": [{k: e.get(k) for k in
                        ("value", "appeared", "search", "start", "end", "peak",
                         "score", "cls")}
                       for e in record["events"]],
        }

    job = jobs.submit("counter_guided_run", {
        "video_path": path, "roi": list(box), "classes": classes,
        "output": output, "before_peak": before_peak, "after_peak": after_peak,
        "search": [search_before, search_after], "sensitivity": sensitivity,
    }, run)
    return {"job_id": job.id, "status": job.status}


# The app turns a command away while its timeline viewer is still being built
# (seconds on a long video): opening a second one mid-build is what it refuses.
STILL_OPENING = "still opening"


def _send_when_ready(live_link, cmd: str, args: dict, *, wait: float = 60.0,
                     sleep=time.sleep, clock=time.monotonic):
    """``live_link.send``, retried while the app says its viewer is still
    opening; any other answer or error is returned or raised as it came."""
    start = clock()
    while True:
        try:
            return live_link.send(cmd, args)
        except live_link.LiveLinkError as e:
            if STILL_OPENING not in str(e) or clock() - start >= wait:
                raise
        sleep(1.0)


def show_live(video_path: str, spans: Sequence[Sequence[float]], note: str) -> dict:
    """Put clips on the running app's edit timeline, if an app is listening.

    Where the edition has a live link (modules/system/live_link.py) and the
    app is open, the timeline viewer opens on the video (or is already open)
    and its edit timeline takes the clips at once, undoable there. Otherwise
    nothing happens and the reason is returned: the clips are on disk either
    way, so the next open shows them."""
    try:
        live_link = _edition_module("modules.system.live_link")
    except ImportError:
        return {"live": False, "why": "this edition has no live link"}
    try:
        result = _send_when_ready(live_link, "show_clips", {
            "video_path": video_path, "clips": [list(s) for s in spans], "note": note})
    except live_link.LiveLinkError as e:
        return {"live": False, "why": str(e)}
    if result is None:
        return {"live": False, "why": "the app is not running"}
    return {"live": True, **result}


def set_timeline_clips(video_path: str, clips: Sequence[Sequence[float]],
                       note: Optional[str] = None) -> dict:
    """Save `clips` as the video's newest highlight version.

    The timeline viewer's edit timeline opens on the newest version when no run
    has just finished, so opening this video there shows exactly these clips,
    to adjust and export in the app. A run started afterwards replaces them."""
    from modules.media.video_cache import VideoAnalysisCache
    from modules.media.video_probe import probe_video

    path = _existing_file(video_path)
    duration = float(probe_video(path).get("duration") or 0)
    spans = []
    for clip in clips or []:
        start, end = (float(v) for v in clip)
        if duration:
            start, end = max(0.0, start), min(duration, end)
        if end - start < 0.5:
            raise ValueError(f"Clip {list(clip)} is empty or outside the video "
                             f"(0-{duration:.1f} s)")
        spans.append((round(start, 2), round(end, 2)))
    if not spans:
        raise ValueError("No clips given.")
    spans.sort()
    reason = (note or "set over MCP").strip()
    saved = VideoAnalysisCache(cache_dir="./cache").save_highlight_segments(
        path, {"source": "mcp", "note": reason}, spans,
        [{"score": 1.0, "signals": {"chosen": 1.0}, "primary_reason": reason}
         for _ in spans],
        score_info={"source": "mcp"})
    if not saved:
        raise RuntimeError("The video's analysis cache refused the clips; the debug "
                           "log says why.")
    live = show_live(path, spans, reason)
    return {"video": path, "clips": [list(s) for s in spans], "count": len(spans),
            "total_seconds": round(sum(e - s for s, e in spans), 2),
            "live": live,
            "next": ("On the app's edit timeline now; Ctrl+Z there takes them back."
                     if live.get("live") else
                     "Open this video in the timeline viewer: its edit timeline "
                     "holds these clips, ready to adjust and export.")}


def seek_timeline(video_path: str, seconds: float) -> dict:
    """Move the running app's timeline viewer to ``seconds`` of ``video_path``."""
    path = _existing_file(video_path)
    seconds = float(seconds)
    if seconds < 0:
        raise ValueError("seconds must be 0 or more")
    try:
        live_link = _edition_module("modules.system.live_link")
    except ImportError:
        return {"live": False, "why": "this edition has no live link"}
    try:
        result = _send_when_ready(live_link, "seek", {"video_path": path, "seconds": seconds})
    except live_link.LiveLinkError as e:
        return {"live": False, "why": str(e)}
    if result is None:
        return {"live": False, "why": "the app is not running"}
    return {"live": True, **result}


def show_report(video_path: str, report_path: str, popped: Optional[bool] = None) -> dict:
    """Show an HTML report in the running app's timeline viewer on
    ``video_path``, where its marked times move the playhead (see
    docs/REPORT-PANEL.md). ``popped``: True for a window of its own, False for
    the viewer's Report tab, None to keep where the user put it."""
    path = _existing_file(video_path)
    report = _existing_file(report_path)
    if not report.lower().endswith((".html", ".htm")):
        raise ValueError("report_path must be an .html page")
    try:
        live_link = _edition_module("modules.system.live_link")
    except ImportError:
        return {"live": False, "why": "this edition has no live link"}
    args = {"video_path": path, "report_path": report}
    if popped is not None:
        args["popped"] = bool(popped)
    try:
        result = _send_when_ready(live_link, "show_report", args)
    except live_link.LiveLinkError as e:
        return {"live": False, "why": str(e)}
    if result is None:
        return {"live": False, "why": "the app is not running"}
    return {"live": True, **result}


OVERLAY_MODES = ("off", "cache", "realtime", "precomp")
OVERLAY_SHAPES = ("boxes", "outlines")


def set_overlay(video_path: str, mode: str = "cache", shape: Optional[str] = None,
                seconds: Optional[float] = None) -> dict:
    """Switch the running app's timeline viewer overlay for ``video_path``.

    ``mode``: off, cache (detections from the analysis cache), realtime (the
    current frame recognised live) or precomp (the pre-rendered annotated
    video). ``shape``: boxes or outlines, for the cache and realtime modes;
    omitted keeps the viewer's choice. ``seconds`` also moves the playhead.
    """
    path = _existing_file(video_path)
    mode = str(mode or "").strip().lower()
    if mode not in OVERLAY_MODES:
        raise ValueError(f"mode must be one of {OVERLAY_MODES}")
    if shape is not None:
        shape = str(shape).strip().lower()
        if shape not in OVERLAY_SHAPES:
            raise ValueError(f"shape must be one of {OVERLAY_SHAPES}")
    if seconds is not None and float(seconds) < 0:
        raise ValueError("seconds must be 0 or more")
    try:
        live_link = _edition_module("modules.system.live_link")
    except ImportError:
        return {"live": False, "why": "this edition has no live link"}
    args = {"video_path": path, "mode": mode}
    if shape is not None:
        args["shape"] = shape
    if seconds is not None:
        args["seconds"] = float(seconds)
    try:
        result = _send_when_ready(live_link, "overlay", args)
    except live_link.LiveLinkError as e:
        return {"live": False, "why": str(e)}
    if result is None:
        return {"live": False, "why": "the app is not running"}
    return {"live": True, **result}


def check_examples(path: str, start: bool = True) -> dict:
    """Open a file of labelled boxes in the running app's check window."""
    try:
        live_link = _edition_module("modules.system.live_link")
    except ImportError:
        return {"live": False, "why": "this edition has no live link"}
    try:
        result = live_link.send("check_examples", {"path": os.path.abspath(path),
                                                   "start": bool(start)}, timeout=30.0)
    except live_link.LiveLinkError as e:
        return {"live": False, "why": str(e)}
    if result is None:
        return {"live": False, "why": "the app is not running"}
    return {"live": True, **result}


def restart_app(wait: bool = True, timeout: float = 120.0, *,
                sleep=time.sleep, clock=time.monotonic) -> dict:
    """Ask the running app to close and start again (so code changed on disk
    is what runs), reopening the video and moment its timeline viewer showed.

    The app refuses while a run, analysis or download is in progress, and says
    which. With ``wait`` this returns once the new app answers, or says it has
    not within ``timeout`` seconds.
    """
    try:
        live_link = _edition_module("modules.system.live_link")
    except ImportError:
        return {"live": False, "why": "this edition has no live link"}
    try:
        result = live_link.send("restart", {}, timeout=30.0)
    except live_link.LiveLinkError as e:
        return {"live": False, "why": str(e)}
    if result is None:
        return {"live": False, "why": "the app is not running"}
    out = {"live": True, **result}
    if not wait:
        return out
    # The old app closes ~0.3 s after answering; give it time to be gone before
    # a ping could still reach it.
    # Back means answering and, when a video was to be reopened, showing it:
    # a command sent before that would find no viewer and open a second one.
    want = os.path.normcase(os.path.abspath(result["reopen"])) if result.get("reopen") else None
    start = clock()
    sleep(2.0)
    while clock() - start < timeout:
        try:
            ping = live_link.send("ping", {}, timeout=5.0)
        except live_link.LiveLinkError:
            ping = None
        if ping is not None:
            shown = ping.get("timeline_video")
            ready = not ping.get("viewer_opening") and (
                want is None or (shown and os.path.normcase(os.path.abspath(shown)) == want))
            if ready:
                out["back_after_s"] = round(clock() - start, 1)
                return out
        sleep(1.0)
    out["back_after_s"] = None
    out["why"] = f"the app did not answer within {timeout:.0f} s; it may still be starting"
    return out


def get_job(jobs: JobManager, job_id: str, log_lines: int = 20) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise ValueError(f"No such job: {job_id}")
    return job.snapshot(log_lines=max(0, min(int(log_lines), 300)))


def list_jobs(jobs: JobManager) -> dict:
    return {"jobs": [j.snapshot(log_lines=0) for j in jobs.all()]}


def cancel_job(jobs: JobManager, job_id: str) -> dict:
    job = jobs.cancel(job_id)
    if job is None:
        raise ValueError(f"No such job: {job_id}")
    return {"job_id": job.id, "status": job.status,
            "cancel_requested": job.cancel_flag.is_set()}
