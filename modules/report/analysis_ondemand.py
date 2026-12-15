"""On-demand single-analysis runners for the timeline viewer.

The timeline viewer is otherwise read-only over whatever the main GUI already
computed. When a cache is missing actions, objects, or a transcript, the user
had to go back to the first GUI and re-run the whole pipeline. This module lets
the viewer run *one* analysis on the loaded video and fold the result straight
into the cache.

Design:
- Thin wrappers over the same entry points the pipeline uses
  (`get_transcript_segments`, `run_action_detection`, `run_object_detection_single`
  fed the YOLOX detector), so behaviour and model choice never drift
  from a full run.
- The *advanced* knobs stay in the first GUI. Here we read that GUI's saved
  `config.yaml` for defaults (Whisper model, object list, confidence, sample
  rate, YOLO model size), so a viewer button runs "what the main GUI is
  currently set to".
- Every heavy import (torch, whisper, openvino) lives inside the function
  that needs it, so importing this module stays cheap and the viewer never
  hard-depends on a model runtime at construction time.
- Each runner takes a uniform `progress(current, total, task, details)`
  callback — the shape all three underlying functions already emit — and an
  optional `cancel` `threading.Event`. Each returns data already in the
  on-disk cache shape (see `pipeline.collect_analysis_data`), so the caller
  only has to merge and redraw.
"""
from __future__ import annotations

import os
from typing import Callable, Optional

ProgressFn = Optional[Callable[[int, int, str, str], None]]


def analysis_defaults() -> dict:
    """Read the main GUI's config.yaml for the settings these runs need.

    Best-effort: a missing file or key falls back to the same defaults the
    pipeline uses, so the viewer still works on a fresh install.
    """
    cfg = {}
    try:
        from modules.system.app_paths import config_path
        path = config_path("config.yaml")
    except Exception:
        path = "config.yaml"
    try:
        if os.path.exists(path):
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}

    objects_cfg = cfg.get("objects", {}) or {}
    transcript_cfg = cfg.get("transcript", {}) or {}
    advanced_cfg = cfg.get("advanced", {}) or {}

    return {
        "action_list": list((cfg.get("actions", {}) or {}).get("interesting", []) or []),
        "object_list": list(objects_cfg.get("interesting", []) or []),
        # config stores confidence as a 0-100 int (30 → 0.30)
        "object_confidence": float(objects_cfg.get("confidence", 30)) / 100.0,
        "object_frame_skip": int(advanced_cfg.get("object_frame_skip", 10) or 10),
        "yolo_model_size": str(advanced_cfg.get("yolo_model_size", "n") or "n"),
        "yolo_type": advanced_cfg.get("yolo_type", "standard") or "standard",
        "yolo_custom_model_path": advanced_cfg.get("yolo_custom_model_path") or "",
        # Which action decoders the main window is set to. Read here so an
        # on-demand run uses the models the user picked, rather than whatever
        # `run_action_detection`'s own defaults happen to be.
        "whisper_model": transcript_cfg.get("model", "base") or "base",
        "language": transcript_cfg.get("source_lang", "en") or "en",
        "transcript_enabled": bool(transcript_cfg.get("enabled", False)),
        "search_keywords": list(transcript_cfg.get("search_keywords", []) or []),
        "sample_rate": int(advanced_cfg.get("sample_rate", 5) or 5),
        "action_frames": int(advanced_cfg.get("action_frames", 4) or 4),
        "frame_skip": int(advanced_cfg.get("frame_skip", 5) or 5),
    }


# --------------------------------------------------------------------------- #
# Transcript
# --------------------------------------------------------------------------- #
def _write_transcript_sidecar(video_path: str, segments: list, *,
                              only_if_missing: bool = False, log=print) -> None:
    """Write the plain-text `<video>_transcript.txt` the Transcript tab reads."""
    try:
        base = os.path.splitext(video_path)[0]
        path = f"{base}_transcript.txt"
        if only_if_missing and os.path.exists(path):
            return
        from modules.audio.transcript_srt import create_enhanced_transcript
        with open(path, "w", encoding="utf-8") as f:
            f.write(create_enhanced_transcript(segments))
        log(f"✅ Transcript saved: {path}")
    except Exception as e:
        log(f"⚠️ Could not write transcript sidecar: {e}")


def cached_transcript(video_path: str, *, language: Optional[str] = None,
                      log=print) -> Optional[dict]:
    """The transcript already in this video's cache, when it can stand in for a
    fresh one — otherwise ``None``.

    Transcription is the most expensive thing either surface can start, and some
    of what the buttons offer is *derived* from a transcript rather than being
    one: subtitles are an `.srt` written from segments, which the cache may
    already hold. Reuse is only sound when the cached transcript covers the
    whole video — a keyword-filtered one kept only the moments around the search
    words, so subtitles built from it would be full of holes — and when it is in
    the language this run asked for.

    Looks in every cache file the video owns, not just the newest: a video here
    had a 1362-segment transcript in one file and an empty one in its sibling.
    """
    wanted = language or analysis_defaults()["language"]
    best, rejected = None, []

    for data in read_caches(video_path):
        tr = (data or {}).get("transcript") or {}
        segments = tr.get("segments") or []
        if not segments:
            continue
        if tr.get("keyword_filtered"):
            rejected.append("ℹ️ The cached transcript covers only the keyword "
                            "matches — transcribing the whole video instead")
            continue
        cached_lang = tr.get("language")
        if wanted and wanted != "auto" and cached_lang and cached_lang != wanted:
            rejected.append(f"ℹ️ The cached transcript is '{cached_lang}' but this "
                            f"run asked for '{wanted}' — transcribing again")
            continue
        if best is None or len(segments) > len(best.get("segments") or []):
            best = tr

    if best is not None:
        return best
    if rejected:
        log(rejected[0])   # why the transcript that *is* there cannot be used
    return None


def run_transcript(video_path: str, *, model: Optional[str] = None,
                   language: Optional[str] = None, progress: ProgressFn = None,
                   cancel=None, log=print) -> dict:
    """Transcribe the video and return a cache-shaped `transcript` dict.

    Also writes the sibling `<video>_transcript.txt` the Transcript panel reads,
    matching the pipeline's behaviour.

    Always transcribes: this is the button whose whole purpose is producing a
    transcript, so pressing it with one already cached means "do it again" (a
    different model or language, or a cache you no longer trust). Runs that only
    *need* a transcript should ask `cached_transcript` first.
    """
    from modules.audio.transcript import get_transcript_segments, TranscriptionCancelled
    d = analysis_defaults()
    model = model or d["whisper_model"]
    language = language or d["language"]

    try:
        segments = get_transcript_segments(
            video_path, model_name=model, progress_fn=progress, log_fn=log,
            language=language, enable_diarization=False,
            # Cancel lands inside Whisper's decode loop, so pressing it during a
            # ten-minute chunk stops there instead of at the end of the chunk.
            should_cancel=(cancel.is_set if cancel is not None else None),
        )
    except TranscriptionCancelled:
        raise _Cancelled()
    if cancel is not None and cancel.is_set():
        raise _Cancelled()

    # Persist the plain-text sibling so the Transcript tab finds it on reopen.
    _write_transcript_sidecar(video_path, segments, log=log)

    return {
        "segments": segments or [],
        "language": language,
        "cached_full_transcript": True,
        "keyword_filtered": False,
    }


# --------------------------------------------------------------------------- #
# Subtitles
# --------------------------------------------------------------------------- #
def _band(progress: ProgressFn, lo: int, hi: int) -> ProgressFn:
    """Squeeze a sub-step's own 0-100 into ``[lo, hi]`` of the caller's bar.

    A run made of two long passes (transcribe, then translate) would otherwise
    have each of them drive the bar from 0 to 100 in turn, which reads as the
    work restarting.
    """
    if progress is None:
        return None

    def report(current, total, task="", details=""):
        try:
            frac = float(current) / float(total) if total else 0.0
        except Exception:
            frac = 0.0
        frac = max(0.0, min(1.0, frac))
        progress(int(lo + frac * (hi - lo)), 100, task, details)

    return report


def run_subtitles(video_path: str, *, model: Optional[str] = None,
                  language: Optional[str] = None, source_lang: Optional[str] = None,
                  target_lang: Optional[str] = None, reuse_cached: bool = True,
                  snap_to_shots: bool = False,
                  progress: ProgressFn = None, cancel=None, log=print) -> dict:
    """Write a full-video `.srt` next to the video, then return the same
    cache-shaped `transcript` dict `run_transcript` returns.

    Thin wrapper over `run_transcript` (so it also writes the `_transcript.txt`
    sidecar and folds identically into the cache) plus `create_srt_file`. When
    `target_lang` differs from the spoken language the subtitles are translated;
    the file is named `<video>_<lang>.srt` with the language actually written.

    Transcribes only when it has to. What this produces is the `.srt`, and a
    transcript of that video may already be sitting in the cache from an earlier
    run — re-deriving it costs minutes to hours for a file that takes seconds to
    write. `reuse_cached=False` forces a fresh pass.

    The spoken language is read off the transcript that ends up being used, so a
    reused one is labelled with *its* language rather than with what this run
    happened to ask for. `source_lang` is only a fallback for a transcript that
    does not record one.
    """
    # Transcribing owns the first stretch of the bar and translating the rest;
    # a reused transcript simply starts at the boundary.
    TRANSCRIBE_TO = 60

    tr = cached_transcript(video_path, language=language, log=log) if reuse_cached else None
    if not reuse_cached:
        log("ℹ️ Force reprocess is on: transcribing again instead of using the cache")
    if tr is not None:
        n = len(tr.get("segments") or [])
        log(f"✅ Using the transcript already in this video's cache ({n} segments) "
            f"— no re-transcription")
        if progress:
            progress(TRANSCRIBE_TO, 100, "Subtitles",
                     f"Reusing cached transcript ({n} segments)")
        # An older cache can predate the sidecar the Transcript tab reads, and
        # the run that would have written it is the one being skipped.
        _write_transcript_sidecar(video_path, tr.get("segments") or [],
                                  only_if_missing=True, log=log)
    else:
        tr = run_transcript(video_path, model=model, language=language,
                            progress=_band(progress, 0, TRANSCRIBE_TO),
                            cancel=cancel, log=log)
    segments = tr.get("segments", []) or []

    from modules.audio.transcript_srt import create_srt_file
    base = os.path.splitext(video_path)[0]
    src = tr.get("language") or language or source_lang or "en"
    translating = bool(target_lang and target_lang != src)
    out_lang = target_lang if translating else src
    # "auto" is a request to Whisper, not a language: a file called
    # `movie_auto.srt` names nothing. Untranslated, it is just the subtitles.
    srt_path = f"{base}.srt" if out_lang == "auto" else f"{base}_{out_lang}.srt"

    if cancel is not None and cancel.is_set():
        raise _Cancelled()

    # `snap_to_shots`: the cues are lined up with the video's shot changes
    # (modules/audio/shot_snap.py), which have to be found first.
    shot_changes = None
    if snap_to_shots and segments:
        from modules.audio import shot_snap
        from modules.segments.shot_boundaries import ShotDetectionCancelled
        log("🎬 Finding shot changes to time the subtitles to…")
        try:
            shot_changes = shot_snap.shot_changes(
                video_path, log_fn=log,
                should_cancel=(cancel.is_set if cancel is not None else None))
        except ShotDetectionCancelled:
            raise _Cancelled()

    if progress:
        progress(TRANSCRIBE_TO, 100, "Subtitles",
                 f"Translating {len(segments)} segments to {target_lang}..." if translating
                 else f"Writing {os.path.basename(srt_path)}...")

    # create_srt_file translates internally when target_lang != source_lang —
    # hundreds of LLM batches for a long video, and the second place a subtitle
    # run can sit for minutes, so it gets the rest of the bar.
    create_srt_file(segments, srt_path, source_lang=src,
                    target_lang=target_lang if translating else None,
                    progress_fn=_band(progress, TRANSCRIBE_TO, 98),
                    shot_changes=shot_changes, log_fn=log)
    log(f"✅ Subtitles saved: {srt_path}")
    return tr


# --------------------------------------------------------------------------- #
# Actions
# --------------------------------------------------------------------------- #
def _actions_to_cache(dets) -> list:
    """Normalize raw action detections to the on-disk cache shape. Mirrors
    pipeline.collect_analysis_data._actions_to_cache, tolerating 4/5/6-tuples."""
    out = []
    for det in dets or []:
        if len(det) == 6:
            ts, frame_id, action_id, score, name, _model = det
        elif len(det) == 5:
            ts, frame_id, action_id, score, name = det
        elif len(det) == 4:
            ts, frame_id, score, name = det
            action_id = -1
        else:
            continue
        out.append({
            "timestamp": float(ts),
            "frame_id": int(frame_id),
            "action_id": int(action_id),
            "confidence": float(score),
            "action_name": str(name),
        })
    return out


def run_actions(video_path: str, *, sample_rate: Optional[int] = None,
                interesting_actions: Optional[list] = None,
                progress: ProgressFn = None, cancel=None, log=print,
                preview_fn=None) -> list:
    """Run action recognition and return the cache-shaped `actions` list
    (every detection — the timeline's "show all" source).

    `interesting_actions` is an optional keep-list: blank/None detects and
    keeps all actions; a list narrows the result to those names (same filter
    the pipeline's `interesting_actions` applies).

    `preview_fn(frame_bgr, boxes, sec)` receives ~8 frames a second for the
    live preview window. An on-demand run is the *longest* thing this app does
    without showing anything — it detects over the whole video, exactly like
    the pipeline's stage, so it feeds the same window the pipeline does.
    Omitted, it detects silently as before."""
    # The same pass the pipeline runs: a head the user trained when one is
    # installed, otherwise actions by name. A blank list means any action
    # on the encoder's list (Kinetics-700).
    from modules.vision import action_siglip
    from modules.system.device_utils import detect_best_device
    keep = [a.strip() for a in (interesting_actions or []) if a and a.strip()] or None
    try:
        device = getattr(detect_best_device(log_fn=log), "openvino_device", "AUTO") or "AUTO"
    except Exception:
        device = "AUTO"
    detections, _bboxes = action_siglip.run_action_detection_siglip(
        video_path, device=device, interesting_actions=keep,
        progress_callback=progress, cancel_flag=cancel, log=log,
        preview_fn=preview_fn, frames_per_window=analysis_defaults()["action_frames"])
    if cancel is not None and cancel.is_set():
        raise _Cancelled()
    return _actions_to_cache(detections)


# --------------------------------------------------------------------------- #
# Objects
# --------------------------------------------------------------------------- #
def _load_yolo(d: dict, log=print, devices=None):
    """Load the object detector the way the pipeline does: the Advanced tab's
    standard / custom / mixed choice, resolved by
    ``modules.vision.detection_backend.build_object_detector``. The stock YOLOX models
    are fetched on first use from a source checkout.

    `devices` is the already-probed DeviceInfo when the caller has one: where it
    says ONNX Runtime reaches the GPU, the stock detector runs there instead.
    """
    from modules.vision.detection_backend import build_object_detector
    yolo_type = str(d.get("yolo_type") or "standard")
    mode = ("custom" if yolo_type == "custom"
            else "mixed" if "custom" in yolo_type else "coco")
    size = str(d.get("yolo_model_size") or "n").lower()
    prefer = "small" if size in ("n", "nano", "tiny") else "large"
    if mode == "coco" and devices is not None and getattr(devices, "onnx_dml_yolo", False):
        from object_recognition import directml_detector
        detector = directml_detector(prefer, log=log)
        if detector is not None:
            return detector
    detector, names = build_object_detector(
        mode=mode, custom_model_xml=d.get("yolo_custom_model_path") or "",
        device="AUTO", default_prefer=prefer,
        log=log, auto_install=True,
    )
    if detector is not None:
        log(f"✅ Object detector: {type(detector).__name__}, {len(names)} classes")
    return detector


def run_objects(video_path: str, objects: list, *, progress: ProgressFn = None,
                cancel=None, log=print, preview_fn=None) -> list:
    """Run object detection for the given class list and return the
    cache-shaped `objects` list `[{timestamp, objects, count}, ...]`.

    Raises ValueError if no classes were given — object detection has nothing
    to look for without a list.

    `preview_fn` feeds the live preview window, as in `run_actions`.
    """
    return run_objects_patch(video_path, objects, progress=progress, cancel=cancel,
                             log=log, preview_fn=preview_fn)["objects"]


def run_objects_patch(video_path: str, objects: list, *,
                      progress: ProgressFn = None, cancel=None, log=print,
                      preview_fn=None) -> dict:
    """One object-detection pass as a cache patch: `objects` *and*
    `object_bboxes`.

    The boxes are kept because this pass is the expensive one and they are the
    only thing the composition engine and the overlay can read: an on-demand
    run that dropped them left a video whose `objects` list said a class was
    there while no rule about it could ever fire, and the fix was a full
    pipeline run. (The same as the Pro edition's.)
    """
    objects = [o.strip() for o in (objects or []) if o and o.strip()]
    if not objects:
        raise ValueError("No object classes given — type at least one (e.g. person, car).")

    from object_recognition import run_object_detection_single
    from modules.system.device_utils import detect_best_device
    d = analysis_defaults()

    model = _load_yolo(d, log, devices=detect_best_device(log_fn=log))
    if model is None:
        raise RuntimeError(
            "Object detector unavailable — no usable model "
            "(run tools/get_yolox_model.py, or import a custom model).")

    det_by_sec, bboxes = run_object_detection_single(
        video_path, model, objects,
        log_fn=log, progress_fn=progress,
        frame_skip=d["object_frame_skip"],
        cancel_flag=cancel, draw_boxes=False,
        confidence_threshold=d["object_confidence"],
        preview_fn=preview_fn,
    )
    if cancel is not None and cancel.is_set():
        raise _Cancelled()

    return {
        "objects": [
            {"timestamp": int(sec), "objects": [str(o) for o in objs], "count": len(objs)}
            for sec, objs in sorted(det_by_sec.items())
        ],
        "object_bboxes": list(bboxes or []),
    }


# --------------------------------------------------------------------------- #
# Motion & scenes
# --------------------------------------------------------------------------- #
def run_motion(video_path: str, *, frame_skip: Optional[int] = None,
               progress: ProgressFn = None, cancel=None, log=print) -> dict:
    """Run scene-cut + motion detection and return a cache-shaped patch with
    `scenes`, `motion_events`, `motion_peaks` and `motion_curve`.

    One detector pass produces all three signals — which is why the three
    scoring rows share a single button. Runs on CPU (the universally-available
    device; the offline pipeline falls back to it too when there's no CUDA).
    """
    from modules.segments.motion_scene_detect_optimized import detect_scenes_motion_optimized
    d = analysis_defaults()
    fs = frame_skip if frame_skip is not None else d["frame_skip"]

    details = {}
    result = detect_scenes_motion_optimized(
        video_path, frame_skip=int(fs), device="cpu",
        cancel_flag=cancel, progress_callback=progress, details=details,
    )
    if cancel is not None and cancel.is_set():
        raise _Cancelled()
    scenes, motion_events, motion_peaks = result if (result and len(result) == 3) else ([], [], [])
    return {
        "scenes": [{"start": float(s), "end": float(e)} for s, e in scenes],
        "motion_events": [float(t) for t in motion_events],
        "motion_peaks": [float(t) for t in motion_peaks],
        "motion_curve": details.get("motion_curve"),
        # Movement that ends in stillness ("Sudden stop"); peaks are the
        # curve's tops. See modules/segments/motion_curve.py.
        "motion_stops": [float(t) for t in details.get("motion_stops") or []],
    }


SHOTS_FRAME_ACCURATE = "shot_boundaries"


def run_shots(video_path: str, *, progress: ProgressFn = None, cancel=None,
              log=print) -> dict:
    """Every cut, frame-accurate (modules/segments/shot_boundaries.py), as a
    cache patch: ``scenes`` and ``scenes_source``.

    Its own run because the motion pass's cuts are a by-product: it samples
    every few frames against a fixed threshold, so a cut between two shots of
    similar brightness, or a shot shorter than half a second, cannot be in it.
    On one 97-minute film it held 1129 shots where this finds 2044. Once this
    has run, a motion pass keeps these shots and replaces only the motion.
    """
    import hashlib
    import json
    import os

    from modules.segments import shot_boundaries

    # Cached per file, in the same place and shape as the Pro edition's
    # chapter pass, so either edition reuses the other's cuts.
    st = os.stat(video_path)
    key = hashlib.sha256(
        f"{os.path.abspath(video_path)}_{st.st_size}_{st.st_mtime}".encode()).hexdigest()
    path = os.path.join("./cache", "shots", key + ".json")
    found = None
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                found = [tuple(s) for s in json.load(fh)["shots"]]
            log(f"🎬 Reusing {len(found)} shots found earlier.")
        except Exception as exc:  # noqa: BLE001 - detect again
            print(f"run_shots: shot cache unreadable ({exc}); detecting again")
            found = None
    if found is None:
        if progress:
            progress(0, 1, "Shots", "Finding every cut…")

        def step(*args):
            if progress and len(args) >= 2 and args[1]:
                progress(args[0], args[1], "Shots", "Finding every cut…")
        try:
            result = shot_boundaries.detect_shots(
                video_path, progress_fn=step,
                should_cancel=(cancel.is_set if cancel is not None else None),
                log_fn=lambda m: print(m))
        except shot_boundaries.ShotDetectionCancelled as exc:
            raise _Cancelled() from exc
        found = [(round(a, 3), round(b, 3)) for a, b in result.shots]
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"video": os.path.basename(video_path),
                           "method": result.method, "shots": found}, fh)
        except OSError as exc:
            print(f"run_shots: shots not cached ({exc})")
    if cancel is not None and cancel.is_set():
        raise _Cancelled()
    if progress:
        progress(1, 1, "Shots", f"{len(found)} shots")
    return {"scenes": [{"start": float(s), "end": float(e)} for s, e in found],
            "scenes_source": SHOTS_FRAME_ACCURATE}


def keep_frame_accurate_shots(patch: dict, cache: Optional[dict]) -> dict:
    """A motion patch without its ``scenes`` when the cache already holds the
    frame-accurate ones - the motion pass's cuts would replace better cuts.
    A Shots patch (it carries ``scenes_source`` itself) always goes through."""
    if ((cache or {}).get("scenes_source") == SHOTS_FRAME_ACCURATE and "scenes" in patch
            and patch.get("scenes_source") != SHOTS_FRAME_ACCURATE):
        patch = {k: v for k, v in patch.items() if k != "scenes"}
    return patch


# --------------------------------------------------------------------------- #
# Audio peaks
# --------------------------------------------------------------------------- #
def run_audio(video_path: str, *, progress: ProgressFn = None,
              cancel=None, log=print) -> dict:
    """Run audio-peak detection (plus the waveform the timeline viewer draws)
    and return a cache-shaped patch under both the modern `audio` block and the
    legacy `audio_peaks` key."""
    from modules.audio.audio_peaks import extract_audio_peaks, extract_waveform_data
    if progress:
        progress(0, 1, "Audio", "Detecting audio peaks…")
    peaks = [float(t) for t in (extract_audio_peaks(video_path, cancel_flag=cancel) or [])]
    if cancel is not None and cancel.is_set():
        raise _Cancelled()
    try:
        waveform = extract_waveform_data(video_path)
    except Exception as e:
        log(f"⚠️ Waveform extraction failed: {e}")
        waveform = None
    if progress:
        progress(1, 1, "Audio", f"{len(peaks)} peaks")
    return {
        "audio_peaks": peaks,
        "audio": {"peaks": peaks, "waveform": waveform},
    }


# --------------------------------------------------------------------------- #
# Cache fold
# --------------------------------------------------------------------------- #
def _cache_files(video_path: str):
    """``(video_hash, [cache files])`` for a video — the shared discovery rule.

    Extracted so a reader and a writer can never disagree about which files
    belong to a video: the timeline viewer picks its file signature-first (then
    newest) rather than by glob order, so anything touching one file has to know
    about all of them.
    """
    from pathlib import Path
    from modules.media.video_cache import VideoAnalysisCache

    cache_dir = Path("./cache")
    cache_dir.mkdir(exist_ok=True)
    # Static hash: do NOT build a VideoAnalysisCache here. paths() calls this on
    # every file-watcher tick (several times per LiveReload._check), and
    # constructing the cache each time floods the UI thread — enough to starve a
    # Bluetooth audio callback while scrubbing. The hash needs no instance.
    video_hash = VideoAnalysisCache._get_video_hash(video_path)
    if not video_hash:
        return "", []
    return video_hash, sorted(cache_dir.glob(f"{video_hash}*.cache.json"))


def read_caches(video_path: str) -> list:
    """Every readable on-disk cache for a video, newest first.

    One video can own several cache files — the pipeline names them by
    parameter signature, and older runs leave a legacy `<hash>.cache.json`
    behind. `merge_into_cache` deliberately writes a result into *all* of them,
    so a reader hunting for one signal has to look in all of them too: the
    newest file is not necessarily the one holding the transcript.
    """
    import json

    out = []
    _hash, files = _cache_files(video_path)
    for path in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with open(path, "r", encoding="utf-8") as f:
                # Older caches' peaks read the new way (motion_curve.upgrade).
                from modules.segments.motion_curve import upgrade
                out.append(upgrade(json.load(f)))
        except Exception:
            continue
    return out


def read_cache(video_path: str) -> dict:
    """The newest on-disk cache for a video, or ``{}`` when there is none."""
    caches = read_caches(video_path)
    return caches[0] if caches else {}


def _classes_in(bboxes: list) -> set:
    """Every detection class named anywhere in a cached box list."""
    return {str(name)
            for entry in bboxes or []
            for name in (entry.get("objects") or [])}


def _without_classes(bboxes: list, classes: set) -> list:
    """A box list with every detection of *classes* removed, index-wise.

    Used before folding in a fresh pass for those same classes. Whole entries
    are not dropped, because one entry holds every class seen in that frame and
    throwing it away would take the ones nothing re-detected with it — and the
    engine reads co-occurrence *within* a frame, so leaving two entries at one
    timestamp (an old one and a new one) would hide exactly the containments a
    spatial rule is asking about.
    """
    out = []
    for entry in bboxes or []:
        names = entry.get("objects") or []
        keep = [i for i, name in enumerate(names) if str(name) not in classes]
        if not keep:
            continue
        boxes = entry.get("bboxes") or []
        confs = entry.get("confidences") or []
        trimmed = dict(entry)
        trimmed["objects"] = [names[i] for i in keep]
        trimmed["bboxes"] = [boxes[i] for i in keep if i < len(boxes)]
        trimmed["confidences"] = [confs[i] for i in keep if i < len(confs)]
        for aligned in ("contours", "keypoints"):
            if entry.get(aligned) is not None:
                # Aligned with the boxes, so trimmed with them; left as it was,
                # every outline or pose after a removed class would sit on the
                # wrong box.
                values = entry.get(aligned) or []
                trimmed[aligned] = [values[i] if i < len(values) else None for i in keep]
        out.append(trimmed)
    return out


def fold_object_boxes(video_path: str, fresh: list, classes) -> list:
    """A fresh pass for *classes* laid over whatever else the cache holds.

    A per-class run must not cost the classes it did not look for: the cached
    boxes may be the output of an hours-long pipeline pass, and replacing the
    whole list because somebody re-detected one class throws that away.
    """
    cached = (read_cache(video_path) or {}).get("object_bboxes") or []
    return _without_classes(cached, {str(c) for c in classes}) + list(fresh or [])


def run_composition(video_path: str, *, cache_dir: str = "./cache",
                    progress: ProgressFn = None, cancel=None,
                    detect_fn=None, log=print) -> dict:
    """Apply ``composition_rules.yaml`` to a video, measuring what it needs.

    The engine is pure: it reads per-frame boxes and per-second signals and
    writes event names, and never touches the video or a detector. But in
    ``pipeline.py`` it only runs *inside* a fresh object-detection pass, so
    editing one rule meant re-detecting the whole video to see the effect —
    minutes or hours for a change that takes the engine milliseconds. This runs
    it on its own.

    It also *fetches its own inputs*, because a rule set says what it needs and
    making the user work that out was the remaining reason this was not simply
    a Run button. Signals named by the enabled rules are measured from the file
    here (cached, so the second run is instant), and if those rules read
    detection classes the cache does not have, ``detect_fn(classes, ...)`` is
    called to go and get them. Passing no ``detect_fn`` keeps the older
    behaviour of failing with "run object detection first" — the caller decides
    whether starting a long pass unasked is acceptable.

    Only what the *enabled* rules mention is measured, both ways round: an
    unticked rule costs nothing.

    Returns a cache patch containing the rebuilt ``objects`` list (plus
    ``object_bboxes`` when a detection pass ran here).

    Idempotent by construction: every name the current rule set can emit is
    stripped from the cached seconds before the new results are folded in, so
    running it repeatedly converges instead of accumulating duplicates. Because
    the strip list comes from the rules file, deleting a rule also removes its
    events on the next run.

    Composed boxes are deliberately NOT written back to ``object_bboxes``. That
    list is the detector's record; keeping derived entries out of it is what
    makes re-running safe, since a composed entry is otherwise
    indistinguishable from a detection.
    """
    from modules.system.app_paths import composition_rules_path
    from video_ai_editor.composition_engine import CompositionEngine

    rules_path = composition_rules_path()
    if not rules_path:
        raise RuntimeError(
            "No composition_rules.yaml found — add rules in the Advanced tab first.")

    from modules.rules import composition_signals

    cache = read_cache(video_path) or {}
    bboxes = cache.get("object_bboxes") or []
    needed = composition_signals.signal_names(rules_path)

    engine = CompositionEngine(rules_path)
    known = set(engine.event_names)
    if not known:
        raise RuntimeError(f"No events defined in {rules_path}.")

    # What the enabled rules read, and what of it is not here yet. Asked of the
    # rules rather than of the user: the file already says which classes the
    # spatial conditions name, so making somebody type them into the objects
    # field and press a second button was asking them to restate it.
    wanted_classes = set(engine.object_classes)
    absent = sorted(wanted_classes - _classes_in(bboxes)) if wanted_classes else []

    # A cache is only *required* when the rules read something out of it. Signal
    # conditions are measured from the file itself, so a rule set built from
    # them needs no previous analysis at all, and `merge_into_cache` seeds an
    # entry when there is none. Demanding one anyway meant the fastest thing in
    # the app -- applying rules that touch nothing but the audio -- was gated
    # behind the slowest, a full detection pass whose output those rules would
    # then ignore.
    if not cache and not needed and not (absent and detect_fn):
        raise RuntimeError("No analysis cache for this video — run an analysis "
                           "first, or use rules with signal conditions, which "
                           "need none.")
    if not bboxes and not needed and not (absent and detect_fn):
        raise RuntimeError(
            "No object boxes in the cache — run object detection first "
            "(the rules match against its boxes).")

    # Detection first: it is the long half, and the bar should be showing it
    # rather than sitting at zero through the audio measurement.
    detect_band = (0, 70) if needed else (0, 100)
    signal_band = (70, 100) if absent and detect_fn else (0, 100)

    fresh_objects = []
    detected = False
    if absent and detect_fn:
        log(f"🔍 Rules need {', '.join(absent)} — detecting "
            f"{len(wanted_classes)} class(es) first")
        # The whole set the rules read, not just the missing ones: a spatial
        # rule asks whether one class sits inside another *in the same frame*,
        # and two passes at different times produce two entries per timestamp
        # that no rule can join across.
        patch = detect_fn(sorted(wanted_classes),
                          progress=_band(progress, *detect_band), cancel=cancel)
        if cancel is not None and cancel.is_set():
            raise _Cancelled()
        fresh = list((patch or {}).get("object_bboxes") or [])
        if fresh:
            bboxes = _without_classes(bboxes, wanted_classes) + fresh
            fresh_objects = list((patch or {}).get("objects") or [])
            detected = True
        else:
            log("⚠️ Detection returned no boxes — spatial rules cannot fire.")

    # Only what the rules mention. The vocal measurement decodes the audio, so
    # gathering it for a purely spatial rule set would put a minute onto an
    # operation whose whole reason for existing is that it takes seconds.
    signals = {}
    if needed:
        # `vocal_signals` reports a bare 0..1 fraction; the on-demand bar takes
        # (current, total, task, details).
        band = _band(progress, *signal_band)
        vocal_progress = (None if band is None else
                          (lambda frac: band(int(float(frac) * 100), 100,
                                             "Composition", "Measuring audio…")))
        signals = composition_signals.gather(
            video_path, cache_dir=cache_dir, needed=needed,
            progress=vocal_progress, cancel=cancel, log_fn=log)
        if cancel is not None and cancel.is_set():
            raise _Cancelled()
    missing = sorted(needed - set(signals))
    if missing:
        # Named rather than silent: a rule referring to a signal nothing
        # supplied simply never fires, which is indistinguishable from a
        # threshold set too high.
        log(f"⚠️ No values for signal(s): {', '.join(missing)} — rules using "
            "them cannot fire.")
        if "expression" in missing:
            # The one input this cannot fetch for itself. A face scan needs a
            # model and a decode of the whole video, and starting one as a side
            # effect of a rule mentioning `expression` is a much longer wait
            # than anything else here does unasked.
            log("   ↳ expression comes from a face scan — run one from the "
                "timeline viewer first.")

    # The file's own length, so a closing edge guard knows where the end is.
    # Without it the engine falls back to how far the signals reach, which is
    # the same number for an audio rule and short of it for a spatial one.
    # Outlines, for the rules that asked. Traced only where boxes cannot
    # already answer, and kept in the cache so the next run reuses them.
    outlined = False
    if bboxes and (engine.outline_pairs or engine.keypoint_pairs):
        from modules.rules.rule_inputs import trace_for_rules
        report = trace_for_rules(video_path, bboxes, engine, cancel=cancel, log=log)
        if cancel is not None and cancel.is_set():
            raise _Cancelled()
        outlined = any((s or {}).get("frames") for s in report.values())

    duration = ((cache.get("video_metadata") or {}).get("duration")
                or (cache.get("video_duration") or None))
    composed, _composed_bb = engine.run(
        bboxes, signals, duration=float(duration) if duration else None)

    # Rebuild the per-second list: drop this rule set's previous output, keep
    # every real detection, then fold in the new events.
    by_sec: dict = {}
    for entry in (cache.get("objects") or []):
        sec = int(entry.get("timestamp", 0))
        names = [n for n in (entry.get("objects") or []) if n not in known]
        if names:
            by_sec[sec] = names
    # A pass run here contributes its detections too, or the classes it just
    # found would exist as boxes and be missing from the list the timeline and
    # the scorer read.
    for entry in fresh_objects:
        sec = int(entry.get("timestamp", 0))
        names = [n for n in (entry.get("objects") or []) if n not in known]
        if names:
            by_sec[sec] = sorted(set(by_sec.get(sec, [])) | set(names))
    for sec, names in composed.items():
        merged = set(by_sec.get(int(sec), [])) | set(names)
        by_sec[int(sec)] = sorted(merged)

    rebuilt = [
        {"timestamp": sec, "objects": names, "count": len(names)}
        for sec, names in sorted(by_sec.items())
    ]
    hits = sum(len(v) for v in composed.values())
    log(f"🧩 Composition: {hits} event-hit(s) over {len(composed)} second(s) "
        f"from {len(bboxes)} frames")
    # Also record WHICH names are derived, so the timeline can group them apart
    # from real detections. Written on every run so the list tracks the current
    # rules — a renamed or deleted rule stops being claimed as an event.
    out = {"objects": rebuilt, "composed_event_names": sorted(known)}
    # What each signal condition read over every run, so a bar can say how
    # deep, how loud, how sure - not only that its rule held.
    try:
        from modules.rules import rule_evidence
        from modules.rules.rule_explain import _load
        out["composed_evidence"] = rule_evidence.evidence(_load(rules_path), composed, signals)
    except Exception as e:  # noqa: BLE001 - evidence is an extra, never a failure
        log(f"⚠️ Could not record what the rules measured: {e}")
    if detected or outlined:
        # Only when a pass ran here. Composed boxes are still kept out (see
        # above); what goes back is the detector's own output, so the next run
        # finds the classes already there and skips straight to the rules.
        out["object_bboxes"] = bboxes
    return out


def merge_into_cache(video_path: str, patch: dict, *, seed: dict = None,
                     log=print) -> bool:
    """Fold one signal's result into a video's on-disk cache, leaving the other
    signals intact.

    The single fold path for every on-demand run, from either surface (the main
    window's per-signal buttons and the timeline viewer's Analyze panel): a
    per-signal run must *merge*, never overwrite the whole entry (the full
    pipeline writes every signal at once, so driving a single-signal run through
    it would clobber the rest).

    When the video has no cache yet, seeds a legacy `<hash>.cache.json`. Pass
    `seed` (e.g. the caller's in-memory cache_data) to carry any already-known
    signals into that fresh file rather than starting from just this patch.
    Best-effort.
    """
    try:
        import json
        from pathlib import Path
        from modules.media.video_cache import atomic_write_json

        cache_dir = Path("./cache")
        video_hash, matching = _cache_files(video_path)
        if not video_hash:
            log("⚠️ No video_hash; analysis not persisted")
            return False

        # Every write goes through atomic_write_json (tmp file + replace) rather
        # than open(..., "w"). A plain open truncates the destination before the
        # new content is written, so anything that stops the process mid-write --
        # a cancel, a crash, power loss, the OS killing a long run -- leaves a
        # half-written file where a complete cache used to be. Observed for real:
        # a run killed during this write truncated a cache mid-array and cost the
        # object_bboxes for a 60-minute video, which is expensive to regenerate.
        # A cache is derived data, but it is derived over hours.
        if matching:
            # Fold into EVERY matching cache file, not just the first: the
            # timeline viewer picks its file signature-first (then newest), which
            # isn't necessarily glob order, so updating only one can leave the
            # signal in a file the viewer never reads.
            wrote = 0
            for cache_file in matching:
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        disk = json.load(f)
                except Exception:
                    continue
                # Per file, against what that file holds: the main window's
                # Scan motion used to fold its coarse cuts over the Shots
                # run's frame-accurate ones, because only the viewer checked.
                disk.update(keep_frame_accurate_shots(patch, disk))
                atomic_write_json(Path(cache_file), disk)
                wrote += 1
            log(f"💾 Analysis merged → {wrote} cache file(s)")
            return wrote > 0
        else:
            cache_file = cache_dir / f"{video_hash}.cache.json"
            disk = dict(seed) if seed else {}
            disk.setdefault("video_path", str(video_path))
            disk["video_hash"] = video_hash
            disk.update(patch)
            # `cache_complete` is what VideoAnalysisCache.load trusts when it
            # decides the pipeline may skip a stage, so a file seeded from one
            # on-demand signal must not claim it: the next full run would skip
            # transcript, objects and actions on the strength of a single key,
            # and the user would see an empty result they can only fix by
            # forcing a reprocess. The timeline viewer reads these files itself
            # and never consults the flag, so the signal still survives a
            # restart either way -- which is what the seed is for.
            from modules.media.video_cache import holds_analysis
            disk["cache_complete"] = holds_analysis(disk)
            atomic_write_json(cache_file, disk)
            log(f"💾 Analysis merged → {cache_file.name}")
            return True
    except Exception as e:
        log(f"⚠️ Could not persist analysis: {e}")
        return False


class _Cancelled(Exception):
    """Raised when a cancel Event was set mid-run; the caller treats it as a
    quiet abort rather than an error."""
