"""The work behind each "Fix" button of the label check.

``training_report.health`` says what is wrong with a set of labels; each
finding names the kind of fix it needs. This module knows which pictures that
fix concerns and how to write the answer down. It draws nothing: the window is
``modules.ui.label_fixer``.

Every write reloads the store first and saves it whole afterwards, so an
answer is on disk the moment it is given, and stopping half way loses nothing.
"""
from __future__ import annotations

import json
import os
import random
import shutil
from collections import Counter, defaultdict
from typing import Iterable, Optional, Sequence

from modules.vision.label_store import (
    ACCEPTED, NEGATIVE, PENDING, REJECTED, LabelledBox, LabelStore, from_labeler_export, source_of,
)

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v")
# Boxes a person has drawn or corrected; never asked about again.
CHECKED = ("hand", "fixed")
# New frames keep at least this far from ones already labelled.
CLEAR_SECONDS = 2.0


# ── the clicking tool's exports ──────────────────────────────────────────

def read_labeler_folder(folder: str) -> tuple:
    """``(boxes, missing)`` from every ``tools/labeler.py`` export under ``folder``.

    An export names its clip without a folder, so the clip is looked for under
    ``folder``, nearest first. Where a clip was exported more than once the
    newest export counts, and folders starting with ``_`` (its backups) are
    skipped. ``missing`` lists clips that could not be found.
    """
    exports, clips = {}, defaultdict(list)
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith(("_", ".")))
        for name in sorted(names):
            path = os.path.join(root, name)
            if name.lower().endswith(VIDEO_EXTENSIONS):
                clips[name].append(path)
            if not name.endswith(".json"):
                continue
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                key = (str(data["video"]), os.path.basename(root))
                stamp = str(data.get("export_date") or "")
                if data["keyframes"] and stamp >= exports.get(key, ("",))[0]:
                    exports[key] = (stamp, path)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue                        # some other JSON

    boxes, missing = [], []
    for (video, label), (_, path) in sorted(exports.items()):
        try:
            found = from_labeler_export(path, verdict=ACCEPTED)
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        where = clips.get(os.path.basename(video), [])
        # labels/<class>/x.json belongs to <class>/x.mp4
        where = sorted(where, key=lambda p: os.path.basename(os.path.dirname(p)) != label)
        if where:
            for b in found:
                b.video = where[0]
        else:
            missing.append(video)
        boxes += found
    return boxes, missing


def import_labeler_folder(folder: str, store_path: str) -> dict:
    """Write a folder of exports as one label store. Never over an existing one."""
    if os.path.exists(store_path):
        raise FileExistsError(store_path)
    boxes, missing = read_labeler_folder(folder)
    lost = set(missing)
    store = LabelStore(store_path)
    store.extend(b for b in boxes if b.video not in lost)
    if not store.boxes:
        raise ValueError("No labels with a video beside them in that folder.")
    store.save()
    return {"boxes": len(store.boxes), "pictures": len({(b.video, b.time) for b in store.boxes}),
            "missing": missing}


# ── which pictures a fix concerns ────────────────────────────────────────

def pictures(store: LabelStore) -> dict:
    """``{(video, time): [accepted boxes]}``; a picture with nothing has ``[]``."""
    out: dict = {}
    for b in store.boxes:
        if b.verdict == ACCEPTED:
            out.setdefault((b.video, b.time), []).append(b)
        elif b.verdict == NEGATIVE:
            out.setdefault((b.video, b.time), [])
    return out


def spread(keys: Iterable) -> list:
    """The same pictures, one video after another: stopping early then still
    leaves something done in many videos rather than everything in one."""
    by_source = defaultdict(list)
    for key in sorted(keys):
        by_source[source_of(key[0])].append(key)
    queues, out = list(by_source.values()), []
    while queues:
        out += [q.pop(0) for q in queues]
        queues = [q for q in queues if q]
    return out


def to_redraw(store: LabelStore, classes: Sequence) -> list:
    """Pictures where a box of these classes still has the class's one size."""
    sizes = {name: Counter(_size(b) for b in store.accepted() if b.class_name == name)
             for name in classes}
    usual = {name: c.most_common(1)[0][0] for name, c in sizes.items() if c}
    return spread(key for key, boxes in pictures(store).items()
                  if any(b.class_name in usual and b.source not in CHECKED
                         and _size(b) == usual[b.class_name] for b in boxes))


def _size(b) -> tuple:
    return (round(b.box[2], 3), round(b.box[3], 3))


def with_all(store: LabelStore, classes: Sequence) -> list:
    """Pictures in which every one of these classes is marked."""
    want = set(classes)
    return spread(key for key, boxes in pictures(store).items()
                  if want <= {b.class_name for b in boxes})


def to_check(store: LabelStore) -> list:
    """Pictures with a first guess in them that nobody has confirmed. Training
    does not use them until somebody has."""
    return spread({(b.video, b.time) for b in store.pending()})


def shown(store: LabelStore, key: tuple) -> list:
    """What to put on the picture: accepted boxes and first guesses."""
    return [b for b in store.boxes if (b.video, b.time) == tuple(key)
            and b.verdict in (ACCEPTED, PENDING)]


def video_seconds(video: str) -> float:
    import cv2
    cap = cv2.VideoCapture(video)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        return cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps > 0 else 0.0
    finally:
        cap.release()


def new_frames(store: LabelStore, videos: Sequence, count: int,
               seconds=video_seconds, seed: Optional[int] = None) -> list:
    """``count`` moments spread over ``videos``, away from ones already labelled."""
    rng = random.Random(seed)
    taken = defaultdict(list)
    for b in store.boxes:
        taken[os.path.normcase(b.video)].append(b.time)
    out = []
    for i, video in enumerate(videos):
        share = count // len(videos) + (i < count % len(videos))
        length = seconds(video)
        if length <= 0 or not share:
            continue
        step = length / share
        for k in range(share):
            moment = round((k + rng.uniform(0.1, 0.9)) * step, 3)
            if all(abs(moment - t) >= CLEAR_SECONDS for t in taken[os.path.normcase(video)]):
                out.append((video, moment))
    return out


def read_frame(video: str, moment: float):
    """The BGR frame training will see for this label, or ``None``."""
    import cv2
    cap = cv2.VideoCapture(video)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, moment * 1000.0)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


# ── writing the answers ──────────────────────────────────────────────────

def backup(store_path: str) -> str:
    """One copy of the labels as they were, before a session of fixes."""
    path = store_path + ".before-fixes"
    shutil.copy2(store_path, path)
    return path


def save_picture(store_path: str, key: tuple, items: Sequence) -> None:
    """Replace what is marked in one picture by ``[(box, class)]``; nothing
    marked means a picture with nothing in it."""
    store = LabelStore(store_path).load()
    store.boxes = [b for b in store.boxes
                   if (b.video, b.time) != tuple(key) or b.verdict == REJECTED]
    for box, name in items:
        store.add(LabelledBox(video=key[0], time=key[1], class_name=name,
                              box=tuple(box), source="hand", verdict=ACCEPTED))
    if not items:
        store.add(LabelledBox(video=key[0], time=key[1], class_name="",
                              source="hand", verdict=NEGATIVE))
    store.save()


def add_empty(store_path: str, keys: Iterable) -> int:
    store = LabelStore(store_path).load()
    known = {(b.video, b.time) for b in store.boxes}
    new = [k for k in keys if tuple(k) not in known]
    store.extend(LabelledBox(video=v, time=t, class_name="", source="hand",
                             verdict=NEGATIVE) for v, t in new)
    store.save()
    return len(new)


def leave_out(store_path: str, class_name: str) -> int:
    """Stop training on a class. Its boxes are kept, marked as not accepted.

    Pictures that showed only this class drop out; they do not become empty
    ones, because the thing is still in them.
    """
    store = LabelStore(store_path).load()
    hit = [b for b in store.accepted() if b.class_name == class_name]
    for b in hit:
        b.verdict = REJECTED
    store.save()
    return len(hit)


def sources(store: LabelStore) -> dict:
    """``{video: labelled pictures}``."""
    return dict(Counter(source_of(v) for v, _ in pictures(store)))


def set_test_videos(store_path: str, names: Iterable) -> None:
    store = LabelStore(store_path).load()
    store.held_out = sorted(set(names))
    store.save()
