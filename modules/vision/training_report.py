"""Are these examples fit to train on, and what does the finished model mix up?

Two questions a loss value answers for nobody:

* **health** looks only at the labels, before any training: how many examples
  each class has and from how many videos, whether there are pictures with
  nothing in them, whether boxes were really drawn or are clicks blown up to
  one size, whether two classes are always marked together (the model then
  learns that both are *in view*, never which one is *in use*), and whether the
  pictures it is checked on come from videos it was trained on.
* **confusion** runs the finished model over the held-out pictures and counts
  what it said against what was marked, including the two cases a per-class
  score hides: things it found where nothing was marked, and things it missed.

``write_html`` puts both on one page. Nothing here opens a window, and nothing
leaves the machine: the page holds counts and class names, never a picture.

    python -m modules.vision.training_report check  <labels.json or folder>
    python -m modules.vision.training_report score  <model.xml or .onnx> <dataset folder>
"""
from __future__ import annotations

import html
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Iterable, Optional, Sequence

OK, WARN, BAD = "ok", "warn", "bad"

# What fixes a finding (``label_fixes`` does the work, ``ui.label_fixer`` asks).
EMPTY, EXAMPLES, REDRAW, IN_USE, TEST = "empty", "examples", "redraw", "in_use", "test"
TO_CHECK = "to_check"

NOTHING = "nothing"             # the extra row and column of the matrix
MATCH_IOU = 0.45                # overlap at which a find counts as the marked thing
SCORE_THR = 0.3                 # what the app itself shows

MIN_BOXES, SOLID_BOXES = 50, 200        # per class
MIN_SOURCES, SOLID_SOURCES = 3, 10      # videos per class
MAX_ONE_SOURCE = 0.4
SOLID_EMPTY = 0.05                      # share of pictures with nothing in them
SAME_SIZE = 0.6                         # share of a class's boxes with one exact size
ALWAYS_TOGETHER = 0.75
MAX_IMBALANCE = 5.0


@dataclass
class Picture:
    """One labelled frame. ``boxes`` are ``(class, x, y, w, h)``, normalised."""

    source: str
    boxes: list = field(default_factory=list)
    split: str = ""                     # "train" | "val" | "" when not split yet


# ── reading labels, whatever they are stored as ──────────────────────────

def from_store(store, val_fraction: Optional[float] = None) -> list:
    """Pictures of a ``LabelStore``, split the way ``build_dataset`` will."""
    from modules.vision.label_store import (
        DEFAULT_VAL_FRACTION, source_of, split_store)

    fraction = DEFAULT_VAL_FRACTION if val_fraction is None else val_fraction
    pictures: dict = {}
    for split, groups in zip(("train", "val"),
                             split_store(store, val_fraction=fraction)):
        for group in groups:
            for b in group:
                pic = pictures.setdefault(
                    (b.video, b.time), Picture(source_of(b.video), [], split))
                if not b.is_negative:
                    pic.boxes.append((b.class_name, *b.box))
    return list(pictures.values())


def from_dataset(dataset_dir: str) -> list:
    """Pictures of a COCO dataset as ``label_store.build_dataset`` writes it."""
    from modules.vision.label_store import source_of

    out = []
    for split in ("train", "val"):
        path = os.path.join(dataset_dir, "annotations", f"{split}.json")
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        names = {c["id"]: str(c["name"]) for c in doc.get("categories", [])}
        pics = {}
        for i in doc.get("images", []):
            # "<video>_<milliseconds>.jpg"
            stem = re.sub(r"_\d{9}$", "", os.path.splitext(i["file_name"])[0])
            pics[i["id"]] = (Picture(source_of(stem), [], split),
                             max(1, i["width"]), max(1, i["height"]))
        for a in doc.get("annotations", []):
            if a["image_id"] in pics:
                pic, w, h = pics[a["image_id"]]
                x, y, bw, bh = a["bbox"]
                pic.boxes.append((names.get(a["category_id"], "?"),
                                  x / w, y / h, bw / w, bh / h))
        out += [p for p, _, _ in pics.values()]
    return out


def from_labeler_folder(folder: str) -> list:
    """Pictures of every ``tools/labeler.py`` export under ``folder``."""
    from modules.vision.label_fixes import read_labeler_folder
    from modules.vision.label_store import source_of

    pictures: dict = {}
    for b in read_labeler_folder(folder)[0]:
        pic = pictures.setdefault((b.video, b.time), Picture(source_of(b.video)))
        pic.boxes.append((b.class_name, *b.box))
    return list(pictures.values())


# ── health ───────────────────────────────────────────────────────────────

def _check(level: str, name: str, detail: str, fix: str = "", kind: str = "",
           classes: Sequence = ()) -> dict:
    """``kind`` and ``classes`` say which fix answers it (``label_fixes``)."""
    return {"level": level, "name": name, "detail": detail, "fix": fix,
            "kind": kind, "classes": list(classes)}


def _pct(part: float, whole: float) -> int:
    return round(100 * part / whole) if whole else 0


def class_table(pictures: Sequence) -> list:
    """One row per class: boxes, pictures, videos, largest video, usual size."""
    boxes, pics = defaultdict(list), defaultdict(Counter)
    for p in pictures:
        for b in p.boxes:
            boxes[b[0]].append(b)
        for name in {b[0] for b in p.boxes}:
            pics[name][p.source] += 1
    rows = []
    for name in sorted(boxes, key=lambda n: -len(boxes[n])):
        sizes = Counter((round(b[3], 3), round(b[4], 3)) for b in boxes[name])
        total = sum(pics[name].values())
        rows.append({
            "class": name, "boxes": len(boxes[name]), "pictures": total,
            "sources": len(pics[name]),
            "largest_source": pics[name].most_common(1)[0][1] / total,
            "same_size": sizes.most_common(1)[0][1] / len(boxes[name]),
        })
    return rows


def health(pictures: Sequence) -> dict:
    """``{"level", "pictures", "empty", "classes", "checks"}``, worst first."""
    rows = class_table(pictures)
    empty = sum(not p.boxes for p in pictures)
    checks = []
    if not rows:
        return {"level": BAD, "pictures": len(pictures), "empty": empty, "classes": [],
                "checks": [_check(BAD, "No examples", "Nothing is marked and accepted yet.",
                                  "Mark some examples first.")]}

    if not empty:
        checks.append(_check(
            BAD, "No empty pictures",
            f"All {len(pictures)} pictures contain something to find, so the model never "
            "sees what to stay quiet on and will find things in furniture and walls.",
            "Add pictures with nothing in them, from ordinary scenes of the same videos.",
            EMPTY))
    elif empty < SOLID_EMPTY * len(pictures):
        checks.append(_check(
            WARN, "Few empty pictures",
            f"{empty} of {len(pictures)} pictures have nothing in them.",
            "Aim for about one in ten.", EMPTY))
    else:
        checks.append(_check(OK, "Empty pictures",
                             f"{empty} of {len(pictures)} have nothing in them."))

    for r in rows:
        name = r["class"]
        if r["boxes"] < SOLID_BOXES:
            checks.append(_check(
                BAD if r["boxes"] < MIN_BOXES else WARN, f"{name}: few examples",
                f"{r['boxes']} marked.", f"Aim for {SOLID_BOXES} or more.", EXAMPLES, [name]))
        if r["sources"] < SOLID_SOURCES:
            checks.append(_check(
                BAD if r["sources"] < MIN_SOURCES else WARN, f"{name}: few videos",
                f"It comes from {r['sources']} video(s), so the model learns those scenes "
                "along with it.", "Add examples from other videos rather than more from these.",
                EXAMPLES, [name]))
        if r["largest_source"] > MAX_ONE_SOURCE and r["sources"] >= MIN_SOURCES:
            checks.append(_check(
                WARN, f"{name}: one video dominates",
                f"{round(100 * r['largest_source'])}% of its pictures come from one video.",
                "Balance it with examples from others.", EXAMPLES, [name]))

    fixed = [r["class"] for r in rows if r["same_size"] > SAME_SIZE and r["boxes"] >= 10]
    if fixed:
        checks.append(_check(
            BAD, "Boxes are all one size",
            f"{', '.join(fixed)}: most boxes have exactly the same size, as clicks turned "
            "into boxes do. The model learns that size, not the size of the thing.",
            "Draw the boxes around what is really there.", REDRAW, fixed))

    if len(rows) > 1 and rows[0]["boxes"] > MAX_IMBALANCE * rows[-1]["boxes"]:
        checks.append(_check(
            WARN, "Uneven classes",
            f"{rows[0]['class']} has {rows[0]['boxes']} examples, {rows[-1]['class']} "
            f"only {rows[-1]['boxes']}.", "Add to the small one.", EXAMPLES,
            [rows[-1]["class"]]))

    have = Counter(n for p in pictures for n in {b[0] for b in p.boxes})
    both = Counter(c for p in pictures
                   for c in combinations(sorted({b[0] for b in p.boxes}), 2))
    for (a, b), n in both.most_common():
        if n >= 10 and n > ALWAYS_TOGETHER * max(have[a], have[b]):
            checks.append(_check(
                WARN, f"{a} and {b} are nearly always marked together",
                f"In {_pct(n, max(have[a], have[b]))}% of their pictures. The model learns "
                "that both are in view; it cannot learn which one matters at that moment.",
                "If that is the question, make it the class: mark the one in use "
                "differently from the one that is only visible.", IN_USE, [a, b]))

    val = [p for p in pictures if p.split == "val"]
    if any(p.split for p in pictures):
        known = {p.source for p in pictures if p.split == "train"}
        shared = sum(p.source in known for p in val)
        if not val:
            checks.append(_check(
                BAD, "Nothing held back",
                "There are no pictures to check the model on.",
                "Add examples from another video.", TEST))
        elif shared:
            checks.append(_check(
                WARN if shared < len(val) / 2 else BAD, "The check is too easy",
                f"{shared} of {len(val)} held-back pictures come from videos the model "
                "also trains on, so its score will look better than it is.",
                "Label five or more videos; whole videos are then held back.", TEST))
        else:
            checks.append(_check(OK, "Held-back videos",
                                 f"{len(val)} pictures from videos it never trains on."))

    order = {BAD: 0, WARN: 1, OK: 2}
    checks.sort(key=lambda c: order[c["level"]])
    return {"level": checks[0]["level"], "pictures": len(pictures), "empty": empty,
            "sources": len({p.source for p in pictures}), "classes": rows, "checks": checks}


# ── confusion ────────────────────────────────────────────────────────────

def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def tally(found: Sequence, marked: Sequence, iou: float = MATCH_IOU) -> list:
    """One picture → ``[(said, was)]``. Both are ``(class, x1, y1, x2, y2)`` lists.

    Pairs are matched by overlap alone, best first, *ignoring* the class: that
    is what makes a wrong name show up as a mix-up instead of as one miss plus
    one false find.
    """
    pairs = sorted(((_iou(f[1:], m[1:]), f[0] == m[0], i, j)
                    for i, f in enumerate(found) for j, m in enumerate(marked)),
                   reverse=True)
    used_f, used_m, out = set(), set(), []
    for overlap, _, i, j in pairs:
        if overlap < iou:
            break
        if i in used_f or j in used_m:
            continue
        used_f.add(i)
        used_m.add(j)
        out.append((found[i][0], marked[j][0]))
    out += [(f[0], NOTHING) for i, f in enumerate(found) if i not in used_f]
    out += [(NOTHING, m[0]) for j, m in enumerate(marked) if j not in used_m]
    return out


def confusion(detector, dataset_dir: str, class_names: Sequence, split: str = "val",
              score_thr: float = SCORE_THR,
              should_stop: Optional[Callable] = None) -> Optional[dict]:
    """Run ``detector`` over a split. ``None`` when there is nothing to check on."""
    import cv2

    path = os.path.join(dataset_dir, "annotations", f"{split}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    names = {c["id"]: str(c["name"]) for c in doc.get("categories", [])}
    marked = defaultdict(list)
    for a in doc.get("annotations", []):
        x, y, w, h = a["bbox"]
        marked[a["image_id"]].append((names.get(a["category_id"], "?"), x, y, x + w, y + h))

    counts, pictures, empty, noisy = Counter(), 0, 0, 0
    for info in doc.get("images", []):
        if should_stop is not None and should_stop():
            return None
        image = cv2.imread(os.path.join(dataset_dir, split, info["file_name"]))
        if image is None:
            continue
        found = [(d.class_name, d.x1, d.y1, d.x2, d.y2)
                 for d in detector.detect(image) if d.confidence >= score_thr]
        truth = marked.get(info["id"], [])
        counts.update(tally(found, truth))
        pictures += 1
        if not truth:
            empty += 1
            noisy += bool(found)
    if not pictures:
        return None
    return summarise(counts, class_names, pictures=pictures, empty=empty,
                     empty_with_finds=noisy)


def average_precision(detector, dataset_dir: str, class_names: Sequence,
                      split: str = "val", should_stop: Optional[Callable] = None
                      ) -> Optional[dict]:
    """``{"map50", "map"}``: the usual detector scores, 0 to 1.

    ``map50`` counts a find as right at half overlap; ``map`` is the mean over
    0.5 to 0.95, so it also rewards boxes that fit. Unlike a count at one
    confidence it does not reward a model for merely being bolder. The
    detector should be let to answer at low confidence.
    """
    import cv2
    import numpy as np

    path = os.path.join(dataset_dir, "annotations", f"{split}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    names = {c["id"]: str(c["name"]) for c in doc.get("categories", [])}
    marked: dict = defaultdict(lambda: defaultdict(list))
    for a in doc.get("annotations", []):
        x, y, w, h = a["bbox"]
        marked[a["image_id"]][names.get(a["category_id"], "?")].append((x, y, x + w, y + h))
    steps = [0.5 + 0.05 * i for i in range(10)]
    found, total, read = defaultdict(list), Counter(), 0
    for info in doc.get("images", []):
        if should_stop is not None and should_stop():
            return None
        image = cv2.imread(os.path.join(dataset_dir, split, info["file_name"]))
        if image is None:
            continue
        read += 1
        truth = marked.get(info["id"], {})
        total.update({name: len(boxes) for name, boxes in truth.items()})
        used = defaultdict(set)
        for d in sorted(detector.detect(image), key=lambda d: -d.confidence):
            overlaps = [_iou((d.x1, d.y1, d.x2, d.y2), t) for t in truth.get(d.class_name, [])]
            hits = []
            for step in steps:
                free = [(o, j) for j, o in enumerate(overlaps)
                        if o >= step and j not in used[d.class_name, step]]
                if free:
                    used[d.class_name, step].add(max(free)[1])
                hits.append(bool(free))
            found[d.class_name].append((d.confidence, hits))
    classes = [str(n) for n in class_names if total[str(n)]]
    if not read or not classes:
        return None
    scores = np.zeros((len(classes), len(steps)))
    for i, name in enumerate(classes):
        rows = sorted(found[name], key=lambda r: -r[0])
        if not rows:
            continue
        right = np.cumsum(np.array([r[1] for r in rows], dtype=float), axis=0)
        precision = right / np.arange(1, len(rows) + 1)[:, None]
        recall = right / total[name]
        # Precision at a recall is the best still reachable from there on.
        precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
        for s in range(len(steps)):
            scores[i, s] = np.sum(np.diff(recall[:, s], prepend=0.0) * precision[:, s])
    return {"map50": float(scores[:, 0].mean()), "map": float(scores.mean()),
            "classes": {n: float(scores[i, 0]) for i, n in enumerate(classes)}}


def summarise(counts: Counter, class_names: Sequence, **extra) -> dict:
    """The matrix (rows: what it said; columns: what was marked) and per-class scores."""
    labels = [str(n) for n in class_names] + [NOTHING]
    matrix = [[int(counts.get((said, was), 0)) for was in labels] for said in labels]
    rows = []
    for i, name in enumerate(labels[:-1]):
        said, was = sum(matrix[i]), sum(r[i] for r in matrix)
        rows.append({"class": name, "right": matrix[i][i], "said": said, "marked": was,
                     "precision": matrix[i][i] / said if said else None,
                     "recall": matrix[i][i] / was if was else None})
    return {"labels": labels, "matrix": matrix, "classes": rows, **extra}


def findings(conf: dict) -> list:
    """The matrix in sentences, biggest fault first."""
    labels, m = conf["labels"], conf["matrix"]
    n = len(labels) - 1
    out = []
    right = sum(m[i][i] for i in range(n))
    false = sum(m[i][n] for i in range(n))
    missed = sum(m[n][j] for j in range(n))
    if false:
        out.append((false, f"Found {false} things where nothing was marked, against "
                           f"{right} right ones."))
    if missed:
        out.append((missed, f"Missed {missed} of {sum(c['marked'] for c in conf['classes'])} "
                            "marked things."))
    for i in range(n):
        for j in range(n):
            if i != j and m[i][j]:
                out.append((m[i][j], f"Called {labels[j]} \u201c{labels[i]}\u201d {m[i][j]} "
                                     f"time(s), of {conf['classes'][j]['marked']} marked."))
    if conf.get("empty"):
        out.append((conf["empty_with_finds"],
                    f"Of {conf['empty']} pictures with nothing in them, it found something "
                    f"in {conf['empty_with_finds']}."))
    return [text for _, text in sorted(out, key=lambda x: -x[0])]


# ── one run against the one before ───────────────────────────────────────

BETTER, SAME, WORSE, MIXED = "better", "same", "worse", "mixed"
CLEAR = 2.0             # standard deviations before a difference is not luck


def compare(before: dict, after: dict) -> Optional[dict]:
    """Two models on the *same* pictures. ``None`` when they know different classes.

    A difference is only called one when it is larger than chance would make
    it on this many pictures; a small held-out set moves by a few finds
    whatever is done to the labels.
    """
    if set(before["labels"]) != set(after["labels"]):
        return None

    def totals(conf):
        n = len(conf["labels"]) - 1
        return (sum(conf["matrix"][i][i] for i in range(n)),
                sum(conf["matrix"][i][n] for i in range(n)),
                sum(c["marked"] for c in conf["classes"]),
                sum(conf["matrix"][i][j] for i in range(n) for j in range(n) if i != j))

    right0, false0, marked, mixed0 = totals(before)
    right1, false1, _, mixed1 = totals(after)
    spread = sum(r * (1 - r / marked) for r in (right0, right1)) if marked else 0
    found = (right1 - right0) / max(1.0, spread) ** 0.5
    noise = (false1 - false0) / max(1.0, false0 + false1) ** 0.5
    up, down = found >= CLEAR or noise <= -CLEAR, found <= -CLEAR or noise >= CLEAR
    verdict = MIXED if up and down else BETTER if up else WORSE if down else SAME
    old = {c["class"]: c for c in before["classes"]}
    return {"verdict": verdict, "marked": marked, "right": [right0, right1],
            "false": [false0, false1], "mixed_up": [mixed0, mixed1],
            "classes": [{"class": c["class"], "marked": c["marked"],
                         "right": [old[c["class"]]["right"], c["right"]],
                         "false": [_false(before, c["class"]), _false(after, c["class"])]}
                        for c in after["classes"]]}


def _false(conf: dict, name: str) -> int:
    return conf["matrix"][conf["labels"].index(name)][-1]


def verdict_text(comparison: Optional[dict]) -> str:
    if not comparison:
        return ""
    c = comparison
    return {BETTER: "Clearly better than the model before it.",
            WORSE: "Clearly worse than the model before it.",
            MIXED: "Better in one way and worse in another.",
            SAME: "No clear change: the difference is small enough to be chance.",
            }[c["verdict"]] + (
        f" Found {c['right'][0]} \u2192 {c['right'][1]} of {c['marked']}, "
        f"finds on nothing {c['false'][0]} \u2192 {c['false'][1]}, "
        f"mix-ups {c['mixed_up'][0]} \u2192 {c['mixed_up'][1]}.")


def history(runs_dir: str) -> list:
    """Every run under ``runs_dir`` that left a report, oldest first."""
    out = []
    for name in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
        try:
            with open(os.path.join(runs_dir, name, "report.json"), encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        conf, comparison = data.get("confusion"), data.get("comparison")
        if not conf:
            continue
        n = len(conf["labels"]) - 1
        out.append({"run": name, "marked": sum(c["marked"] for c in conf["classes"]),
                    "right": sum(c["right"] for c in conf["classes"]),
                    "false": sum(conf["matrix"][i][n] for i in range(n)),
                    "verdict": comparison["verdict"] if comparison else "",
                    "text": verdict_text(comparison),
                    "page": os.path.join(runs_dir, name, "report.html")})
    return out


# ── the page ─────────────────────────────────────────────────────────────

_CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1c1e21;--dim:#5f6670;--line:#d9dce1;
--ok:#1a7f4b;--warn:#9a6200;--bad:#b3261e;--cell:37,99,176;--err:190,70,40}
@media(prefers-color-scheme:dark){:root{--bg:#17191c;--fg:#e8eaed;--dim:#a0a6ae;
--line:#363a40;--ok:#5cc58c;--warn:#e0a94a;--bad:#f0857c;--cell:90,150,230;--err:225,110,80}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 "Segoe UI",system-ui,sans-serif;
max-width:60rem;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}.dim{color:var(--dim)}
.wrap{overflow-x:auto}table{border-collapse:collapse}th,td{padding:.45rem .8rem;
border:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}.m td{text-align:center;min-width:4rem}
ul{padding-left:1.2rem}li{margin:.5rem 0}.ok b{color:var(--ok)}.warn b{color:var(--warn)}
.bad b{color:var(--bad)}
"""
_WORD = {OK: "Good", WARN: "Weak", BAD: "Fix first"}


def _table(head: Iterable, rows: Iterable, cls: str = "") -> str:
    e = html.escape
    return (f'<div class="wrap"><table class="{cls}"><tr>'
            + "".join(f"<th>{e(str(h))}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(c if c.startswith("<td") else f"<td>{e(c)}</td>"
                                       for c in map(str, r)) + "</tr>" for r in rows)
            + "</table></div>")


def _matrix_html(conf: dict) -> str:
    labels, m = conf["labels"], conf["matrix"]
    last = len(labels) - 1
    totals = [max(1, sum(r[j] for r in m)) for j in range(len(labels))]
    rows = []
    for i, name in enumerate(labels):
        cells = [f"<td><b>{html.escape(name if i < last else 'missed')}</b></td>"]
        for j in range(len(labels)):
            if i == last and j == last:
                cells.append("<td></td>")
                continue
            share = m[i][j] / totals[j]
            tone = "--cell" if i == j else "--err"
            text = str(m[i][j]) + (f' <span class="dim">{share:.0%}</span>' if j < last else "")
            cells.append(f'<td style="background:rgba(var({tone}),{0.55 * share:.2f})">{text}</td>')
        rows.append(cells)
    head = ["It said ↓ / marked →"] + labels[:-1] + ["nothing marked"]
    return _table(head, rows, "m")


def write_html(path: str, health_result: Optional[dict] = None,
               conf: Optional[dict] = None, title: str = "Training report",
               comparison: Optional[dict] = None) -> str:
    e = html.escape
    parts = [f"<h1>{e(title)}</h1>"]
    if comparison:
        parts += ["<h2>Against the model before it</h2>",
                  f"<p>{e(verdict_text(comparison))} Both were checked on the same pictures.</p>",
                  _table(["Class", "Marked", "Found before", "now", "On nothing before", "now"],
                         [[c["class"], c["marked"], *c["right"], *c["false"]]
                          for c in comparison["classes"]])]
    if conf:
        def share(v):
            return "–" if v is None else f"{v:.0%}"
        parts += [
            "<h2>What the model gets right and mixes up</h2>",
            f'<p class="dim">Checked on {conf.get("pictures", 0)} held-back pictures.</p>',
            _matrix_html(conf),
            '<p class="dim">Each column is what was marked; the share is of that column. '
            "Blue is right, red is wrong.</p>",
            "<ul>" + "".join(f"<li>{e(t)}</li>" for t in findings(conf)) + "</ul>",
            _table(["Class", "Marked", "Found of those", "Right when it says so"],
                   [[c["class"], c["marked"], share(c["recall"]), share(c["precision"])]
                    for c in conf["classes"]])]
    if health_result:
        h = health_result
        parts += [
            "<h2>Health of the examples</h2>",
            f'<p class="dim">{h["pictures"]} pictures from {h.get("sources", 0)} video(s), '
            f'{h["empty"]} with nothing in them.</p>',
            "<ul>" + "".join(
                f'<li class="{c["level"]}"><b>{_WORD[c["level"]]}:</b> {e(c["name"])}. '
                f'{e(c["detail"])}{" " + e(c["fix"]) if c["fix"] else ""}</li>'
                for c in h["checks"]) + "</ul>",
            _table(["Class", "Marked", "Pictures", "Videos", "Largest video", "Boxes of one size"],
                   [[c["class"], c["boxes"], c["pictures"], c["sources"],
                     f"{c['largest_source']:.0%}", f"{c['same_size']:.0%}"]
                    for c in h["classes"]])]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
                 '<meta name="viewport" content="width=device-width,initial-scale=1">'
                 f"<title>{e(title)}</title><style>{_CSS}</style></head><body>"
                 + "\n".join(parts) + "</body></html>")
    return path


def report_run(detector, dataset_dir: str, output_dir: str, class_names: Sequence,
               should_stop: Optional[Callable] = None, previous=None) -> dict:
    """What a finished training run leaves beside its weights: ``report.html``
    for a person, ``report.json`` for the history.

    ``previous`` is ``(detector, class_names)`` of the model before this one.
    It is run again here, on today's held-back pictures: comparing with the
    score it got at the time would compare two different tests.
    """
    result = {"health": health(from_dataset(dataset_dir)),
              "confusion": confusion(detector, dataset_dir, class_names,
                                     should_stop=should_stop),
              "comparison": None}
    if previous and result["confusion"] and set(previous[1]) == set(class_names):
        before = confusion(previous[0], dataset_dir, class_names, should_stop=should_stop)
        result["comparison"] = compare(before, result["confusion"]) if before else None
    with open(os.path.join(output_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    result["path"] = write_html(os.path.join(output_dir, "report.html"),
                                result["health"], result["confusion"],
                                comparison=result["comparison"])
    return result


def read(path: str) -> list:
    """Pictures from a label store file, a dataset folder or a labeller folder."""
    if os.path.isdir(path):
        if os.path.isdir(os.path.join(path, "annotations")):
            return from_dataset(path)
        return from_labeler_folder(path)
    from modules.vision.label_store import LabelStore
    return from_store(LabelStore(path).load())


def main(argv: Optional[Sequence] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Check labels, or score a detector on them.")
    sub = ap.add_subparsers(dest="what", required=True)
    check = sub.add_parser("check")
    check.add_argument("labels")
    score = sub.add_parser("score")
    score.add_argument("model")
    score.add_argument("dataset")
    for p in (check, score):
        p.add_argument("--out", default="training-report.html")
    args = ap.parse_args(argv)

    conf = None
    pictures = read(args.labels if args.what == "check" else args.dataset)
    if args.what == "score":
        from modules.vision.detection_backend import create_detector, load_class_names
        detector = create_detector(args.model, load_class_names(
            os.path.join(os.path.dirname(args.model), "labels.json")),
                                   score_thr=SCORE_THR)
        conf = confusion(detector, args.dataset, detector.class_names)
    result = health(pictures)
    for c in result["checks"]:
        print(f"[{c['level']:4}] {c['name']}: {c['detail']}")
    for text in findings(conf) if conf else []:
        print(" -", text)
    print(write_html(args.out, result, conf))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
