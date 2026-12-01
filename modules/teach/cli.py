"""``python -m modules.teach`` — every step of teaching a model, one command each.

Each command prints exactly one JSON object on stdout, and everything else
(progress, library chatter) goes to stderr, so a script or an agent can parse
the answer without guessing. ``status`` names the next command to run.

    python -m modules.teach --project jumps init --task actions
    python -m modules.teach --project jumps add-class "<name>" --description "..."
    python -m modules.teach --project jumps add-video clip1.mp4 clip2.mp4
    python -m modules.teach --project jumps status

``--project`` is a folder, or a bare name for a folder under the app's user
data (``<user data>/teach/<name>``).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

from modules.teach import project as project_mod
from modules.teach.benchmark import DEFAULT_GROUP
from modules.teach.project import ACCEPTED, Project, Sample


def make_embedder(name: str = "clip"):
    """The real embedder: CLIP, or the frame encoder. Tests replace this."""
    from modules.teach import embed
    return embed.make(name)


def make_detector():
    """The stock object detector, for proposing boxes. Tests replace this."""
    from modules.vision.detection_backend import build_object_detector
    detector, _ = build_object_detector("coco", default_prefer="large",
                                        log=lambda *a: print(*a, file=sys.stderr))
    if detector is None:
        raise RuntimeError("no object detector installed")
    return detector


def round_detector(project):
    """The installed round's detector, to propose boxes from round 2 on."""
    from modules.teach.train import installed_detector_files

    found = installed_detector_files(project)
    if found is None or not os.path.exists(found["xml"]):
        return None
    try:
        from modules.vision.detection_backend import create_detector
        return create_detector(found["xml"], found["classes"])
    except Exception as exc:        # fall back to the stock detector alone
        print(f"teach: round {found['round']} detector unusable: {exc}", file=sys.stderr)
        return None


def resolve_root(value: str) -> str:
    if os.sep in value or (os.altsep and os.altsep in value) or value.startswith("."):
        return os.path.abspath(value)
    return os.path.join(project_mod.projects_root(), project_mod.slugify(value))


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def cmd_init(args, root):
    project = Project.create(root, args.task, name=args.name or "")
    if args.clip_seconds:
        project.settings.clip_seconds = project.settings.stride_seconds = args.clip_seconds
    if args.focus:
        project.settings.focus = True
    project.save()
    return {"created": project.root, "task": project.task,
            "settings": vars(project.settings)}


def cmd_seed(args, root):
    from modules.teach.seed import seed
    return seed(root, args.video, args.time, args.box, args.cls, args.description or "")


def cmd_find(args, project):
    from modules.teach.find import find, from_detector
    if getattr(args, "from_detector", None):
        return from_detector(project, args.from_detector, args.as_class or "",
                             min_confidence=args.min_confidence,
                             skip_similar=args.skip_similar,
                             embedder=make_embedder() if args.skip_similar else None)
    return find(project, make_detector(), make_embedder())


def cmd_add_class(args, project):
    spec = project.add_class(args.name, args.description or "",
                             target=args.target or project_mod.DEFAULT_TARGET)
    project.save()
    from modules.teach.naming import check_name
    advice = [p.to_json() for p in check_name(
        spec.name, [n for n in project.class_names() if n != spec.name], project.task)]
    return {"added": spec.name, "advice": advice, "classes": project.class_names()}


def cmd_rename_class(args, project):
    project.rename_class(args.old, args.new)
    project.save()
    return {"classes": project.class_names()}


def cmd_check_name(args, project):
    from modules.teach.naming import check_name, normalize_name
    name = normalize_name(args.name)
    problems = check_name(name, project.class_names(), project.task)
    return {"name": name, "ok": not any(p.blocking for p in problems),
            "problems": [p.to_json() for p in problems]}


def _vectors_for(project, embedder, clips=(), sample_ids=(), class_name=""):
    from modules.teach import embed as embed_mod

    samples = []
    for sid in sample_ids:
        sample = project.get_sample(sid)
        if sample is None:
            raise KeyError(f"no sample {sid}")
        samples.append(sample)
    if class_name:
        spec = project.get_class(class_name)
        if spec is None:
            raise KeyError(f"no class {class_name!r}")
        ids = list(dict.fromkeys(spec.examples + [s.id for s in project.accepted(class_name)]))
        samples += [project.get_sample(i) for i in ids if project.get_sample(i)]
    for i, clip in enumerate(clips):
        samples.append(Sample(id=f"clip:{os.path.abspath(clip)}", source="", path=clip,
                              start=0.0, duration=0.0))
    cache = embed_mod.VectorCache(project.root, getattr(embedder, "model_id", ""))
    vectors = embed_mod.sample_vectors(samples, embedder, cache,
                                       project.settings.frames_per_sample)
    return [vectors[s.id] for s in samples if s.id in vectors]


def cmd_suggest_names(args, project):
    import numpy as np

    from modules.teach import naming

    embedder = make_embedder()
    vectors = _vectors_for(project, embedder, args.clip or (), args.sample or (),
                           args.cls or "")
    if not vectors:
        raise ValueError("give example clips (--clip), samples (--sample) or a class "
                         "with accepted samples (--class)")
    labels = naming.load_vocabulary(project.task)
    label_vectors = embedder.texts([naming.PROMPTS[project.task].format(x) for x in labels])
    result = naming.suggest_names(np.stack(vectors), labels, label_vectors, args.top)
    result["examples"] = len(vectors)
    result["advice"] = (
        "A 'good' fit can be reused as the name. Otherwise name it yourself, in the "
        "style of the stock labels, and add a description. A low consistency or a "
        "split means the examples may be two different things.")
    return result


def cmd_add_video(args, project):
    added = []
    for item in args.items:
        if item.startswith(("http://", "https://")):
            from downloader import download_video
            ok, path, meta = download_video(item, project.path("videos"),
                                            log_fn=lambda *a: print(*a, file=sys.stderr))
            if not ok or not path:
                raise RuntimeError(f"could not download {item}")
            source = project.add_source(path, url=item)
        else:
            if not os.path.exists(item):
                raise FileNotFoundError(item)
            if os.path.isdir(item):
                from modules.teach.cut import VIDEO_EXTENSIONS
                paths = sorted(os.path.join(item, n) for n in os.listdir(item)
                               if n.lower().endswith(VIDEO_EXTENSIONS))
                for path in paths:
                    added.append(project.add_source(path).id)
                continue
            source = project.add_source(item)
        added.append(source.id)
    project.save()
    return {"sources": added, "total": len(project.sources)}


def cmd_add_example(args, project):
    """Clips you already have, or samples, shown as examples of a class."""
    from modules.teach.cut import probe_duration

    spec = project.get_class(args.cls)
    if spec is None:
        raise KeyError(f"no class {args.cls!r}")
    ids = []
    for sid in args.sample or ():
        sample = project.get_sample(sid)
        if sample is None:
            raise KeyError(f"no sample {sid}")
        project.decide(sample, ACCEPTED, spec.name, by="example")
        ids.append(sid)
    for clip in args.clip or ():
        if not os.path.exists(clip):
            raise FileNotFoundError(clip)
        source = project.add_source(clip)
        source.cut = True           # an example is already the right length
        sid = f"{source.id}__example"
        if project.get_sample(sid) is None:
            project.samples.append(Sample(id=sid, source=source.id,
                                          path=os.path.abspath(clip), start=0.0,
                                          duration=probe_duration(clip)))
        project.decide(project.get_sample(sid), ACCEPTED, spec.name, by="example")
        ids.append(sid)
    for sid in ids:
        if sid not in spec.examples:
            spec.examples.append(sid)
    project.save()
    return {"class": spec.name, "examples": spec.examples}


def cmd_cut(args, project):
    from modules.teach.cut import cut_project
    return cut_project(project, progress=lambda s, i, n: print(
        f"cut {s}: {i}/{n}", file=sys.stderr) if i == n or i % 20 == 0 else None)


def cmd_focus(args, project):
    from modules.teach.focus import focus_project
    return focus_project(project)


def cmd_sort(args, project):
    from modules.teach import sort
    classifier = None
    if args.head:
        classifier = sort.head_classifier(args.head)
    elif not args.no_model:
        # From round 2 the project's own model proposes too, and review asks
        # first about where it and CLIP disagree.
        classifier = sort.round_classifier(project)
    result = sort.sort_project(project, make_embedder(), model_classifier=classifier,
                               progress=lambda i, n: print(f"embedded {i}/{n}",
                                                           file=sys.stderr)
                               if i == n or i % 50 == 0 else None)
    if args.folders:
        result["folders"] = sort.lay_out_folders(project)
    return result


def cmd_folders(args, project):
    from modules.teach import review, sort
    if args.read:
        return review.from_folders(project, args.confirm or ())
    return sort.lay_out_folders(project)


def cmd_review(args, project):
    from modules.teach import review
    if args.window:
        from modules.teach.review_window import open_window
        open_window(project.root, size=args.size, class_name=args.cls or None)
        return {"window": "closed", "counts": Project.load(project.root).counts()}
    record = review.next_sheet(project, size=args.size, class_name=args.cls or None)
    if not record:
        return {"sheet": None, "message": "nothing waiting for review"}
    record["how"] = (f"Look at {record['image']}. Then: verdict --sheet {record['sheet']} "
                     "--accept 1-5,7 --reject 6 --negative 9 --relabel 8=<class>, "
                     "or --accept-rest to take every unmentioned guess as right.")
    return record


def cmd_verdict(args, project):
    from modules.teach import review
    return review.apply_verdicts(project, args.sheet, accept=args.accept or "",
                                 reject=args.reject or "", negative=args.negative or "",
                                 relabel=args.relabel or (), accept_rest=args.accept_rest)


def cmd_boxes(args, project):
    from modules.teach import boxes
    if args.action == "propose":
        return boxes.propose(project, make_detector(), make_embedder(),
                             model_detector=round_detector(project))
    if args.action == "review":
        if args.window:
            from modules.teach.review_window import open_window
            open_window(project.root, size=args.size, boxes=True)
            labels = boxes.store(Project.load(project.root))
            return {"window": "closed", "accepted": len(labels.accepted()),
                    "pending": len(labels.pending())}
        record = boxes.next_sheet(project, size=args.size)
        if record:
            record["how"] = (f"Look at {record['image']}. Then: boxes verdict --sheet "
                             f"{record['sheet']} --accept 1-4 --reject 5, or --accept-rest.")
        return record or {"sheet": None, "message": "no boxes waiting"}
    if args.action == "verdict":
        return boxes.apply_verdicts(project, args.sheet, accept=args.accept or "",
                                    reject=args.reject or "", accept_rest=args.accept_rest,
                                    fixed=boxes.parse_fixes(args.fix or ()),
                                    empty=args.empty or "")
    if args.action == "reopen":
        number = args.sheet or boxes.last_answered_sheet(project)
        if not number:
            return {"error": "no answered box sheet to take back"}
        return {"sheet": number, **boxes.reopen_sheet(project, number)}
    if args.action == "worklist":
        items = boxes.labeler_worklist(project)
        return {"to_label": items,
                "how": "Open each path in `python tools/labeler.py`, mark the thing, "
                       "export, then: boxes import <export.json> ..."}
    if args.action == "import":
        return boxes.import_labeler(project, args.files, accept=args.accept_all)
    raise ValueError(args.action)


def cmd_build(args, project):
    from modules.teach.build import build
    return build(project)


def cmd_train(args, project):
    from modules.teach.train import train_round
    return train_round(project, epochs=args.epochs, install_policy=args.install)


def run_auto(root: str, *, train: bool = False, max_steps: int = 20) -> dict:
    """Run every unattended step in turn; stop where someone has to look.

    Each step is exactly what ``status`` names, run through this same CLI, so
    ``auto`` can never do anything a person could not do by hand. It stops at
    a ``judge`` step, at training unless ``train`` is set, at a failure, or if
    a step leaves ``status`` asking for it again.
    """
    from modules.teach.status import next_step

    done = []
    for _ in range(max_steps):
        step = next_step(Project.load(root))
        args = step.get("args") or []
        if step["who"] != "auto" or not args:
            return {"ran": done, "stopped_at": step}
        if args[0] == "train" and not train:
            return {"ran": done, "stopped_at": step,
                    "message": "Ready to train. Run `train`, or `auto --train` to "
                               "include it (GPU minutes to hours)."}
        if done and done[-1]["args"] == args:
            return {"ran": done, "stopped_at": step,
                    "error": f"`{' '.join(args)}` ran but is still the next step"}
        print(f"auto: {' '.join(args)}", file=sys.stderr)
        code, result = run(["--project", root, *args])
        result = dict(result or {})
        result.pop("next", None)
        done.append({"args": args, "exit": code,
                     "result": {k: v for k, v in result.items()
                                if k not in ("items", "prototypes")}})
        if code != 0:
            return {"ran": done, "stopped_at": step,
                    "error": result.get("error") or result.get("errors")}
    return {"ran": done, "stopped_at": next_step(Project.load(root)),
            "message": f"stopped after {max_steps} steps"}


def cmd_auto(args, project):
    return run_auto(project.root, train=args.train)


def cmd_quick(args, root):
    """Project, classes, examples and footage in one go, then ``auto``.

    ``--examples`` is a folder with one subfolder per class, named after what
    it shows, holding a few clips of it: the folder names become the classes
    and the clips their first examples. Everything already there is kept, so
    running it again with more examples or videos just adds them.
    """
    from modules.teach import doctor
    from modules.teach.cut import VIDEO_EXTENSIONS
    from modules.teach.naming import check_name, normalize_name

    # Before creating anything: a missing ffmpeg or CLIP found here costs
    # seconds; found after the footage is added, it costs a confusing error.
    if not args.skip_checks:
        doctor.require(root)

    if os.path.exists(os.path.join(root, project_mod.PROJECT_FILE)):
        project = Project.load(root)
    else:
        if not args.task:
            raise ValueError("a new project needs --task actions or --task objects")
        project = Project.create(root, args.task)
    if args.focus:
        project.settings.focus = True

    classes, problems = {}, []
    if args.examples:
        for folder in sorted(os.listdir(args.examples)):
            path = os.path.join(args.examples, folder)
            if not os.path.isdir(path) or folder.startswith((".", "_")):
                continue
            clips = sorted(os.path.join(path, n) for n in os.listdir(path)
                           if n.lower().endswith(VIDEO_EXTENSIONS))
            name = normalize_name(folder)
            if project.get_class(name) is None:
                blocking = [p for p in check_name(name, project.class_names(), project.task)
                            if p.blocking]
                if blocking:
                    problems.append(f"{folder!r}: " + "; ".join(p.message for p in blocking))
                    continue
                project.add_class(name)
            classes[name] = clips
    if problems:
        raise ValueError("rename these example folders: " + " | ".join(problems))
    if not project.classes:
        raise ValueError("no classes: give --examples <folder with one subfolder per class>")
    project.save()

    from types import SimpleNamespace
    added = {}
    for name, clips in classes.items():
        if clips:
            cmd_add_example(SimpleNamespace(cls=name, clip=clips, sample=None), project)
            added[name] = len(clips)
    if args.videos:
        cmd_add_video(SimpleNamespace(items=args.videos), project)
    project.save()
    return {"project": project.root, "classes": project.class_names(),
            "examples_added": added, "sources": len(project.sources),
            **run_auto(project.root, train=args.train)}


def cmd_share(args, project):
    from dataclasses import asdict

    from modules.teach.share import NotShareable, share_draft
    try:
        onnx, draft = share_draft(project)
    except NotShareable as exc:
        raise ValueError(str(exc)) from None
    return {"model": onnx, "draft": asdict(draft),
            "how": "Training -> From videos -> Share... opens the publish wizard with "
                   "this filled in; name, description, category and the checklist "
                   "are yours to complete."}


def cmd_doctor(args, root):
    from modules.teach import doctor
    return doctor.run(root)


def cmd_import(args, root):
    """Read a hand-sorted dataset and say what it holds. Reads only."""
    from modules.teach import benchmark

    aliases = benchmark.load_aliases(args.aliases)
    data = benchmark.read_dataset(args.dataset, aliases, args.group)
    return benchmark.report(data, args.dataset, args.min_train)


def cmd_add_reviewed(args, root):
    """A reviewed video into a hand-sorted dataset, thin classes only and
    capped. Says what it would do; ``--apply`` does it."""
    from modules.teach import benchmark, intake

    if args.undo:
        return intake.undo(args.dataset, args.video)
    if args.drop:
        return intake.drop(args.dataset, args.video, args.drop)
    if not args.review:
        raise ValueError("give the folder of reviewed crops (or --undo)")
    planned = intake.plan(args.dataset, args.review, args.video,
                          thin_under=0 if args.everything else args.thin_under,
                          cap=0 if args.everything else args.cap,
                          aliases=benchmark.load_aliases(args.aliases),
                          exclude=args.exclude or ())
    result = intake.summary(planned, paths=args.paths)
    if args.apply:
        result["applied"] = intake.apply(planned)
        result["then"] = "compare-added: did it help on the dataset's other videos?"
    else:
        result["then"] = "nothing was changed; repeat with --apply to add these"
    return result


def cmd_compare_added(args, root):
    """Did the added videos make the model better on the dataset's others?"""
    from model_training.action_head import compare

    def say(message):
        print(message, file=sys.stderr)

    return compare.compare(args.dataset, args.added or None, seeds=args.seeds,
                           folds=args.folds, steps=args.steps, aliases=args.aliases,
                           cache=args.cache, parts=args.parts, log=say)


def cmd_dataset_health(args, root):
    """Is a hand-sorted dataset healthy, and which classes need more videos?"""
    from modules.teach import benchmark, dataset_health

    return dataset_health.check(args.dataset, benchmark.load_aliases(args.aliases), args.group)


def cmd_evaluate(args, root):
    """How the loop and a model do on a hand-sorted dataset; saved under root."""
    import time

    from modules.teach import benchmark

    def say(message):
        print(message, file=sys.stderr)

    aliases = benchmark.load_aliases(args.aliases)
    data = benchmark.read_dataset(args.dataset, aliases, args.group)
    result = {"dataset": os.path.abspath(args.dataset), "aliases": aliases}
    result["set"] = list(args.set)
    result["embedder"] = args.embedder
    if not args.no_simulate:
        result["simulation"] = benchmark.simulate(
            data["clips"], make_embedder(args.embedder), root, seeds=args.seeds,
            sheet_size=args.sheet_size, max_sheets=args.max_sheets,
            rng_seed=args.rng, settings=parse_settings(args.set), progress=say,
            minimum=args.min_examples)
    if not args.no_sort_test:
        result["new_footage"] = benchmark.sort_test(
            data["clips"], make_embedder(args.embedder), root, holdout=args.holdout,
            max_examples=args.max_examples, rng_seed=args.rng,
            settings=parse_settings(args.set), progress=say, minimum=args.min_examples)
    if args.head:
        from modules.teach.sort import head_scorer

        result["model"] = {"head": os.path.abspath(args.head)}
        result["model"].update(benchmark.model_test(
            data["clips"], head_scorer(args.head), progress=say))
    os.makedirs(root, exist_ok=True)
    saved = os.path.join(root, time.strftime("evaluate-%Y%m%d-%H%M%S.json"))
    with open(saved, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    result["saved"] = saved
    return result


def cmd_from_dataset(args, root):
    """A hand-sorted dataset as the examples, then new footage sorted by it."""
    from types import SimpleNamespace

    from modules.teach import benchmark, dataset_sort
    from modules.teach.cut import cut_project
    from modules.teach.sort import head_classifier, sort_project

    def say(message):
        print(message, file=sys.stderr)

    if not args.skip_checks:
        from modules.teach import doctor
        doctor.require(root)
    if os.path.exists(os.path.join(root, project_mod.PROJECT_FILE)):
        project = Project.load(root)
    else:
        project = Project.create(root, project_mod.ACTIONS)
        for key, value in dataset_sort.FROM_DATASET_SETTINGS.items():
            setattr(project.settings, key, value)
    if project.task != project_mod.ACTIONS:
        raise ValueError("a dataset of clips teaches actions; use an actions project")
    if args.prototypes:
        project.settings.prototypes_per_class = args.prototypes
    if args.scorer:
        project.settings.scorer = args.scorer
    data = benchmark.read_dataset(args.dataset, benchmark.load_aliases(args.aliases),
                                  args.group)
    examples = dataset_sort.add_dataset(project, data["clips"],
                                        max_examples=args.max_examples,
                                        minimum=args.min_examples)
    project.save()
    say(f"from-dataset: {examples['classes']} classes, {examples['examples']} examples"
        + (f"; left out (fewer than {args.min_examples} clips): "
           + ", ".join(f"{k} {v}" for k, v in examples["left_out"].items())
           if examples["left_out"] else ""))
    videos = []
    if args.videos:
        videos = cmd_add_video(SimpleNamespace(items=args.videos), project)["sources"]
    cut = cut_project(project, progress=lambda s, i, n: say(f"cut {s}: {i}/{n}")
                      if i == n or i % 50 == 0 else None)
    classifier = head_classifier(args.head) if args.head else None

    def embedded(i, n):
        if i == n or i % 200 == 0:
            say(f"from-dataset: {args.embedder} vectors {i}/{n}")

    sorted_ = sort_project(project, make_embedder(args.embedder), model_classifier=classifier,
                           progress=embedded)
    project = Project.load(root)
    shown = videos or [s.id for s in project.sources]
    return {"project": project.root, "examples": examples, "cut": cut,
            "scorer": sorted_.get("scorer"),
            **({"linear": sorted_["linear"]} if "linear" in sorted_ else {}),
            "auto_accepted": sorted_["auto"]["accepted"],
            "videos": dataset_sort.lay_out(project, shown),
            "still_to_check": dataset_sort.pending_of(project, shown),
            "skipped_folders": data["skipped"]}


def cmd_by_class(args, project):
    """Rebuild by-class/ folders and timelines from the current verdicts."""
    from modules.teach import dataset_sort
    return {"videos": dataset_sort.lay_out(project, args.sources or None)}


def cmd_group(args, project):
    from modules.teach import group
    return group.group_samples(project, make_embedder(), k=args.k, split=args.split,
                               progress=lambda i, n: print(f"embedded {i}/{n}",
                                                          file=sys.stderr)
                               if i == n or i % 50 == 0 else None)


def cmd_group_sheet(args, project):
    from modules.teach import group
    return group.render_group_sheet(project, args.id, shown=args.shown)


def cmd_name_group(args, project):
    from modules.teach import group
    return group.name_group(project, args.id, name=args.name or "", nothing=args.nothing,
                            mixed=args.mixed, reopen=args.reopen, wrong=args.wrong or "",
                            shown=args.shown, description=args.description or "")


def cmd_move(args, project):
    from modules.teach import group
    ids = [i for i in (args.samples or "").split(",") if i.strip()]
    if args.group is not None and args.tiles:
        from modules.teach.review import parse_numbers
        shown = group.tiles(project, args.group, args.shown)
        ids += [shown[n - 1].id for n in parse_numbers(args.tiles) if 0 < n <= len(shown)]
    return group.move_samples(project, ids, to_class=args.to_class or "",
                              nothing=args.nothing, reject=args.reject,
                              undecided=args.undecided, to_group=args.to_group,
                              new_group=args.new_group,
                              description=args.description or "")


def cmd_detect(args, project):
    from modules.teach import evidence
    return evidence.detect_samples(project, progress=lambda i, n: print(
        f"detected {i}/{n}", file=sys.stderr) if i == n or i % 25 == 0 else None)


def cmd_rules(args, project):
    """The rules file (made from a template with --init), and how each rule did."""
    from modules.teach import evidence
    path = evidence.init_rules(project) if args.init else evidence.rules_path(project)
    if not os.path.exists(path):
        return {"rules": path, "exists": False,
                "message": "no rules yet: `rules --init` writes a template to fill in"}
    added = []
    if args.add_classes:
        for name in evidence.rule_classes(project):
            if project.get_class(name) is None:
                project.add_class(name)
                added.append(name)
        project.save()
    guesses = evidence.rule_guesses(project)
    fired = {}
    for cls, _share in guesses.values():
        fired[cls] = fired.get(cls, 0) + 1
    record = evidence.rule_record(project)
    return {"rules": path, "exists": True, "fired": fired,
            **({"classes_added": added} if added else {}),
            "events": {e: v[0] for e, v in evidence.rule_events(project).items()},
            "checked": record,
            "trusted": [c for c in record if evidence.trusted(project, c, record)]}


def cmd_health(args, project):
    from modules.teach import health
    return health.report(project)


def cmd_projects(args, root):
    """Every project under the user data folder (or ``--project``, a folder of
    projects), with how far along and how healthy each one is."""
    from modules.teach import health
    from modules.teach.status import next_step

    parent = os.path.abspath(args.project) if args.project else project_mod.projects_root()
    out = []
    for entry in sorted(os.listdir(parent)) if os.path.isdir(parent) else []:
        folder = os.path.join(parent, entry)
        if not os.path.exists(os.path.join(folder, project_mod.PROJECT_FILE)):
            continue
        try:
            project = Project.load(folder)
            found = health.checks(project)
            decided = sum(1 for s in project.samples if s.verdict != project_mod.PENDING)
            out.append({"name": project.name, "project": project.root,
                        "task": project.task, "created": project.created,
                        "videos": len(project.sources), "samples": len(project.samples),
                        "decided": decided, "classes": project.class_names(),
                        "rounds": len(project.rounds),
                        "health": health.verdict(found),
                        "next": next_step(project)})
        except Exception as exc:            # one broken project must not hide the rest
            out.append({"name": entry, "project": folder, "error": str(exc)})
    return {"folder": parent, "projects": out}


def cmd_delete(args, project):
    """The whole project folder, to the Recycle Bin. Footage added from disk
    stays where it is; footage downloaded from a link lives in the project and
    goes with it. A model installed from it stays installed."""
    from PySide6.QtCore import QFile

    root = project.root
    if not QFile.moveToTrash(root):
        raise RuntimeError(f"could not move {root} to the Recycle Bin (is a file in it "
                           "still open?); close it and try again, or delete the folder "
                           "by hand")
    return {"deleted": root, "name": project.name}


def cmd_status(args, project):
    from modules.teach.status import report
    return report(project)


def parse_settings(pairs, settings=None) -> dict:
    """``["key=value", ...]`` -> values typed like the settings they change."""
    settings = settings or project_mod.Settings()
    known = project_mod.Settings.__dataclass_fields__
    changed = {}
    for pair in pairs or ():
        key, _, value = pair.partition("=")
        if key not in known:
            raise KeyError(f"no setting {key!r}; settings: {sorted(known)}")
        current = getattr(settings, key)
        if isinstance(current, bool):
            changed[key] = value.lower() in ("1", "true", "yes", "on")
        else:
            changed[key] = type(current)(value)
    return changed


def cmd_set(args, project):
    changed = parse_settings(args.pairs, project.settings)
    for key, value in changed.items():
        setattr(project.settings, key, value)
    project.save()
    return {"settings": vars(project.settings), "changed": changed}


# ---------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m modules.teach",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--project",
                   help="project folder, or a name under the app's user data "
                        "(every command but `projects` needs one)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="start a project")
    s.add_argument("--task", required=True, choices=project_mod.TASKS)
    s.add_argument("--name")
    s.add_argument("--clip-seconds", type=float, dest="clip_seconds")
    s.add_argument("--focus", action="store_true",
                   help="actions: crop samples to the people in them (modules/crop)")

    s = sub.add_parser("seed", help="objects: start from one box drawn around the thing")
    s.add_argument("--video", required=True)
    s.add_argument("--time", type=float, required=True, help="seconds into the video")
    s.add_argument("--box", required=True, help="x,y,w,h as fractions of the frame")
    s.add_argument("--class", dest="cls", required=True)
    s.add_argument("--description")

    s = sub.add_parser("find", help="objects: look for seeded things in every sample")
    s.add_argument("--from-detector", dest="from_detector", metavar="CLASS",
                   help="propose one box per sample from this class of the project's "
                        "own detector (run detect first), to accept or fix")
    s.add_argument("--as", dest="as_class", metavar="CLASS",
                   help="with --from-detector: the class the proposals are for")
    s.add_argument("--min-confidence", dest="min_confidence", type=float, default=0.3)
    s.add_argument("--skip-similar", dest="skip_similar", type=float, default=0.0,
                   help="with --from-detector: skip a frame whose CLIP picture is this "
                        "alike (0..1, e.g. 0.95) to one already asked about")

    s = sub.add_parser("add-class", help="something to find")
    s.add_argument("name")
    s.add_argument("--description")
    s.add_argument("--target", type=int)

    s = sub.add_parser("rename-class")
    s.add_argument("old")
    s.add_argument("new")

    s = sub.add_parser("check-name", help="is this a good class name?")
    s.add_argument("name")

    s = sub.add_parser("suggest-names", help="stock labels that describe some examples")
    s.add_argument("--clip", action="append")
    s.add_argument("--sample", action="append")
    s.add_argument("--class", dest="cls")
    s.add_argument("--top", type=int, default=5)

    s = sub.add_parser("add-video", help="footage: files, folders or URLs")
    s.add_argument("items", nargs="+")

    s = sub.add_parser("add-example", help="clips or samples that show a class")
    s.add_argument("--class", dest="cls", required=True)
    s.add_argument("--clip", action="append")
    s.add_argument("--sample", action="append")

    sub.add_parser("cut", help="cut footage into samples")
    sub.add_parser("focus", help="actions: person-focused crops of each sample")

    s = sub.add_parser("sort", help="score and propose a class for every sample")
    s.add_argument("--folders", action="store_true", help="also lay out sorted/ folders")
    s.add_argument("--head", help="a trained action head folder to propose with "
                                  "(default: the project's installed round)")
    s.add_argument("--no-model", action="store_true", dest="no_model",
                   help="do not use the project's trained model as a second opinion")

    s = sub.add_parser("folders", help="lay out sorted/ folders, or --read them back")
    s.add_argument("--read", action="store_true")
    s.add_argument("--confirm", action="append",
                   help="class folders whose unmoved files are confirmed; 'all' for every one")

    s = sub.add_parser("review", help="draw the next contact sheet")
    s.add_argument("--size", type=int, default=24)
    s.add_argument("--window", action="store_true",
                   help="review by clicking, in a window, instead of a sheet image")
    s.add_argument("--class", dest="cls")

    s = sub.add_parser("verdict", help="record what a contact sheet shows")
    s.add_argument("--sheet", type=int, required=True)
    s.add_argument("--accept")
    s.add_argument("--reject")
    s.add_argument("--negative")
    s.add_argument("--relabel", action="append", help="N=<class>, repeatable")
    s.add_argument("--accept-rest", action="store_true", dest="accept_rest")

    s = sub.add_parser("boxes", help="object projects: boxes on accepted samples")
    s.add_argument("action", choices=["propose", "review", "verdict", "reopen", "worklist",
                                      "import"])
    s.add_argument("files", nargs="*")
    s.add_argument("--sheet", type=int)
    s.add_argument("--size", type=int, default=20)
    s.add_argument("--accept")
    s.add_argument("--reject")
    s.add_argument("--accept-rest", action="store_true", dest="accept_rest")
    s.add_argument("--accept-all", action="store_true", dest="accept_all",
                   help="import: the labeller's points are already checked")
    s.add_argument("--empty",
                   help="verdict: tiles whose frame shows nothing to box (kept as empty frames)")
    s.add_argument("--fix", action="append",
                   help="verdict: N=x,y,w,h, the box tile N should have had "
                        "(fractions of the frame; repeatable)")
    s.add_argument("--window", action="store_true",
                   help="review: by clicking, in a window, instead of a sheet image")

    s = sub.add_parser("group", help="group undecided samples by look, to name "
                                     "group by group")
    s.add_argument("--k", type=int, help="how many groups (default: from the number "
                                         "of samples)")
    s.add_argument("--split", type=int, help="split this (mixed) group instead")

    s = sub.add_parser("group-sheet", help="draw a group's tiles as one image")
    s.add_argument("id", type=int)
    s.add_argument("--shown", type=int, default=12)

    s = sub.add_parser("name-group", help="say what a group is")
    s.add_argument("id", type=int)
    what = s.add_mutually_exclusive_group(required=True)
    what.add_argument("--name", help="the class its tiles show")
    what.add_argument("--nothing", action="store_true",
                      help="its tiles show none of the classes")
    what.add_argument("--mixed", action="store_true",
                      help="more than one thing: check it sample by sample")
    what.add_argument("--reopen", action="store_true", help="undo what was said")
    s.add_argument("--wrong", help="tile numbers that do not belong, e.g. 3,7-8")
    s.add_argument("--shown", type=int, default=12, help="tiles the group showed")
    s.add_argument("--description")

    s = sub.add_parser("move", help="put samples in a class, nothing, unusable, back to "
                                    "undecided, or another group")
    s.add_argument("--samples", help="sample ids, comma-separated")
    s.add_argument("--group", type=int, help="with --tiles: tile numbers of this group")
    s.add_argument("--tiles", help="tile numbers of --group, e.g. 3,7-8")
    s.add_argument("--shown", type=int, default=12, help="tiles the group showed")
    where = s.add_mutually_exclusive_group(required=True)
    where.add_argument("--to-class", dest="to_class")
    where.add_argument("--nothing", action="store_true", help="none of the classes")
    where.add_argument("--reject", action="store_true", help="unusable")
    where.add_argument("--undecided", action="store_true", help="undo a decision")
    where.add_argument("--to-group", type=int, dest="to_group")
    where.add_argument("--new-group", action="store_true", dest="new_group")
    s.add_argument("--description")

    sub.add_parser("detect", help="find objects in every sample with the dataset's "
                                  "detector (detector_model, detector_classes)")
    s = sub.add_parser("rules", help="rules naming a class from the objects found")
    s.add_argument("--init", action="store_true", help="write a template rules.yaml")
    s.add_argument("--add-classes", action="store_true", dest="add_classes",
                   help="add the classes the rules name in `class:` keys")

    sub.add_parser("health", help="is the dataset healthy, and how good was the sorting")
    sub.add_parser("projects", help="every project, how far along and how healthy")
    sub.add_parser("delete", help="move the whole project folder to the Recycle Bin")

    sub.add_parser("build", help="write the dataset")

    s = sub.add_parser("train", help="train a round")
    s.add_argument("--epochs", type=int)
    s.add_argument("--install", choices=["if-better", "always", "never"],
                   default="if-better")

    sub.add_parser("status", help="where it stands, and the next command")

    s = sub.add_parser("auto", help="run every unattended step until one needs a look")
    s.add_argument("--train", action="store_true", help="include training")

    s = sub.add_parser("quick", help="examples folder + videos -> as far as it can go alone")
    s.add_argument("--task", choices=project_mod.TASKS,
                   help="needed when the project does not exist yet")
    s.add_argument("--examples", help="folder with one subfolder of clips per class")
    s.add_argument("--videos", nargs="+", default=[], help="files, folders or URLs")
    s.add_argument("--focus", action="store_true")
    s.add_argument("--train", action="store_true")
    s.add_argument("--skip-checks", action="store_true", dest="skip_checks",
                   help="do not run `doctor` first")

    sub.add_parser("doctor", help="is this machine ready? (seconds; nothing is loaded)")
    sub.add_parser("share", help="the installed detector, drafted for the model hub")

    s = sub.add_parser("import", help="read a hand-sorted train/val/test dataset: "
                                      "what it holds (reads only)")
    s.add_argument("dataset", help="folder holding train/, val/ and test/")
    s.add_argument("--aliases", help="JSON {name: name or \"\"} to rename or leave out")
    s.add_argument("--group", default=DEFAULT_GROUP,
                   help="regex for the video a clip came from, in its file name")
    s.add_argument("--min-train", type=int, default=project_mod.MIN_TO_TRAIN,
                   dest="min_train")

    s = sub.add_parser("add-reviewed", help="add a reviewed video to a hand-sorted "
                                            "dataset: thin classes only, capped")
    s.add_argument("dataset", help="folder holding train/, val/ and test/")
    s.add_argument("review", nargs="?", help="folder of reviewed crops, one folder per class")
    s.add_argument("--video", required=True, help="the name this video gets in the dataset")
    s.add_argument("--thin-under", type=int, default=200, dest="thin_under",
                   help="add a folder only when a class of it has fewer clips than this")
    s.add_argument("--cap", type=int, default=50, help="most crops taken from one folder")
    s.add_argument("--everything", action="store_true",
                   help="no limits (measured worse; for comparing)")
    s.add_argument("--aliases", help="JSON {name: name or \"\"} to rename or leave out")
    s.add_argument("--apply", action="store_true", help="add them (default: only say what would be)")
    s.add_argument("--undo", action="store_true", help="take this video's added crops out again")
    s.add_argument("--exclude", nargs="*", help="review folders to leave out")
    s.add_argument("--paths", action="store_true", help="list each folder's chosen crops")
    s.add_argument("--drop", nargs="*", help="take out what was added to these class folders")

    s = sub.add_parser("dataset-health", help="a hand-sorted dataset: what would skew it, "
                                              "and which classes need more videos")
    s.add_argument("dataset", help="folder holding train/, val/ and test/")
    s.add_argument("--aliases", help="JSON {name: name or \"\"} to rename or leave out")
    s.add_argument("--group", default=DEFAULT_GROUP,
                   help="regex for the video a clip came from, in its file name")

    s = sub.add_parser("compare-added", help="did the added videos help on the dataset's "
                                             "other videos? (trains heads; minutes)")
    s.add_argument("dataset", help="folder holding train/, val/ and test/")
    s.add_argument("--added", nargs="*", help="video names (default: those add-reviewed recorded)")
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--steps", type=int, default=1500)
    s.add_argument("--aliases", help="JSON {name: name or \"\"} to rename or leave out")
    s.add_argument("--cache", help="feature cache file (.npz)")
    s.add_argument("--parts", choices=("kinds", "folders"),
                   help="also score parts of the added clips on their own, to say which to drop")

    s = sub.add_parser("evaluate", help="measure the loop (and a model) against a "
                                        "hand-sorted dataset")
    s.add_argument("dataset", help="folder holding train/, val/ and test/")
    s.add_argument("--aliases", help="JSON {name: name or \"\"} to rename or leave out")
    s.add_argument("--group", default=DEFAULT_GROUP,
                   help="regex for the video a clip came from, in its file name")
    s.add_argument("--seeds", type=int, default=5, help="examples each class starts with")
    s.add_argument("--sheet-size", type=int, default=24, dest="sheet_size")
    s.add_argument("--max-sheets", type=int, dest="max_sheets")
    s.add_argument("--rng", type=int, default=0, help="which examples are picked")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="a project setting for the simulation, e.g. "
                        "prototypes_per_class=4; repeatable")
    s.add_argument("--no-simulate", action="store_true", dest="no_simulate",
                   help="skip replaying the review loop")
    s.add_argument("--no-sort-test", action="store_true", dest="no_sort_test",
                   help="skip sorting held-out videos by the rest")
    s.add_argument("--holdout", type=float, default=0.2,
                   help="share of videos held out as new footage")
    s.add_argument("--max-examples", type=int, default=200, dest="max_examples",
                   help="examples per class when sorting held-out videos")
    s.add_argument("--min-examples", type=int, default=project_mod.MIN_TO_TRAIN,
                   dest="min_examples",
                   help="leave out classes with fewer clips than this (0 keeps all)")
    s.add_argument("--embedder", choices=("clip", "frame-encoder"), default="clip",
                   help="what turns samples into vectors (frame-encoder: SigLIP2, "
                        "examples only)")
    s.add_argument("--head", help="a trained action head folder to test on val and test")

    s = sub.add_parser("from-dataset", help="a hand-sorted dataset as the examples; "
                                            "new videos cut and sorted by it")
    s.add_argument("dataset", help="folder holding train/ (and val/)")
    s.add_argument("--videos", nargs="+", default=[], help="files, folders or URLs")
    s.add_argument("--aliases", help="JSON {name: name or \"\"} to rename or leave out")
    s.add_argument("--group", default=DEFAULT_GROUP,
                   help="regex for the video a clip came from, in its file name")
    s.add_argument("--max-examples", type=int, default=200, dest="max_examples",
                   help="examples per class (a prototype averages at most 200)")
    s.add_argument("--embedder", choices=("clip", "frame-encoder"), default="clip",
                   help="what turns samples into vectors (frame-encoder: SigLIP2, "
                        "examples only)")
    s.add_argument("--head", help="a trained action head folder as a second opinion")
    s.add_argument("--prototypes", type=int,
                   help="centres per class (a new project gets 3; 1 = the mean)")
    s.add_argument("--scorer", choices=("linear", "prototypes"),
                   help="how samples are scored (a new project: linear, trained on the "
                        "dataset; prototypes: the nearest class centre)")
    s.add_argument("--min-examples", type=int, default=project_mod.MIN_TO_TRAIN,
                   dest="min_examples",
                   help="leave out classes with fewer clips than this (0 keeps all)")
    s.add_argument("--skip-checks", action="store_true", dest="skip_checks",
                   help="do not run `doctor` first")

    s = sub.add_parser("by-class", help="rebuild by-class/<video>/<class>/ folders "
                                        "and timeline.csv from the verdicts")
    s.add_argument("sources", nargs="*", help="source ids (default: every video)")

    s = sub.add_parser("set", help="change settings: key=value ...")
    s.add_argument("pairs", nargs="+")
    return p


COMMANDS = {
    "add-class": cmd_add_class, "rename-class": cmd_rename_class,
    "check-name": cmd_check_name, "suggest-names": cmd_suggest_names,
    "add-video": cmd_add_video, "add-example": cmd_add_example, "cut": cmd_cut,
    "focus": cmd_focus, "sort": cmd_sort, "folders": cmd_folders,
    "review": cmd_review, "verdict": cmd_verdict, "boxes": cmd_boxes,
    "find": cmd_find, "build": cmd_build, "train": cmd_train, "status": cmd_status, "set": cmd_set,
    "auto": cmd_auto, "share": cmd_share, "by-class": cmd_by_class,
    "group": cmd_group, "group-sheet": cmd_group_sheet, "name-group": cmd_name_group,
    "health": cmd_health, "move": cmd_move, "detect": cmd_detect, "rules": cmd_rules, "delete": cmd_delete,
}


def run(argv=None) -> tuple:
    """``(exit code, result dict)``; what ``main`` prints."""
    import io

    complaint = io.StringIO()
    try:
        with contextlib.redirect_stderr(complaint):
            args = parser().parse_args(argv)
    except SystemExit as exc:
        if not exc.code:                    # --help: argparse printed it, as asked
            sys.stderr.write(complaint.getvalue())
            raise
        # Bad arguments: an answer like any other, not an exit, so the panel
        # and ``auto`` (which call this in-process) get told instead of dying.
        lines = [ln for ln in complaint.getvalue().splitlines() if ln.strip()]
        return 2, {"error": (lines[-1].split(" error: ", 1)[-1] if lines
                            else "bad arguments"),
                   "usage": "\n".join(lines[:-1])}
    if args.command == "projects":
        try:
            with contextlib.redirect_stdout(sys.stderr):
                return 0, cmd_projects(args, None)
        except OSError as exc:
            return 2, {"error": f"{type(exc).__name__}: {exc}"}
    if not args.project:
        return 2, {"error": "--project is required"}
    root = resolve_root(args.project)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if args.command == "init":
                result = cmd_init(args, root)
            elif args.command == "doctor":
                result = cmd_doctor(args, root)
            elif args.command == "seed":
                result = cmd_seed(args, root)
                from modules.teach.status import next_step
                result.setdefault("next", next_step(Project.load(root)))
            elif args.command == "import":
                result = cmd_import(args, root)
            elif args.command == "evaluate":
                result = cmd_evaluate(args, root)
            elif args.command == "add-reviewed":
                result = cmd_add_reviewed(args, root)
            elif args.command == "compare-added":
                result = cmd_compare_added(args, root)
            elif args.command == "dataset-health":
                result = cmd_dataset_health(args, root)
            elif args.command == "from-dataset":
                result = cmd_from_dataset(args, root)
            elif args.command == "quick":
                result = cmd_quick(args, root)
                result.setdefault("next", result.get("stopped_at"))
            else:
                if not os.path.exists(os.path.join(root, project_mod.PROJECT_FILE)):
                    raise FileNotFoundError(f"no project at {root}; run init first")
                project = Project.load(root)
                result = COMMANDS[args.command](args, project)
                if args.command not in ("status", "auto", "delete"):
                    from modules.teach.status import next_step
                    result = dict(result or {})
                    result.setdefault("next", next_step(Project.load(root)))
        code = 1 if (result or {}).get("errors") else 0
        return code, result
    except (KeyError, ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        return 2, {"error": f"{type(exc).__name__}: {message}"}


def main(argv=None) -> int:
    code, result = run(argv)
    print(json.dumps(result, indent=2, default=str))
    return code
