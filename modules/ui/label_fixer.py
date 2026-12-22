"""The label check as a window: each finding with a button that fixes it.

Under the findings is what every training run so far found and got wrong, each
against the one before it on the same held-back pictures — so the way to use
this is one fix, one training run, one look.

What a fix concerns and how it is stored is ``modules.vision.label_fixes``;
this only asks the questions. The pictures come out in turn from different
videos, every answer is saved as it is given, and closing a window half way
keeps what was done.
"""
from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QDialog, QDialogButtonBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QRadioButton, QScrollArea, QVBoxLayout, QWidget,
)

from modules.ui.theme import DARK as THEME
from modules.vision import label_fixes as fixes
from modules.vision import training_report as report
from modules.vision.label_store import LabelStore, source_of, split_store

WORDS = {report.BAD: "Fix first", report.WARN: "Weak", report.OK: "Good"}
COLOURS = {report.BAD: THEME.danger, report.WARN: THEME.warning, report.OK: THEME.success}
VIDEO_FILTER = "Videos (*.mp4 *.mkv *.mov *.avi *.webm *.m4v);;All files (*)"
PER_PAGE = 12
NEW_FRAMES = 60
BACKUP_NOTE = "Your labels as they were are kept beside them, in a file ending in .before-fixes."


def _image(frame):
    """BGR frame → the PIL image the box canvas draws on."""
    from PIL import Image
    return Image.fromarray(frame[:, :, ::-1].copy())


def _thumb(frame, width: int) -> QPixmap:
    rgb = frame[:, :, ::-1].copy()
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(image).scaledToWidth(width, Qt.SmoothTransformation)


class PictureQueue(QDialog):
    """One picture after another, with its boxes, until done or closed."""

    def __init__(self, store_path: str, keys: Sequence, classes: Sequence, intro: str,
                 current: str = "", read: Callable = fixes.read_frame, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fix the examples")
        self.store_path, self.keys, self.read = store_path, list(keys), read
        self.classes, self.current = list(classes), current or list(classes)[0]
        self.at, self.answered, self.canvas = -1, set(), None

        note = QLabel(intro + "\n\nDrag an edge or corner to fit a box, drag inside it to move it, "
                      "drag on the picture to draw a new one, Delete removes the picked one. "
                      "To change what a box is, click it once and pick the class (or keys 1-9).")
        note.setWordWrap(True)
        self.count = QLabel()
        self.count.setStyleSheet(f"color:{THEME.text_dim};")

        picker = QHBoxLayout()
        self.group, self.class_buttons = QButtonGroup(self), []
        for i, name in enumerate(self.classes):
            button = QRadioButton(f"{i + 1}  {name}")
            button.clicked.connect(lambda _=False, n=name: self._pick(n))
            self.group.addButton(button)
            picker.addWidget(button)
            self.class_buttons.append(button)
        picker.addStretch(1)

        self.holder = QVBoxLayout()
        row = QHBoxLayout()
        for text, tip, slot, key in (
                ("Back (B)", "The picture before this one, as it was saved.", self.back, "B"),
                ("Save and next (Enter)", "Keep these boxes.", self.save, "Return"),
                ("Nothing here (N)", "There is nothing to find in this picture.",
                 self.nothing, "N"),
                ("Skip (S)", "Leave this picture as it is.", self.next, "S")):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            QShortcut(QKeySequence(key), self, activated=slot)
            row.addWidget(button)
            if slot == self.back:
                self.back_button = button
        row.addStretch(1)
        stop = QPushButton("Stop here")
        stop.setAutoDefault(False)
        stop.clicked.connect(self.accept)
        row.addWidget(stop)

        root = QVBoxLayout(self)
        root.addWidget(note)
        root.addWidget(self.count)
        root.addLayout(picker)
        root.addLayout(self.holder)
        root.addLayout(row)
        self.next()

    def _pick(self, name: str) -> None:
        self.current = name
        if self.canvas is not None:
            self.canvas.set_class(name)
            self.canvas.setFocus()

    def _picked(self, index: int) -> None:
        self.class_buttons[index].setChecked(True)
        self.current = self.classes[index]

    @property
    def saved(self) -> int:
        """Pictures answered, each once however often it was gone back to."""
        return len(self.answered)

    def next(self) -> None:
        at = self.at + 1
        while at < len(self.keys):
            frame = self.read(*self.keys[at])
            if frame is not None:
                self._show(at, frame)
                return
            at += 1
        self.accept()

    def back(self) -> None:
        """The readable picture before this one; changes here are not saved."""
        for at in range(self.at - 1, -1, -1):
            frame = self.read(*self.keys[at])
            if frame is not None:
                self._show(at, frame)
                return

    def _show(self, at: int, frame) -> None:
        from modules.teach.review_window import BoxCanvas

        self.at = at
        self.back_button.setEnabled(at > 0)
        if self.canvas is not None:
            self.holder.removeWidget(self.canvas)
            self.canvas.deleteLater()
        key = self.keys[self.at]
        store = LabelStore(self.store_path).load()
        boxes = [(b.box, b.class_name) for b in fixes.shown(store, key)]
        self.canvas = BoxCanvas(_image(frame), boxes, max_size=(1100, 620),
                                class_names=self.classes, default_class=self.current)
        self.canvas.picked.connect(self._picked)
        self._picked(self.classes.index(self.current))
        for name, button in zip(self.classes, self.class_buttons):
            button.setStyleSheet(f"color:{self.canvas.colour(name)}; font-weight:bold;")
        self.holder.addWidget(self.canvas, 0, Qt.AlignCenter)
        self.canvas.setFocus()
        self.count.setText(f"Picture {self.at + 1} of {len(self.keys)}, "
                           f"{self.saved} saved. From {source_of(key[0])}.")

    def _write(self, items) -> None:
        fixes.save_picture(self.store_path, self.keys[self.at], items)
        self.answered.add(self.at)
        self.next()

    def save(self) -> None:
        items = self.canvas.items()
        if not items:
            # Enter on an untouched new frame must not claim it is empty.
            self.count.setText("Nothing is marked. Draw a box, or press N if there is "
                               "nothing to find here.")
            return
        self._write(items)

    def nothing(self) -> None:
        self._write([])


class EmptyPictures(QDialog):
    """Pages of pictures; click the ones with something in them, keep the rest."""

    def __init__(self, store_path: str, keys: Sequence,
                 read: Callable = fixes.read_frame, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pictures with nothing in them")
        self.store_path, self.keys, self.read = store_path, list(keys), read
        self.at, self.saved, self.tiles = 0, 0, []
        note = QLabel("Click every picture that shows something the model should find. The "
                      "others are saved as pictures with nothing in them.")
        note.setWordWrap(True)
        self.count = QLabel()
        self.count.setStyleSheet(f"color:{THEME.text_dim};")
        self.grid = QGridLayout()
        keep = QPushButton("Save the rest and go on (Enter)")
        keep.setDefault(True)
        keep.clicked.connect(self.save)
        stop = QPushButton("Stop here")
        stop.setAutoDefault(False)
        stop.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addWidget(keep)
        row.addStretch(1)
        row.addWidget(stop)
        root = QVBoxLayout(self)
        root.addWidget(note)
        root.addWidget(self.count)
        root.addLayout(self.grid)
        root.addLayout(row)
        self.load()

    def load(self) -> None:
        for _, tile in self.tiles:
            self.grid.removeWidget(tile)
            tile.deleteLater()
        self.tiles = []
        while self.at < len(self.keys) and len(self.tiles) < PER_PAGE:
            key = self.keys[self.at]
            self.at += 1
            frame = self.read(*key)
            if frame is None:
                continue
            tile = QPushButton()
            tile.setCheckable(True)
            tile.setAutoDefault(False)
            picture = _thumb(frame, 270)
            tile.setIcon(picture)
            tile.setIconSize(picture.size())
            tile.setStyleSheet(
                f"QPushButton{{border:3px solid {THEME.border};padding:2px;}}"
                f"QPushButton:checked{{border-color:{THEME.danger};}}")
            tile.setAccessibleName(f"Picture {self.at}")
            self.grid.addWidget(tile, len(self.tiles) // 4, len(self.tiles) % 4)
            self.tiles.append((key, tile))
        if not self.tiles:
            self.accept()
            return
        self.count.setText(f"{self.saved} saved, {len(self.keys) - self.at} more to look at.")

    def save(self) -> None:
        self.saved += fixes.add_empty(
            self.store_path, [k for k, tile in self.tiles if not tile.isChecked()])
        self.load()


class TestVideos(QDialog):
    """Which videos the model is only ever checked on."""

    def __init__(self, store: LabelStore, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Test videos")
        note = QLabel("The model never trains on the ticked videos; every run is checked on "
                      "them. Changing them later makes new scores no longer comparable with "
                      "old ones, so pick them once: about one picture in five, showing "
                      "every class.")
        note.setWordWrap(True)
        self.list = QListWidget()
        held = set(store.held_out)
        if not held:
            train, val = split_store(store)
            held = ({source_of(g[0].video) for g in val}
                    - {source_of(g[0].video) for g in train})
        self.total = 0
        for name, n in sorted(fixes.sources(store).items(), key=lambda x: (-x[1], x[0])):
            item = QListWidgetItem(f"{name}  ({n})")
            item.setData(Qt.UserRole, (name, n))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in held else Qt.Unchecked)
            self.list.addItem(item)
            self.total += n
        self.share = QLabel()
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Save)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.list.itemChanged.connect(self._count)
        root = QVBoxLayout(self)
        for w in (note, self.list, self.share, buttons):
            root.addWidget(w)
        self.resize(520, 560)
        self._count()

    def _ticked(self) -> list:
        items = [self.list.item(i) for i in range(self.list.count())]
        return [i.data(Qt.UserRole) for i in items if i.checkState() == Qt.Checked]

    def names(self) -> list:
        return [name for name, _ in self._ticked()]

    def _count(self, *_args) -> None:
        n = sum(count for _, count in self._ticked())
        self.share.setText(f"{n} of {self.total} pictures ({n / max(1, self.total):.0%}).")
        self.ok.setEnabled(0 < n < self.total)


class LabelFixer(QWidget):
    """The findings, a button for each, and how every run so far did."""

    changed = Signal()                  # the labels are not what they were

    def __init__(self, store_path: str, runs_dir: str = "", parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Check of the examples")
        self.store_path, self.runs_dir = store_path, runs_dir
        self._backed_up = False
        self.head = QLabel()
        self.head.setWordWrap(True)
        self.rows = QVBoxLayout()
        self.runs = QVBoxLayout()
        inner = QWidget()
        body = QVBoxLayout(inner)
        body.addWidget(self.head)
        body.addLayout(self.rows)
        title = QLabel("<b>After each training run</b>")
        body.addWidget(title)
        body.addLayout(self.runs)
        body.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(inner)
        tests = QPushButton("Test videos…")
        tests.setToolTip("Choose the videos every run is checked on.")
        tests.clicked.connect(self.fix_test)
        page = QPushButton("Open as a page")
        page.clicked.connect(self.open_page)
        row = QHBoxLayout()
        row.addWidget(tests)
        row.addWidget(page)
        row.addStretch(1)
        root = QVBoxLayout(self)
        root.addWidget(scroll, 1)
        root.addLayout(row)
        self.resize(900, 720)
        self.refresh()

    # ── showing ──────────────────────────────────────────────────────────

    def refresh(self) -> None:
        store = LabelStore(self.store_path).load()
        self.result = report.health(report.from_store(store))
        waiting = fixes.to_check(store)
        if waiting:
            self.result["checks"].insert(0, {
                "level": report.WARN, "name": f"{len(waiting)} pictures to check",
                "detail": "They carry a first guess. Training leaves them out until you "
                          "have confirmed or corrected them.", "fix": "",
                "kind": report.TO_CHECK, "classes": []})
        self.head.setText(
            f"{self.result['pictures']} pictures from {self.result.get('sources', 0)} "
            f"video(s), {self.result['empty']} with nothing in them. Fix one thing, train, "
            "and see below whether it helped.")
        self._clear(self.rows)
        self.fix_buttons = []
        for check in self.result["checks"]:
            self.rows.addWidget(self._row(check))
        self._clear(self.runs)
        runs = report.history(self.runs_dir) if self.runs_dir else []
        for run in reversed(runs):
            self.runs.addWidget(self._run_row(run))
        if not runs:
            note = QLabel("Nothing trained yet. The first run is what later ones are "
                          "compared with, so it is worth one before fixing anything.")
            note.setWordWrap(True)
            self.runs.addWidget(note)

    @staticmethod
    def _clear(layout) -> None:
        while layout.count():
            widget = layout.takeAt(0).widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _row(self, check: dict) -> QWidget:
        from html import escape
        card = QFrame()
        card.setObjectName("finding")
        card.setStyleSheet(f"QFrame#finding{{border:1px solid {THEME.border};"
                           f"border-radius:6px;}}")
        text = QLabel(f"<span style='color:{COLOURS[check['level']]}'><b>"
                      f"{WORDS[check['level']]}</b></span> &nbsp;<b>{escape(check['name'])}</b>"
                      f"<br>{escape(check['detail'])} {escape(check['fix'])}")
        text.setWordWrap(True)
        row = QHBoxLayout(card)
        row.addWidget(text, 1)
        if check["kind"] and check["level"] != report.OK:
            if check["kind"] == report.EXAMPLES:
                out = QPushButton("Leave out")
                out.setToolTip("Do not train on this class. Its examples are kept.")
                out.clicked.connect(lambda _=False, c=check: self.leave_out(c["classes"][0]))
                row.addWidget(out)
            button = QPushButton("Fix")
            button.setAccessibleName(f"Fix: {check['name']}")
            button.clicked.connect(lambda _=False, c=check: self.fix(c))
            row.addWidget(button)
            self.fix_buttons.append((check, button))
        return card

    def _run_row(self, run: dict) -> QWidget:
        holder = QWidget()
        colour = {report.BETTER: THEME.success, report.WORSE: THEME.danger}.get(
            run["verdict"], THEME.text_dim)
        text = QLabel(f"<b>Run {run['run']}</b>: found {run['right']} of {run['marked']}, "
                      f"{run['false']} on nothing. "
                      f"<span style='color:{colour}'>{run['text']}</span>")
        text.setWordWrap(True)
        see = QPushButton("Report")
        see.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(run["page"])))
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(text, 1)
        row.addWidget(see)
        return holder

    def open_page(self) -> None:
        path = report.write_html(
            os.path.join(os.path.dirname(os.path.abspath(self.store_path)),
                         "training_run", "examples.html"),
            self.result, title="Check of the examples")
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    # ── fixing ───────────────────────────────────────────────────────────

    def fix(self, check: dict) -> None:
        {report.TO_CHECK: self.fix_to_check,
         report.EMPTY: self.fix_empty,
         report.TEST: self.fix_test,
         report.EXAMPLES: lambda: self.fix_examples(check["classes"][0]),
         report.REDRAW: lambda: self.fix_redraw(check["classes"]),
         report.IN_USE: lambda: self.fix_in_use(check["classes"])}[check["kind"]]()

    def _prepare(self) -> None:
        if not self._backed_up:
            fixes.backup(self.store_path)
            self._backed_up = True

    def _done(self) -> None:
        self.refresh()
        self.changed.emit()

    def _videos(self, title: str) -> list:
        return QFileDialog.getOpenFileNames(self, title, "", VIDEO_FILTER)[0]

    def _queue(self, keys, classes, intro, current="") -> None:
        if not keys:
            QMessageBox.information(self, "Fix the examples", "No pictures left for this.")
            return
        self._prepare()
        PictureQueue(self.store_path, keys, classes, intro, current, parent=self).exec()
        self._done()

    def fix_to_check(self) -> None:
        store = LabelStore(self.store_path).load()
        names = sorted({b.class_name for b in store.accepted() + store.pending()} - {""})
        self._queue(fixes.to_check(store), names,
                    "These boxes are a first guess. Press Enter if they are right; otherwise "
                    "click a box and pick the class that fits it.")

    def fix_empty(self) -> None:
        videos = self._videos("Videos to take ordinary pictures from")
        if not videos:
            return
        store = LabelStore(self.store_path).load()
        keys = fixes.new_frames(store, videos, NEW_FRAMES)
        if keys:
            self._prepare()
            EmptyPictures(self.store_path, keys, parent=self).exec()
            self._done()

    def fix_examples(self, name: str) -> None:
        videos = self._videos(f"Videos that show: {name}")
        if not videos:
            return
        store = LabelStore(self.store_path).load()
        self._queue(fixes.new_frames(store, videos, NEW_FRAMES), store.class_names(),
                    f"Mark everything you see, not only \u201c{name}\u201d: anything left "
                    "unmarked teaches the model that it is not there. Skip what does not "
                    "help.", name)

    def fix_redraw(self, classes: Sequence) -> None:
        store = LabelStore(self.store_path).load()
        self._queue(fixes.to_redraw(store, classes), store.class_names(),
                    "These boxes came from clicks. Pull each one to the real size of the "
                    "thing.")

    def fix_in_use(self, classes: Sequence) -> None:
        store = LabelStore(self.store_path).load()
        ask = QDialog(self)
        ask.setWindowTitle("Two classes for one")
        note = QLabel("Which one is in use has to be a class of its own. Name the new "
                      "classes, separated by commas; then go through the pictures and give "
                      "each box the one that fits.")
        note.setWordWrap(True)
        names = QLineEdit(", ".join(f"{c} {state}" for c in classes
                                    for state in ("in use", "only visible")))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(ask.accept)
        buttons.rejected.connect(ask.reject)
        layout = QVBoxLayout(ask)
        for w in (note, names, buttons):
            layout.addWidget(w)
        ask.resize(620, 160)
        if not ask.exec():
            return
        self.start_in_use(store, classes, names.text())

    def start_in_use(self, store: LabelStore, classes: Sequence, names: str) -> None:
        new = [n.strip() for n in names.split(",") if n.strip()]
        if not new:
            return
        listed = list(dict.fromkeys(new + store.class_names()))
        self._queue(fixes.with_all(store, classes), listed,
                    "Click a box once, then the class that fits it.", new[0])

    def leave_out(self, name: str) -> None:
        answer = QMessageBox.question(
            self, "Leave out", f"Stop training on \u201c{name}\u201d? Its examples are kept, "
            f"but no longer used. {BACKUP_NOTE}")
        if answer != QMessageBox.Yes:
            return
        self._prepare()
        fixes.leave_out(self.store_path, name)
        self._done()

    def fix_test(self) -> None:
        dialog = TestVideos(LabelStore(self.store_path).load(), self)
        if dialog.exec():
            self._prepare()
            fixes.set_test_videos(self.store_path, dialog.names())
            self._done()


def import_folder(parent, on_done: Callable) -> Optional[str]:
    """Ask for a folder of labeller exports and make one set of examples of it."""
    folder = QFileDialog.getExistingDirectory(parent, "Folder with the labeller's exports")
    if not folder:
        return None
    name, ok = QInputDialog.getText(parent, "Import a folder", "Name for these examples:",
                                    text="examples")
    if not ok or not name.strip():
        return None
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in name.strip())
    path = os.path.join(folder, "_" + safe, "labels.json")
    result = fixes.import_labeler_folder(folder, path)
    on_done(path)
    return (f"Imported {result['boxes']} example(s) in {result['pictures']} pictures"
            + (f"; {len(result['missing'])} export(s) had no video beside them"
               if result["missing"] else "") + ".")
