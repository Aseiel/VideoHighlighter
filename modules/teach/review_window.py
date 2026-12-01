"""Review by clicking: the contact sheet as a window.

The same batch and verdicts as ``review`` (``next_sheet`` / ``apply_verdicts``),
without typing tile numbers. Each tile starts at the answer the guess implies,
so for a batch of good guesses the whole job is one key:

* a tile guessed as a class starts **accepted** (green);
* a tile guessed "none of these" starts **none** (grey);
* an unsure tile starts **undecided** (yellow) and stays in the queue unless
  it is given an answer.

Click a tile to cycle accept -> reject -> none -> undecided. Right-click to
say which class it really is. Double-click plays the clip. Enter saves and
loads the next batch, and by default re-sorts first, so what was just
accepted sharpens the guesses on the next one.

    python -m modules.teach --project <name> review --window
    python -m modules.teach --project <name> boxes review --window

The box window is the same with one frame per tile and the proposed box drawn
on it: accept, reject or leave undecided.

Qt lives only here; everything it does goes through the modules the command
line uses, so the two can never disagree about what a verdict means.
"""
from __future__ import annotations

import os
from typing import Callable, Optional

from PySide6.QtCore import QObject, QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QGridLayout, QHBoxLayout, QLabel, QMenu, QMessageBox,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from modules.teach import review
from modules.teach.project import NONE, Project

ACCEPT, REJECT, NEGATIVE, UNDECIDED = "accept", "reject", "none", "undecided"
CYCLE = (ACCEPT, REJECT, NEGATIVE, UNDECIDED)
COLOURS = {ACCEPT: "#2e9d57", REJECT: "#c0392b", NEGATIVE: "#7f8c8d",
           UNDECIDED: "#d4a017"}
MARKS = {ACCEPT: "✓", REJECT: "✗", NEGATIVE: "∅", UNDECIDED: "?"}


def _pixmap(image, max_width: int) -> QPixmap:
    rgb = image.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimage = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format_RGB888)
    pixmap = QPixmap.fromImage(qimage.copy())
    if pixmap.width() > max_width:
        pixmap = pixmap.scaledToWidth(max_width, Qt.SmoothTransformation)
    return pixmap


def initial_state(item: dict, class_names) -> tuple:
    """``(state, label)`` a tile starts in, from what it was guessed as."""
    guess = item["proposed"]
    if guess in class_names:
        return ACCEPT, guess
    if guess == NONE:
        return NEGATIVE, ""
    return UNDECIDED, ""


def verdict_args(states: dict, guesses: dict) -> dict:
    """Tile states -> ``review.apply_verdicts`` keyword arguments.

    ``states`` maps tile number to ``(state, label)``; ``guesses`` to what the
    tile was guessed as. A tile accepted as its guess is an accept; accepted
    as anything else, a relabel; undecided tiles are left out.
    """
    accept, reject, negative, relabel = [], [], [], []
    for n, (state, label) in sorted(states.items()):
        if state == ACCEPT and label == guesses.get(n):
            accept.append(str(n))
        elif state == ACCEPT and label:
            relabel.append(f"{n}={label}")
        elif state == REJECT:
            reject.append(str(n))
        elif state == NEGATIVE:
            negative.append(str(n))
    return {"accept": ",".join(accept), "reject": ",".join(reject),
            "negative": ",".join(negative), "relabel": relabel}


class Tile(QLabel):
    changed = Signal()

    def __init__(self, n: int, item: dict, image, sample_path: str, class_names,
                 max_width: int = 560, choices=CYCLE):
        super().__init__()
        self.n, self.item, self.path = n, item, sample_path
        self.class_names = list(class_names)
        self.choices = tuple(choices)
        self.state, self.label = initial_state(item, self.class_names)
        self.picture = _pixmap(image, max_width)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAlignment(Qt.AlignCenter)
        if NEGATIVE in self.choices:
            self.setToolTip("Click: accept / reject / none / undecided.  Right-click: "
                            "it is another class.  Double-click: play.")
        else:
            self.setToolTip("Click: accept / reject / undecided.  Double-click: play.")
        self.refresh()

    def refresh(self):
        colour = COLOURS[self.state]
        answer = {ACCEPT: self.label, REJECT: "reject", NEGATIVE: "none of these",
                  UNDECIDED: "undecided"}[self.state]
        self.setStyleSheet(f"QLabel {{ border: 5px solid {colour}; background: #111; }}"
                           f"QLabel:focus {{ border: 5px solid #ffffff; }}")
        self.setPixmap(self.picture)
        self.caption = f"{self.n}  {MARKS[self.state]} {answer}   ({self.item['caption']})"
        self.changed.emit()

    def set_state(self, state: str, label: str = ""):
        self.state = state
        if state == ACCEPT:
            guess = self.item["proposed"]
            self.label = label or (guess if guess in self.class_names else self.label)
            if not self.label:                      # nothing to accept it as
                self.state = UNDECIDED
        else:
            self.label = ""
        self.refresh()

    def cycle(self):
        order = list(self.choices)
        at = order.index(self.state) if self.state in order else -1
        self.set_state(order[(at + 1) % len(order)])

    def mousePressEvent(self, event):
        self.setFocus()
        if event.button() == Qt.LeftButton:
            self.cycle()
        elif event.button() == Qt.RightButton and NEGATIVE in self.choices:
            menu = QMenu(self)
            for name in self.class_names:
                menu.addAction(f"it is: {name}", lambda n=name: self.set_state(ACCEPT, n))
            menu.addSeparator()
            menu.addAction("none of these", lambda: self.set_state(NEGATIVE))
            menu.addAction("reject (unclear / bad cut)", lambda: self.set_state(REJECT))
            menu.exec(event.globalPosition().toPoint())

    def mouseDoubleClickEvent(self, event):
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(self.path)))

    def keyPressEvent(self, event):
        keys = {Qt.Key_A: ACCEPT, Qt.Key_R: REJECT, Qt.Key_N: NEGATIVE,
                Qt.Key_U: UNDECIDED}
        if event.key() in keys and keys[event.key()] in self.choices:
            self.set_state(keys[event.key()])
        elif event.key() == Qt.Key_Space:
            self.cycle()
        else:
            super().keyPressEvent(event)


class _SortWorker(QObject):
    done = Signal(object)

    def __init__(self, root: str, make_embedder: Callable):
        super().__init__()
        self.root, self.make_embedder = root, make_embedder

    def run(self):
        from modules.teach.sort import sort_project
        try:
            project = Project.load(self.root)
            self.done.emit(sort_project(project, self.make_embedder()))
        except Exception as exc:                 # shown, never raised into Qt
            self.done.emit({"error": f"{type(exc).__name__}: {exc}"})


class ReviewWindow(QWidget):
    """One batch at a time; Enter saves it and moves on."""

    def __init__(self, root: str, size: int = 24, class_name: Optional[str] = None,
                 frame_reader: Optional[Callable] = None,
                 make_embedder: Optional[Callable] = None):
        super().__init__()
        self.root, self.size, self.class_name = root, size, class_name
        self.frame_reader = frame_reader
        self.make_embedder = make_embedder
        self.tiles: list = []
        self.holders: list = []
        self.record: dict = {}
        self._thread = None
        self.setWindowTitle("Check the guesses")
        self.resize(1300, 900)

        self.header = QLabel()
        self.header.setWordWrap(True)
        self.progress = QLabel()
        self.grid = QGridLayout()
        body = QWidget()
        body.setLayout(self.grid)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        self.scroll = scroll

        self.resort = QCheckBox("Re-sort with what I just checked before the next batch")
        self.resort.setChecked(make_embedder is not None or frame_reader is None)
        self.save_next = QPushButton("Save and next batch  (Enter)")
        self.save_next.clicked.connect(lambda: self.save(and_next=True))
        self.save_close = QPushButton("Save and close")
        self.save_close.clicked.connect(lambda: self.save(and_next=False))
        all_ok = QPushButton("All shown are right")
        all_ok.clicked.connect(self.accept_all)

        buttons = QHBoxLayout()
        buttons.addWidget(all_ok)
        buttons.addWidget(self.resort)
        buttons.addStretch(1)
        buttons.addWidget(self.save_close)
        buttons.addWidget(self.save_next)

        layout = QVBoxLayout(self)
        layout.addWidget(self.header)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.progress)
        layout.addLayout(buttons)
        for key in (Qt.Key_Return, Qt.Key_Enter):
            QShortcut(QKeySequence(key), self, activated=lambda: self.save(and_next=True))
        self.load_batch()

    # --- batches --------------------------------------------------------------

    def load_batch(self, record: Optional[dict] = None):
        for holder in self.holders:
            self.grid.removeWidget(holder)
            holder.deleteLater()
        self.tiles, self.holders = [], []
        project = Project.load(self.root)
        self.record = record if record is not None else self.fetch(project)
        if not self.record:
            self.header.setText("<b>Nothing left to check.</b> Close this window and run "
                                "<code>status</code> for the next step.")
            self.save_next.setEnabled(False)
            self.update_progress(project)
            return
        self.header.setText(self.intro())
        columns = self.columns(project)
        for i, (item, image) in enumerate(zip(self.record["items"], self.record["tiles"])):
            tile = self.make_tile(project, item, image,
                                  max_width=560 if columns == 2 else 280)
            caption = QLabel()
            caption.setWordWrap(True)
            tile.caption_label = caption
            tile.changed.connect(lambda t=tile: t.caption_label.setText(t.caption))
            tile.changed.emit()
            cell = QVBoxLayout()
            cell.addWidget(tile)
            controls = self.tile_controls(tile)
            if controls is not None:
                cell.addWidget(controls)
            cell.addWidget(caption)
            holder = QWidget()
            holder.setLayout(cell)
            self.grid.addWidget(holder, i // columns, i % columns)
            self.tiles.append(tile)
            self.holders.append(holder)
        if self.tiles:
            self.tiles[0].setFocus()
        self.to_top()
        self.update_progress(project)

    def to_top(self):
        """A new batch starts at its first tile, not where the last one was
        scrolled to (again once the new tiles are laid out)."""
        bar = self.scroll.verticalScrollBar()
        bar.setValue(0)
        QTimer.singleShot(0, bar, lambda: bar.setValue(0))

    # What a batch is, and how its tiles behave: the box window overrides these.

    def tile_controls(self, tile) -> Optional[QWidget]:
        """Widgets shown under a tile, between it and its caption: none here."""
        return None

    def fetch(self, project: Project) -> dict:
        return review.next_sheet(project, size=self.size, class_name=self.class_name,
                                 frame_reader=self.frame_reader, keep_tiles=True)

    def intro(self) -> str:
        return (f"<b>Batch {self.record['sheet']}</b> — each tile already shows its "
                "guess. Click the wrong ones: click cycles accept / reject / none of "
                "these / undecided; right-click to say which class it really is; "
                "double-click to play. Then press Enter.")

    def columns(self, project: Project) -> int:
        return 2 if project.task == "actions" else 4

    def make_tile(self, project: Project, item: dict, image, max_width: int) -> Tile:
        paths = {s.id: s.path for s in project.samples}
        return Tile(item["n"], item, image, paths.get(item["sample"], ""),
                    project.class_names(), max_width=max_width)

    def apply(self, project: Project) -> dict:
        guesses = {t.n: t.item["proposed"] for t in self.tiles}
        return review.apply_verdicts(project, self.record["sheet"],
                                     **verdict_args(self.states(), guesses), by="window")

    def update_progress(self, project: Project):
        counts = project.counts()
        self.progress.setText("   ".join(
            f"<b>{name}</b>: {c['accepted']} of {c['target']}" for name, c in counts.items()))

    def accept_all(self):
        for tile in self.tiles:
            if tile.state == UNDECIDED and tile.item["proposed"] not in tile.class_names:
                continue
            tile.set_state(ACCEPT if tile.item["proposed"] in tile.class_names else NEGATIVE)

    def states(self) -> dict:
        return {t.n: (t.state, t.label) for t in self.tiles}

    def save(self, and_next: bool = True) -> dict:
        if not self.record:
            if not and_next:
                self.close()
            return {}
        result = self.apply(Project.load(self.root))
        if result.get("errors"):
            QMessageBox.warning(self, "Not saved", "\n".join(result["errors"]))
            return result
        if not and_next:
            self.close()
            return result
        if self.resort.isChecked():
            self.resort_then_load()
        else:
            self.load_batch()
        return result

    def resort_then_load(self):
        from modules.teach.cli import make_embedder
        self.save_next.setEnabled(False)
        self.header.setText("<b>Re-sorting with what you just checked…</b>")
        self._thread = QThread(self)
        self._worker = _SortWorker(self.root, self.make_embedder or make_embedder)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.done.connect(self._sorted)
        self._thread.start()

    def _sorted(self, result):
        self._thread.quit()
        self._thread.wait()
        self.save_next.setEnabled(True)
        if isinstance(result, dict) and result.get("error"):
            QMessageBox.warning(self, "Re-sort failed", result["error"])
        self.load_batch()


HANDLE = 8          # px around an edge or corner that grabs it


def drag_box(box: tuple, grab: str, dx: float, dy: float) -> tuple:
    """A normalised ``(x, y, w, h)`` after dragging ``grab`` by ``(dx, dy)``.

    ``grab`` is the part held: ``"move"``, or the edges it touches out of
    ``l``, ``r``, ``t``, ``b`` (a corner is two). Edges cannot cross; the
    result stays inside the frame and keeps at least a sliver of size.
    """
    x0, y0, w, h = box
    x1, y1 = x0 + w, y0 + h
    least = 0.005
    if grab == "move":
        dx = min(max(dx, -x0), 1.0 - x1)
        dy = min(max(dy, -y0), 1.0 - y1)
        return (x0 + dx, y0 + dy, w, h)
    if "l" in grab:
        x0 = min(max(0.0, x0 + dx), x1 - least)
    if "r" in grab:
        x1 = max(min(1.0, x1 + dx), x0 + least)
    if "t" in grab:
        y0 = min(max(0.0, y0 + dy), y1 - least)
    if "b" in grab:
        y1 = max(min(1.0, y1 + dy), y0 + least)
    return (x0, y0, x1 - x0, y1 - y0)


def span_box(ax: float, ay: float, bx: float, by: float) -> tuple:
    """The normalised ``(x, y, w, h)`` spanned by two corners, dragged in any
    direction, kept inside the frame."""
    clip = lambda v: min(max(v, 0.0), 1.0)  # noqa: E731
    ax, ay, bx, by = clip(ax), clip(ay), clip(bx), clip(by)
    return (min(ax, bx), min(ay, by), abs(bx - ax), abs(by - ay))


CLASS_COLOURS = ("#2ecc71", "#3498db", "#e67e22", "#e84393", "#f1c40f", "#9b59b6")


class BoxCanvas(QLabel):
    """One frame with its boxes, to be pulled into shape: drag an edge or
    corner to resize the picked box, drag inside a box to pick and move it,
    drag where there is no box to draw another one, Delete removes the picked
    box. Each box has a class: keys 1-9 (or the editor's buttons) set the class
    new boxes get, and the picked box's. Only a box clicked on purpose is
    picked: a box just drawn, moved or resized is let go, so
    choosing the next box's class never recolours it. Boxes are kept normalised, as labels.json keeps them."""

    picked = Signal(int)                      # index of the picked box's class

    def __init__(self, image, boxes, max_size=(1200, 760), class_names=None,
                 default_class: str = ""):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.base = _pixmap(image, max_size[0])
        if self.base.height() > max_size[1]:
            self.base = self.base.scaledToHeight(max_size[1], Qt.SmoothTransformation)
        self.setFixedSize(self.base.size())
        self.class_names = list(class_names or ([default_class] if default_class else [""]))
        self.current = default_class if default_class in self.class_names else self.class_names[0]
        self.boxes, self.classes = [], []
        for box, cls in as_box_list(boxes, self.current):
            self.boxes.append(tuple(float(v) for v in box))
            self.classes.append(cls if cls in self.class_names else self.current)
        self.active = -1                          # nothing picked until clicked
        self._grab, self._start, self._from = "", None, None
        self._moved = False
        self.redraw()

    @property
    def box(self) -> Optional[tuple]:
        """The picked box (the one being dragged)."""
        return self.boxes[self.active] if 0 <= self.active < len(self.boxes) else None

    def items(self) -> list:
        """``[(box, class), ...]`` as kept."""
        return list(zip(self.boxes, self.classes))

    def set_class(self, name: str):
        """The class of the picked box, and of boxes drawn from now on."""
        if name not in self.class_names:
            return
        self.current = name
        if self.box is not None:
            self.classes[self.active] = name
        self.redraw()

    def _rect(self, box):
        w, h = self.base.width(), self.base.height()
        x, y, bw, bh = box
        return x * w, y * h, (x + bw) * w, (y + bh) * h

    def _edges(self, box, px: float, py: float) -> str:
        x0, y0, x1, y1 = self._rect(box)
        near = lambda a, b: abs(a - b) <= HANDLE  # noqa: E731
        inside_x, inside_y = x0 - HANDLE <= px <= x1 + HANDLE, y0 - HANDLE <= py <= y1 + HANDLE
        grab = ""
        if inside_y and near(px, x0):
            grab += "l"
        elif inside_y and near(px, x1):
            grab += "r"
        if inside_x and near(py, y0):
            grab += "t"
        elif inside_x and near(py, y1):
            grab += "b"
        return grab

    def hit(self, px: float, py: float) -> tuple:
        """``(index, grab)`` under the point: an edge of the picked box first,
        then any box's edge, then inside a box (the topmost), else ``(-1, "new")``."""
        order = ([self.active] if self.box is not None else []) + [
            i for i in reversed(range(len(self.boxes))) if i != self.active]
        for i in order:
            grab = self._edges(self.boxes[i], px, py)
            if grab:
                return i, grab
        for i in order:
            x0, y0, x1, y1 = self._rect(self.boxes[i])
            if x0 < px < x1 and y0 < py < y1:
                return i, "move"
        return -1, "new"

    def grab_at(self, px: float, py: float) -> str:
        return self.hit(px, py)[1]

    def colour(self, cls: str) -> str:
        i = self.class_names.index(cls) if cls in self.class_names else 0
        return CLASS_COLOURS[i % len(CLASS_COLOURS)]

    def redraw(self):
        from PySide6.QtGui import QColor, QPainter, QPen
        picture = self.base.copy()
        painter = QPainter(picture)
        for i, (box, cls) in enumerate(zip(self.boxes, self.classes)):
            colour = QColor(self.colour(cls))
            painter.setPen(QPen(colour, 4 if i == self.active else 2))
            x0, y0, x1, y1 = self._rect(box)
            painter.drawRect(int(x0), int(y0), int(x1 - x0), int(y1 - y0))
            if len(self.class_names) > 1 and cls:
                painter.drawText(int(x0) + 3, max(12, int(y0) - 4), cls)
        painter.end()
        self.setPixmap(picture)

    def delete_active(self):
        if self.box is not None:
            del self.boxes[self.active]
            del self.classes[self.active]
            self.active = -1
            self.redraw()

    def mousePressEvent(self, event):
        self.setFocus()
        p = event.position()
        index, self._grab = self.hit(p.x(), p.y())
        if self._grab == "new":
            w, h = self.base.width(), self.base.height()
            self.boxes.append((p.x() / w, p.y() / h, 0.005, 0.005))
            self.classes.append(self.current)
            index = len(self.boxes) - 1        # grab stays "new": drawn from this corner
        self._moved = False
        self.active = index
        self.current = self.classes[index]
        self._start, self._from = (p.x(), p.y()), self.box
        self.picked.emit(self.class_names.index(self.current))
        self.redraw()

    def mouseMoveEvent(self, event):
        p = event.position()
        if self._start is None:
            cursors = {"move": Qt.SizeAllCursor, "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor,
                       "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor, "lt": Qt.SizeFDiagCursor,
                       "rb": Qt.SizeFDiagCursor, "rt": Qt.SizeBDiagCursor,
                       "lb": Qt.SizeBDiagCursor}
            self.setCursor(cursors.get(self.grab_at(p.x(), p.y()), Qt.CrossCursor))
            return
        w, h = self.base.width(), self.base.height()
        if self._grab == "new":
            self.boxes[self.active] = span_box(self._start[0] / w, self._start[1] / h,
                                               p.x() / w, p.y() / h)
        else:
            dx = (p.x() - self._start[0]) / w
            dy = (p.y() - self._start[1]) / h
            self.boxes[self.active] = drag_box(self._from, self._grab, dx, dy)
        self._moved = True
        self.redraw()

    def mouseReleaseEvent(self, event):
        self._start = None
        # A click without a drag makes a sliver, not a box: drop it.
        box = self.box
        if box is not None and (box[2] < 0.01 or box[3] < 0.01):
            self.delete_active()
        elif self._moved:
            # Drawn, moved or resized: that box is done. Only a plain click
            # (no drag) keeps a box picked, to change its class.
            self.active = -1
            self.redraw()
        self._moved = False

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_active()
        elif Qt.Key_1 <= key <= Qt.Key_9 and key - Qt.Key_1 < len(self.class_names):
            self.set_class(self.class_names[key - Qt.Key_1])
            self.picked.emit(key - Qt.Key_1)
        else:
            super().keyPressEvent(event)


def as_box_list(value, default_class: str = "") -> list:
    """One box ``(x, y, w, h)`` or several, each maybe ``{"box", "class"}`` or
    ``(box, class)``, as ``[(box, class), ...]``."""
    if not value:
        return []
    if isinstance(value, dict) or isinstance(value[0], (int, float)):
        value = [value]
    out = []
    for entry in value:
        if isinstance(entry, dict):
            out.append((tuple(entry["box"]), str(entry.get("class") or default_class)))
        elif len(entry) == 2 and not isinstance(entry[0], (int, float)):
            out.append((tuple(entry[0]), str(entry[1] or default_class)))
        else:
            out.append((tuple(entry), default_class))
    return out


class BoxEditor:
    """A modal editor for one tile's boxes. Enter keeps them, Escape leaves them."""

    def __init__(self, image, boxes, title: str, on_done: Callable,
                 class_names=None, default_class: str = ""):
        from PySide6.QtWidgets import QButtonGroup, QDialog, QRadioButton
        self.dialog = QDialog()
        self.dialog.setWindowTitle(title)
        self.canvas = BoxCanvas(image, boxes, class_names=class_names,
                                default_class=default_class)
        several = len(self.canvas.class_names) > 1
        hint = QLabel("Drag an edge or corner to fit a box; drag inside a box to move it; "
                      "drag where there is no box to draw another (two things, two boxes). "
                      + ("The buttons below (or keys 1-9) choose the class of the next box "
                         "you draw; to change a box's class, click the box once (no drag), then the "
                         "class. " if several else "")
                      + "Delete removes the picked box. Enter keeps the boxes.")
        hint.setWordWrap(True)
        keep = QPushButton("Keep these boxes  (Enter)")
        keep.setDefault(True)
        keep.clicked.connect(self.dialog.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.dialog.reject)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(cancel)
        row.addWidget(keep)
        layout = QVBoxLayout(self.dialog)
        layout.addWidget(hint)
        self.class_buttons = []
        if several:
            picker = QHBoxLayout()
            group = QButtonGroup(self.dialog)
            for i, name in enumerate(self.canvas.class_names):
                button = QRadioButton(f"{i + 1}  {name}")
                button.setStyleSheet(f"color: {self.canvas.colour(name)}; font-weight: bold;")
                group.addButton(button)
                button.clicked.connect(lambda _=False, n=name: self.canvas.set_class(n))
                picker.addWidget(button)
                self.class_buttons.append(button)
            picker.addStretch(1)
            layout.addLayout(picker)
            self.canvas.picked.connect(lambda i: self.class_buttons[i].setChecked(True))
            self.class_buttons[self.canvas.class_names.index(self.canvas.current)].setChecked(True)
        layout.addWidget(self.canvas)
        layout.addLayout(row)
        self.on_done = on_done

    def exec(self) -> bool:
        if self.dialog.exec():
            self.on_done(self.canvas.items())
            return True
        return False


class BoxTile(Tile):
    """A box tile: clicking the picture opens the box to pull into shape; the
    answer itself is picked with the buttons under it (``BoxAnswers``)."""

    def __init__(self, *args, read_at: Optional[Callable] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.read_at = read_at
        self.fixed_boxes: Optional[list] = None
        self.max_width = kwargs.get("max_width", 280)
        self.original = self.picture             # the proposal as drawn, for "OK" after a fix
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click: adjust the box, or draw it anew.  Wrong = nothing to box in "
                        "this frame; if it is there but the box is off, adjust it instead.  "
                        "Keys: C correct, W wrong, S skip an unreadable frame.  "
                        "Double-click: play.")

    def _frame(self):
        from modules.teach import boxes
        return (self.read_at or boxes._read_at)(self.item["video"], self.item["time"])

    def fix(self) -> bool:
        """Open the frame large with the box; True when a box was kept."""
        import cv2
        from PIL import Image
        frame = self._frame()
        if frame is None:
            QMessageBox.warning(self, "No frame", "That frame could not be read.")
            return False
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return BoxEditor(image, self.fixed_boxes or [(self.item["box"], self.item["class_name"])],
                         "Fix the boxes", lambda kept: self.set_fixed(kept, frame),
                         class_names=self.class_names,
                         default_class=self.item["class_name"]).exec()

    def set_fixed(self, kept, frame=None):
        """The boxes this frame should have; none left means nothing to box."""
        kept = [(tuple(float(v) for v in b), c)
                for b, c in as_box_list(kept, self.item["class_name"])]
        if not kept:
            self.set_state(NEGATIVE)
            return
        self.fixed_boxes = kept
        if frame is not None:
            from modules.teach import boxes, review
            drawn = frame
            for box, _cls in kept:
                drawn = boxes._draw(drawn, box, "")
            self.picture = _pixmap(review._tile([drawn], 220), self.max_width)
        self.state, self.label = ACCEPT, self.item["class_name"]
        self.refresh()

    def refresh(self):
        super().refresh()
        if self.state == ACCEPT:
            kept = getattr(self, "fixed_boxes", None)
            if not kept:
                answer = "✓ correct"
            else:
                names = sorted({c for _b, c in kept})
                answer = ("✓ correct, adjusted" if len(kept) == 1 and names == [self.item["class_name"]]
                          else f"✓ {len(kept)} box{'es' if len(kept) > 1 else ''}: " + ", ".join(names))
        else:
            answer = {NEGATIVE: "✗ wrong: nothing to box here", REJECT: "skipped (unreadable)",
                      UNDECIDED: "undecided"}[self.state]
        self.caption = f"{self.n}  {answer}   ({self.item['caption']})"
        self.changed.emit()

    def set_state(self, state: str, label: str = ""):
        if state != ACCEPT:
            self.fixed_boxes = None
            self.picture = getattr(self, "original", self.picture)
        super().set_state(state, label)

    def mousePressEvent(self, event):
        # The picture is for looking and fixing, never for cycling answers: a
        # stray click must not change a verdict.
        self.setFocus()
        if event.button() == Qt.LeftButton:
            self.fix()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key_F, Qt.Key_E):
            self.fix()
        elif key in (Qt.Key_C, Qt.Key_B, Qt.Key_A):
            self.set_state(ACCEPT)
        elif key in (Qt.Key_W, Qt.Key_N):
            self.set_state(NEGATIVE)
        elif key == Qt.Key_S:
            self.set_state(REJECT)       # unreadable: left out of training
        elif key == Qt.Key_Space:
            pass                         # no cycling here; the buttons say what it is
        else:
            super().keyPressEvent(event)


BOX_ANSWER, NO_BOX_ANSWER = "box", "no box"
BOX_ANSWERS = ((BOX_ANSWER, "✓ Correct"), (NO_BOX_ANSWER, "✗ Wrong"))


def tile_answer(tile) -> Optional[str]:
    """Which answer a box tile's state is: a box (as proposed, or adjusted),
    or none in this frame. A skipped or undecided tile is neither."""
    return {ACCEPT: BOX_ANSWER, NEGATIVE: NO_BOX_ANSWER}.get(tile.state)


class BoxAnswers(QWidget):
    """Two answers under a box tile: there is a box (the one shown, or as
    adjusted by clicking the picture), or there is nothing to box in this
    frame. A box in the wrong place is not a third answer: it is adjusted,
    or drawn anew. Kept in step with the tile's keys and editor."""

    def __init__(self, tile: BoxTile):
        from PySide6.QtWidgets import QButtonGroup, QRadioButton
        super().__init__()
        self.tile = tile
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        for key, text in BOX_ANSWERS:
            button = QRadioButton(text)
            self.group.addButton(button)
            self.buttons[key] = button
            row.addWidget(button)
            button.clicked.connect(lambda _=False, k=key: self.pick(k))
        row.addStretch(1)
        tile.changed.connect(self.sync)
        self.sync()

    def pick(self, key: str):
        # "Box" keeps an adjusted box if there is one; "No box" drops it.
        self.tile.set_state(ACCEPT if key == BOX_ANSWER else NEGATIVE)

    def sync(self):
        key = tile_answer(self.tile)
        for k, button in self.buttons.items():
            button.blockSignals(True)
            button.setChecked(k == key)
            button.blockSignals(False)
        if key is None:                          # undecided: nothing picked
            self.group.setExclusive(False)
            for button in self.buttons.values():
                button.setChecked(False)
            self.group.setExclusive(True)


def box_verdict_args(tiles) -> dict:
    """Box tiles -> ``boxes.apply_verdicts`` keyword arguments: a fixed tile
    goes in ``fixed`` and nowhere else."""
    accept, reject, empty, fixed = [], [], [], {}
    for tile in sorted(tiles, key=lambda t: t.n):
        if getattr(tile, "fixed_boxes", None):
            fixed[tile.n] = [{"box": list(b), "class": c} for b, c in tile.fixed_boxes]
        elif tile.state == ACCEPT:
            accept.append(str(tile.n))
        elif tile.state == REJECT:
            reject.append(str(tile.n))
        elif tile.state == NEGATIVE:
            empty.append(str(tile.n))
    return {"accept": ",".join(accept), "reject": ",".join(reject),
            "empty": ",".join(empty), "fixed": fixed}


class BoxReviewWindow(ReviewWindow):
    """The proposed boxes, one frame per tile: is the box around the thing?

    Under each tile, one answer is picked (``BoxAnswers``): Correct, or Wrong
    (nothing to box: the frame is kept as an empty one). Clicking the picture
    opens the editor to move, resize, redraw or add boxes, each with its
    class; the adjusted boxes are kept. Verdicts go through ``boxes.apply_verdicts``, as ``boxes verdict``
    does.
    """

    def __init__(self, root: str, size: int = 24, read_at: Optional[Callable] = None):
        self.read_at = read_at
        super().__init__(root, size, make_embedder=None, frame_reader=read_at)
        self.setWindowTitle("Check the boxes")
        self.resort.setChecked(False)
        self.resort.hide()
        self.back = QPushButton("◀ Back to the last batch")
        self.back.setToolTip("Take back the answers of the batch saved last and show it again")
        self.back.clicked.connect(self.go_back)
        self.layout().itemAt(self.layout().count() - 1).layout().insertWidget(0, self.back)

    def fetch(self, project: Project) -> dict:
        from modules.teach import boxes
        record = boxes.next_sheet(project, size=self.size, read_at=self.read_at,
                                  renderer=lambda *a, **k: None, keep_tiles=True)
        for item in record.get("items") or []:
            item["proposed"] = item["class_name"]
        return record

    def intro(self) -> str:
        from modules.teach import boxes
        done, waiting = boxes.box_progress(Project.load(self.root))
        total = done + waiting
        page, pages = done // self.size + 1, max(1, -(-total // self.size))
        return (f"<b>Page {page} of {pages}</b> · {done} of {total} boxes checked — is the "
                "box around the named thing, and tight? Every tile starts at <b>Correct</b>. "
                "Box off, or in the wrong place: click the picture and adjust it or draw it "
                "anew. <b>Wrong</b> only when there is nothing to box in that frame (it is "
                "kept as a frame with no box). Then press Enter.")

    def tile_controls(self, tile) -> Optional[QWidget]:
        return BoxAnswers(tile)

    def columns(self, project: Project) -> int:
        return 4

    def make_tile(self, project: Project, item: dict, image, max_width: int) -> Tile:
        names = project.class_names()
        return BoxTile(item["n"], item, image, item["video"],
                       names if item["class_name"] in names else [item["class_name"]],
                       max_width=max_width, choices=(ACCEPT, REJECT, NEGATIVE, UNDECIDED),
                       read_at=self.read_at)

    def apply(self, project: Project) -> dict:
        from modules.teach import boxes
        return boxes.apply_verdicts(project, self.record["sheet"],
                                    **box_verdict_args(self.tiles))

    def go_back(self):
        from modules.teach import boxes
        project = Project.load(self.root)
        number = boxes.last_answered_sheet(project)
        if not number:
            QMessageBox.information(self, "Nothing to go back to",
                                    "No batch has been saved yet.")
            return
        answers = boxes.reopen_sheet(project, number).get("answers") or {}
        record = boxes.sheet_again(Project.load(self.root), number, read_at=self.read_at)
        for item in record.get("items") or []:
            item["proposed"] = item["class_name"]
        self.load_batch(record)
        self.restore(answers)

    def restore(self, answers: dict):
        """Put a taken-back sheet's answers back on its tiles, to change."""
        for tile in self.tiles:
            answer = answers.get(str(tile.n)) or {}
            if answer.get("fixed"):
                tile.set_fixed(answer["fixed"], tile._frame())
            elif answer.get("verdict"):
                state = {"accepted": ACCEPT, "rejected": REJECT,
                         "negative": NEGATIVE}.get(answer["verdict"], UNDECIDED)
                tile.set_state(state)

    def update_progress(self, project: Project):
        from modules.teach import boxes
        labels = boxes.store(project)
        self.progress.setText(f"<b>{len(labels.accepted())}</b> boxes accepted, "
                              f"<b>{len(labels.pending())}</b> waiting")


def open_window(root: str, size: int = 24, class_name: Optional[str] = None,
                boxes: bool = False) -> int:
    app = QApplication.instance() or QApplication([])
    window = BoxReviewWindow(root, size) if boxes else ReviewWindow(root, size, class_name)
    window.show()
    return app.exec()
