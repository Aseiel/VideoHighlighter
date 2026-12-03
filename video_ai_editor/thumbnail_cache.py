"""
Async thumbnail extraction with two-tier caching (memory + disk).

Public API:
    cache = ThumbnailCache(video_path)
    cache.thumbnail_ready.connect(my_repaint_slot)
    pixmap = cache.request(time_seconds=12.3, height_px=60)
    # → returns QPixmap immediately if cached, else None
    # → emits thumbnail_ready(time, height, pixmap) when extraction finishes

Times are quantized to 100ms so hover scrubbing doesn't fire a thousand grabs.
Disk cache lives under ./cache/thumbnails/<video_hash>/ and survives restarts.
"""

from __future__ import annotations

import hashlib
import heapq
import itertools
import re
import os
import subprocess
import sys
import threading
import time
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, PriorityQueue

import cv2
from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QImage, QPixmap

try:
    from modules.system.app_paths import ffmpeg_exe
except Exception:  # pragma: no cover - fall back to OpenCV-only extraction
    ffmpeg_exe = None

try:
    from modules.system import repaint_trace
except Exception:  # pragma: no cover - the cache works without the recorder
    repaint_trace = None


# Quantize hover times to 100ms buckets so we don't extract near-duplicate frames
TIME_QUANT_MS = 100

# Lower number = extracted first. On-screen requests must jump ahead of the bulk
# prefetch backlog so the frames you're actually looking at fill in immediately
# instead of waiting behind every off-screen clip. Hover is the sharpest "I want
# this exact frame now" signal, so it even outranks the visible filmstrip.
PRIORITY_HOVER = -10
PRIORITY_VISIBLE = 0
PRIORITY_PREFETCH = 10

# Extraction strategy is chosen by source resolution. A persistent OpenCV
# VideoCapture seek costs ~5-10ms/frame on normal footage; spawning a fresh
# ffmpeg per thumbnail costs ~90-250ms. ffmpeg only wins when the frame is so
# large that a full-res software decode dominates (VR / 4K+), where its
# keyframe-seek + in-decode crop/scale avoids ever handing Python a huge frame.
# Above this longest-edge pixel count we prefer ffmpeg; at or below it, OpenCV.
FFMPEG_MIN_LONG_EDGE = 2600

# How many extractions may run at once across *every* cache in the process.
# There are two caches (the signal timeline's filmstrip and the edit
# timeline's clips), each with its own workers, so the app was running six
# concurrent 8K decodes. Measured on 5760×2880: throughput is 2.7 thumbs/s at
# one worker, 6.4 at three, 6.9 at four and 6.9 at six — it saturates at three
# to four, and the extra two buy nothing while doubling the latency of every
# frame (0.52s → 0.90s) and the memory in flight. A shared ceiling is the only
# way to bound it, because neither cache knows about the other.
MAX_CONCURRENT_EXTRACTIONS = 4


class _ExtractionGate:
    """The process-wide ceiling on extractions, handed out most urgent first.

    A plain semaphore gave a slot to whichever worker asked first, and every
    cache in the process asks: each open viewer has two caches with three
    workers each. With seven viewers opened from a report, the filmstrip on
    screen got roughly a seventh of the decoding while hidden tabs worked
    through their prefetch, and a long film's strip took minutes to fill.
    Waiters are ordered by the priority their cache queued the frame with
    (hover, then on screen, then prefetch), with a sequence number keeping
    equals in arrival order: the decoder's _Turnstile with n turns, not one.
    """

    def __init__(self, slots: int):
        self._condition = threading.Condition()
        self._free = slots
        self._waiting: list = []
        self._sequence = itertools.count()

    def acquire(self, priority: int) -> None:
        with self._condition:
            ticket = (priority, next(self._sequence))
            heapq.heappush(self._waiting, ticket)
            while self._free <= 0 or self._waiting[0] != ticket:
                self._condition.wait()
            heapq.heappop(self._waiting)
            self._free -= 1
            if self._free > 0 and self._waiting:
                self._condition.notify_all()     # the next in line may go too

    def release(self) -> None:
        with self._condition:
            self._free += 1
            self._condition.notify_all()

    @contextmanager
    def slot(self, priority: int):
        self.acquire(priority)
        try:
            yield
        finally:
            self.release()


_extraction_gate = _ExtractionGate(MAX_CONCURRENT_EXTRACTIONS)

# Every live cache, so a viewer's tab can stop the caches of its video without
# knowing where in the viewer they live (see set_video_paused).
_live_caches: "weakref.WeakSet[ThumbnailCache]" = weakref.WeakSet()


def _same_file(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def set_video_paused(video_path: str, paused: bool) -> int:
    """Pause or resume every thumbnail cache of one video; returns how many.

    A hidden viewer tab kept extracting: its player was paused, its workers
    were not, and they took slots from the tab in front. Paused, a cache drops
    what it had queued and queues nothing new. Resumed, the next repaint asks
    again for what is actually on screen; frames already decoded are on disk.
    """
    n = 0
    for cache in list(_live_caches):
        if _same_file(cache.video_path, video_path):
            cache.set_paused(paused)
            n += 1
    return n

# Try the CPU before the GPU for thumbnails. `-skip_frame nokey` means exactly
# one intra frame is ever decoded, which a CPU does about as fast as a GPU can
# be set up for it, so the hardware path's per-process device creation is paid
# for nothing — and paid six times over, against the player's own decoder on
# the same GPU. Named rather than inlined so the claim stays measurable.
PREFER_SOFTWARE_DECODE = True


# A filmstrip slot stands for a stretch of video, so any frame inside the
# stretch pictures it. The nearest keyframe costs a seek and one decode; the
# exact frame costs every frame from that keyframe on. Measured on a 1080p
# film with a keyframe every 8 s: 130-145 ms a thumbnail exact, 16-17 ms from
# the keyframe. So a request may carry a tolerance, and one that does is
# answered from the keyframe when the keyframe is that close.
#
# Not worth asking when the tolerance is a small share of the distance between
# keyframes: the answer is nearly always "too far", and asking costs a decode.
NEAR_MIN_SHARE_OF_GAP = 0.15
_NEAR_FILE = re.compile(r"^(\d+)_(\d+)(_[a-z_]+?)?_k(\d+)\.jpg$")


def _memory_mb() -> float:
    """Resident size of this process, or 0.0 when it cannot be read.

    Recorded with each traced extraction so a death by exhaustion leaves a
    rising number behind it rather than nothing at all.
    """
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return 0.0


class ThumbnailCache(QObject):
    """
    Per-video thumbnail cache. Create one instance per video.

    Signals:
        thumbnail_ready(time_seconds: float, height_px: int, pixmap: QPixmap)
            Emitted on the main thread after an async extraction finishes.
            Connect this to your clip item's update() or scene.invalidate().
    """

    # Internal: worker → main thread, carries a QImage (thread-safe). The crop
    # travels with the frame rather than being read from the cache on arrival,
    # because the flag can be toggled while an extraction is in flight and the
    # frame belongs to the mode it was decoded for.
    _image_ready = Signal(int, int, bool, QImage)  # time_ms, height_px, vr, image
    # The same, for a frame taken from the nearest keyframe (see request).
    _near_ready = Signal(int, int, bool, QImage)
    # Public: main thread, carries the final QPixmap
    thumbnail_ready = Signal(float, int, QPixmap)

    # Taking work unless a hidden viewer tab says otherwise (set_paused).
    _paused = False

    def __init__(
        self,
        video_path: str,
        cache_dir: str = "./cache/thumbnails",
        mem_limit: int = 300,
        vr_mode: bool = False,
        n_workers: int = 3,
    ):
        super().__init__()
        self.video_path = str(video_path)
        self.mem_limit = mem_limit
        self._vr_mode = vr_mode

        # Hash includes mtime + size so editing the source file invalidates cache
        self.video_hash = self._compute_video_hash()
        self.disk_dir = Path(cache_dir) / self.video_hash
        self.disk_dir.mkdir(parents=True, exist_ok=True)

        # In-memory LRU cache: (time_ms, height_px, vr_mode) → QPixmap.
        # The crop is part of the key so switching it is a lookup somewhere
        # else rather than a reason to throw everything away — see set_vr_mode.
        self._mem: "OrderedDict[tuple, QPixmap]" = OrderedDict()

        # Request bookkeeping.
        #   _queue    : PriorityQueue of (priority, seq, key). Lowest priority
        #               number pops first; seq is a monotonic tiebreaker so
        #               same-priority requests stay FIFO and keys never get
        #               compared.
        #   _pending  : key → best (lowest) priority currently sitting in the
        #               queue. Lets an on-screen request promote a key that was
        #               already queued at prefetch priority.
        #   _active   : keys a worker is extracting right now, so a repeat
        #               request doesn't queue duplicate work mid-flight.
        #   _within   : key → how far off (s) the frame may be, for a key in
        #               the queue; the strictest of the requests that asked.
        self._queue: "PriorityQueue[tuple]" = PriorityQueue()
        self._pending: dict = {}
        self._within: dict = {}
        # Thumbnails taken from the nearest keyframe rather than the exact
        # frame: key → how far (s) that keyframe is from the key's moment. On
        # disk they carry the distance in their name, so a later, stricter
        # request can tell whether one will do. _mem_near marks which keys in
        # memory currently hold such a frame.
        self._near: dict = self._read_near_from_disk()
        self._mem_near: set = set()
        self._keyframe_gap = 0.0     # the longest distance to a keyframe seen
        self._active: set = set()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._stopped = False
        self._paused = False         # see set_paused / set_video_paused
        # (hwaccel, message) pairs already reported, so a decoder that fails on
        # every frame is explained once rather than a thousand times.
        self._reported_failures: set = set()

        # Worker → main thread marshaling. QueuedConnection is implicit
        # for cross-thread signal emissions, so the slot runs on the main thread.
        self._image_ready.connect(self._on_image_ready, Qt.QueuedConnection)
        self._near_ready.connect(self._on_near_ready, Qt.QueuedConnection)

        self._ffmpeg = ffmpeg_exe() if ffmpeg_exe is not None else None
        # Ordered hardware-decode candidates for the ffmpeg (VR/high-res) path.
        # These are GPU-agnostic OS decode APIs, so on an Intel box d3d11va/dxva2
        # drive the Intel iGPU (no QSV/CUDA needed — "auto"/cuda proved unreliable
        # here: cuda can't load nvcuda.dll, auto silently ran software). The first
        # one that actually produces a frame gets pinned; an empty list means
        # software decode (still fast thanks to -skip_frame nokey).
        self._hwaccels = self._default_hwaccels()

        # Probe the source size once and pick the extraction strategy. Persistent
        # OpenCV is the fast path for normal footage; ffmpeg keyframe-seek is kept
        # for VR / very-high-res where a full-frame decode would be the bottleneck.
        self._src_w, self._src_h, self._src_duration = self._probe_src_size()
        self._prefer_ffmpeg = self._compute_prefer_ffmpeg()
        self._gaps = 0

        # A decoder that stays open, shared with any other cache on the same
        # video. Acquired on first need rather than here: whether it is worth a
        # child process depends on _prefer_ffmpeg, and that can turn on later —
        # a modest side-by-side video sits below the resolution threshold until
        # the VR crop is switched on, and would otherwise never get one.
        self._decoder = None

        # Multiple workers: each ffmpeg extraction is independent (its own fast
        # seek), so high-res VR filmstrips fill in parallel instead of crawling
        # through one thread.
        self._workers = []
        for i in range(max(1, n_workers)):
            t = threading.Thread(
                target=self._worker_loop, daemon=True,
                name=f"ThumbnailWorker-{i}",
            )
            t.start()
            self._workers.append(t)
        _live_caches.add(self)

    # ── Public API ────────────────────────────────────────────────────────

    def set_paused(self, paused: bool) -> None:
        """Stop or restart taking work. Paused drops everything queued: what
        was wanted while the viewer was in front is not what it will show when
        it comes back, and the repaint then re-requests the right frames."""
        self._paused = bool(paused)
        if not self._paused:
            return
        with self._lock:
            self._pending.clear()
            self._within.clear()
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                break

    def request(self, time_seconds: float, height_px: int,
                priority: int = PRIORITY_VISIBLE,
                tolerance: float = 0.0) -> QPixmap | None:
        """
        Return a cached pixmap or None.

        If None is returned, an async extraction has been queued and
        `thumbnail_ready` will fire when it's ready.

        `priority` controls queue ordering: PRIORITY_HOVER (the frame under the
        mouse) beats PRIORITY_VISIBLE (the default, on-screen filmstrip), which
        beats PRIORITY_PREFETCH (bulk look-ahead). A higher-priority request for
        a key already sitting in the queue promotes it to the front.

        `tolerance` is how many seconds off the frame may be. Zero (the
        default) is the exact frame. A filmstrip passes half its slot's
        duration, which lets the slot be answered from a keyframe inside it -
        about eight times cheaper than the exact frame on ordinary footage.
        """
        key = self._make_key(time_seconds, height_px)
        near = self._near.get(key)
        near_will_do = near is not None and near <= tolerance

        # 1. Memory hit
        if key in self._mem and (key not in self._mem_near or near_will_do):
            self._mem.move_to_end(key)
            return self._mem[key]

        # 2. Disk hit → load to memory, return
        disk_path = self._disk_path(key)
        if disk_path.exists():
            pix = QPixmap(str(disk_path))
            if not pix.isNull():
                self._mem_near.discard(key)
                self._add_to_mem(key, pix)
                return pix
        if near_will_do:
            pix = QPixmap(str(self._near_path(key, near)))
            if not pix.isNull():
                self._add_to_mem(key, pix)
                self._mem_near.add(key)
                return pix

        # 3. Miss → queue extraction (or promote an already-queued one), unless
        # the viewer is hidden: its repaint will ask again when it is in front.
        if self._paused:
            return self._mem.get(key)
        with self._lock:
            if key in self._active:
                return self._mem.get(key)  # a worker is already extracting it
            existing = self._pending.get(key)
            self._within[key] = (tolerance if existing is None
                                 else min(self._within.get(key, tolerance), tolerance))
            if existing is None or priority < existing:
                self._pending[key] = priority
                self._queue.put((priority, next(self._seq), key))
        # A keyframe frame that is not close enough for this request still
        # beats an empty slot while the exact one decodes.
        return self._mem.get(key)

    def frame_aspect(self) -> float | None:
        """Aspect ratio of the pixmaps this cache hands out, or None if unknown.

        The VR crop changes it — a side-by-side frame is 2:1, one eye of it is
        square — and everything that lays thumbnails out in slots needs the
        shape of what will actually arrive, or it sizes the slot for a picture
        that never comes and letterboxes or crops the one that does.
        """
        if self._src_w <= 0 or self._src_h <= 0:
            return None
        width = self._src_w / 2 if self._vr_mode else self._src_w
        return width / self._src_h

    def set_vr_mode(self, enabled: bool):
        """Enable/disable the VR half-frame crop.

        Nothing is thrown away. Both crops are cached side by side — the key
        and the file name carry the mode — so flipping the checkbox is a lookup
        against a different set of keys, and flipping it back finds the frames
        that were already there. It used to clear memory and delete every
        thumbnail on disk, which made each toggle re-extract the whole visible
        strip, and on VR footage that is exactly where the cost is.

        In-flight extractions are left alone for the same reason: each carries
        the crop it was queued for, so the work still lands somewhere useful.
        """
        if self._vr_mode == enabled:
            return
        self._vr_mode = enabled
        # VR footage is high-res side-by-side, so it flips us onto the ffmpeg
        # keyframe path (which also does the left-eye crop inside the decode).
        self._prefer_ffmpeg = self._compute_prefer_ffmpeg()

    def stop(self):
        """Stop the worker threads. Call on app shutdown."""
        self._stopped = True
        _live_caches.discard(self)
        reader, self._reader = getattr(self, "_reader", None), None
        if reader is not None:
            # On its own thread: closing waits for a frame in flight, and
            # shutdown should not.
            threading.Thread(target=reader.close, daemon=True,
                             name="FrameReaderClose").start()
        if self._decoder is not None:
            self._decoder = None
            try:
                from . import thumbnail_decoder
                # Shared per video: the child only stops once the other
                # timeline's cache has let go of it too.
                thumbnail_decoder.release(self.video_path)
            except Exception:
                pass

    # ── Internals ─────────────────────────────────────────────────────────

    def _make_key(self, time_seconds: float, height_px: int) -> tuple:
        time_ms = int(time_seconds * 1000)
        time_ms = (time_ms // TIME_QUANT_MS) * TIME_QUANT_MS
        return (time_ms, int(height_px), bool(self._vr_mode))

    def _disk_path(self, key: tuple) -> Path:
        # The suffix keeps the two crops apart on disk. Full-frame thumbs keep
        # the name they always had, so an existing cache stays usable.
        time_ms, height, vr = key
        suffix = "_left" if vr else ""
        return self.disk_dir / f"{time_ms}_{height}{suffix}.jpg"

    def peek_nearest(self, time_seconds: float, max_delta: float = 1.5):
        """The closest frame already in memory, at any height, or None.

        Never decodes and never queues: this is only ever a stand-in to put on
        screen *now*, while the frame actually wanted is extracted.

        It exists because the cache key is (time, height) and the same moment
        is routinely already decoded at a different size — the filmstrips ask
        for ~54px thumbs all along a clip, the hover popup asks for 180px, and
        those never share a key. So the frame a hover wants has usually been
        read off disk seconds ago at another size, and showing it upscaled beats
        showing the word "loading".

        Ranked by distance in time first and height second, so an exact-moment
        frame at the wrong size always beats a nearby moment at the right one:
        soft is a much smaller lie than showing a different part of the video.
        """
        target_ms = int(time_seconds * 1000)
        window_ms = int(max_delta * 1000)
        best = None
        best_rank = None
        # A snapshot, matching how request() reads _mem: the dict is only
        # mutated from the GUI thread, and a stale entry here would at worst
        # cost one stand-in.
        for (t_ms, height, vr), pix in list(self._mem.items()):
            if vr != self._vr_mode:
                continue        # the other crop is a different picture, not a size
            delta = abs(t_ms - target_ms)
            if delta > window_ms:
                continue
            rank = (delta, -int(height))
            if best_rank is None or rank < best_rank:
                best_rank, best = rank, pix
        return best

    def _add_to_mem(self, key: tuple, pixmap: QPixmap):
        self._mem[key] = pixmap
        self._mem.move_to_end(key)
        while len(self._mem) > self.mem_limit:
            gone, _ = self._mem.popitem(last=False)
            self._mem_near.discard(gone)

    def _compute_video_hash(self) -> str:
        try:
            st = os.stat(self.video_path)
            sig = f"{self.video_path}|{st.st_size}|{int(st.st_mtime)}"
        except OSError:
            sig = self.video_path
        return hashlib.md5(sig.encode("utf-8")).hexdigest()[:16]

    def _probe_src_size(self) -> tuple:
        """Read source width/height/duration cheaply (metadata, no decode).

        The duration matters as much as the size: a timeline is as long as the
        analysis cache says, which is not always to the frame what the file
        says, and a request past the last keyframe produces no packets and no
        frame — the expensive way to learn nothing.
        """
        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                return (0, 0, 0.0)
            try:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            finally:
                cap.release()
            duration = frames / fps if fps > 0 and frames > 0 else 0.0
            return (w, h, duration)
        except Exception:
            return (0, 0, 0.0)

    def _default_hwaccels(self) -> list:
        """Ordered hardware-decode APIs to try for this platform (best first).

        All of these are GPU-vendor-agnostic OS decode paths, so they work on
        Intel/AMD/NVIDIA alike — the point is to use *a* GPU, not a vendor SDK.
        """
        if not self._ffmpeg:
            return []
        if sys.platform.startswith("win"):
            return ["d3d11va", "dxva2"]
        if sys.platform.startswith("linux"):
            return ["vaapi"]
        if sys.platform == "darwin":
            return ["videotoolbox"]
        return []

    def _compute_prefer_ffmpeg(self) -> bool:
        """True when ffmpeg keyframe extraction should win over OpenCV.

        Only worthwhile for VR (needs the in-decode crop) or footage so large a
        full-frame software decode dominates. Everything else — and the case
        where we couldn't probe the size — goes to the much faster persistent
        OpenCV path. If ffmpeg isn't available we always use OpenCV.
        """
        if self._ffmpeg is None:
            return False
        if self._vr_mode:
            return True
        long_edge = max(self._src_w, self._src_h)
        return long_edge >= FFMPEG_MIN_LONG_EDGE

    def _worker_loop(self):
        """Background thread: pull one key at a time and extract it.

        Each worker keeps its own persistent OpenCV VideoCapture (created lazily,
        never shared between threads) so the fast path is a cheap seek+read
        instead of reopening the file — or, on VR/high-res, an independent ffmpeg
        keyframe seek. Either way workers run fully in parallel.
        """
        cap = None
        try:
            while not self._stopped:
                try:
                    priority, _seq, key = self._queue.get(timeout=0.5)
                except Empty:
                    continue
                if self._stopped:
                    break
                if self._paused:
                    with self._lock:
                        self._pending.pop(key, None)
                        self._within.pop(key, None)
                    continue

                # Claim the key, skipping stale entries. A key is stale if it's
                # already been extracted (gone from _pending) or a higher-priority
                # duplicate was queued after this one (pending priority now beats
                # ours) — in that case the better entry will do the work.
                with self._lock:
                    cur = self._pending.get(key)
                    if cur is None or cur < priority:
                        continue
                    del self._pending[key]
                    within = self._within.pop(key, 0.0)
                    self._active.add(key)

                try:
                    cap = self._extract_one(key, cap, priority, within)
                except Exception as e:
                    # A log line that cannot be printed (a console without
                    # UTF-8) must not kill the worker: with all three gone, the
                    # cache never fills again and the strip waits forever.
                    try:
                        print(f"⚠️ ThumbnailCache extract failed: {e}")
                    except Exception:  # noqa: BLE001
                        pass
                finally:
                    with self._lock:
                        self._active.discard(key)
        finally:
            if cap is not None:
                cap.release()

    def _extract_one(self, key, cap=None, priority: int = PRIORITY_VISIBLE,
                     within: float = 0.0):
        """Extract, persist, and emit a single thumbnail.

        Strategy is chosen by source resolution (see _compute_prefer_ffmpeg):
          - normal footage → persistent OpenCV seek+read (~5-10ms), the fast
            path; `cap` is the worker's reusable VideoCapture and is returned so
            it can be reused for the next frame.
          - VR / very-high-res → ffmpeg keyframe seek with in-decode crop/scale,
            so a huge frame never reaches Python.
        The other path is used as a fallback if the preferred one produces
        nothing. Returns the (possibly newly-opened) OpenCV capture, or `cap`
        unchanged.
        """
        time_ms, height, vr = key
        out_path = self._disk_path(key)

        # Only the expensive path is recorded, which is the same test that
        # selects it: VR and very-high-res sources. Ordinary footage would bury
        # the trace in thousands of uninteresting lines, and it is not where
        # the crash with no traceback happens — a filmstrip loading 8K
        # side-by-side is. A `thumb.begin` with no `thumb.end` after it says
        # the process died inside this extraction, and names the frame and the
        # decoder it was using when it did.
        traced = self._prefer_ffmpeg and repaint_trace is not None
        if traced:
            repaint_trace.note("thumb.begin", t_ms=time_ms, h=height, vr=vr,
                               src=f"{self._src_w}x{self._src_h}",
                               hw=(self._hwaccels[0] if self._hwaccels else "sw"),
                               worker=threading.current_thread().name,
                               rss_mb=_memory_mb())
        started = time.monotonic()
        # The process-wide ceiling, most urgent first. Taken around the decode
        # only, so a worker waiting for a slot is not holding one.
        with _extraction_gate.slot(priority):
            try:
                cap = self._extract_one_frame(key, out_path, cap, priority, within)
            finally:
                if traced:
                    repaint_trace.note(
                        "thumb.end", t_ms=time_ms, h=height,
                        ms=round((time.monotonic() - started) * 1000, 1))
        return cap

    def _extract_one_frame(self, key, out_path: Path, cap=None,
                           priority: int = PRIORITY_VISIBLE, within: float = 0.0):
        """The decode itself; see _extract_one for the strategy it implements."""
        time_ms, height, vr = key

        frame = None
        if self._prefer_ffmpeg:
            # The persistent decoder first: it keeps the file open and the GPU
            # device created between frames, which is where the cost of a
            # thumbnail actually lives. Falls through to spawning ffmpeg when
            # it is unavailable or its child has just died.
            if self._extract_via_decoder(time_ms, height, out_path, vr, priority):
                frame = cv2.imread(str(out_path))
            if frame is None and self._extract_via_ffmpeg(time_ms, height, out_path, vr):
                frame = cv2.imread(str(out_path))
            if frame is None:
                # Deliberately no OpenCV fallback on this path. It decodes the
                # *whole* frame in-process — 47 MB at 5760×2880, more at 8K —
                # and every worker doing it at once is both the slowest and the
                # heaviest thing this module can do: measured at 12–17 seconds
                # per thumbnail when the ffmpeg grab was failing. A slot that
                # stays a placeholder costs the viewer one missing thumbnail;
                # this costs them the strip, and possibly the process.
                self._report_extraction_gap(time_ms, height)
        else:
            near = self._extract_near_keyframe(key, within, priority)
            if near is not None:
                h, w = near.shape[:2]
                rgb = cv2.cvtColor(near, cv2.COLOR_BGR2RGB)
                qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
                self._near_ready.emit(time_ms, height, vr, qimg)
                return cap
            frame, cap = self._extract_via_opencv(time_ms, height, cap, vr,
                                                  priority=priority)
            if frame is not None:
                self._write_disk(out_path, frame)
            elif self._extract_via_ffmpeg(time_ms, height, out_path, vr):
                frame = cv2.imread(str(out_path))

        if frame is None:
            return cap

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
        self._image_ready.emit(time_ms, height, vr, qimg)
        return cap

    def _write_disk(self, out_path: Path, frame):
        if frame is None:
            return
        try:
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        except Exception as e:
            print(f"⚠️ ThumbnailCache disk write failed: {e}")

    def _frame_reader(self):
        """The reader exact frames come from, opened on first need."""
        reader = getattr(self, "_reader", None)
        if reader is None:
            from .frame_reader import FrameReader
            reader = self._reader = FrameReader(self.video_path, opencv=cv2)
        return reader

    def _read_near_from_disk(self) -> dict:
        """Keyframe thumbnails left by earlier sessions: key → distance (s)."""
        found = {}
        try:
            names = os.listdir(self.disk_dir)
        except OSError:
            return found
        for name in names:
            m = _NEAR_FILE.match(name)
            if not m:
                continue
            suffix = m.group(3) or ""
            region = self._region_of_suffix(suffix)
            found[(int(m.group(1)), int(m.group(2)), region)] = int(m.group(4)) / 1000.0
        return found

    @staticmethod
    def _region_of_suffix(suffix: str):
        """The view a thumbnail file's suffix names; _disk_path's inverse."""
        return bool(suffix)

    def _near_path(self, key: tuple, distance: float) -> Path:
        exact = self._disk_path(key)
        return exact.with_name(f"{exact.stem}_k{int(round(distance * 1000))}.jpg")

    def _extract_near_keyframe(self, key, within: float, priority: int):
        """The keyframe before this key's moment as a BGR frame, if it lies
        within `within` seconds of it; else None and the caller decodes the
        exact frame. Filed on disk under its own name, never the exact one's."""
        if within <= 0 or within < NEAR_MIN_SHARE_OF_GAP * self._keyframe_gap:
            return None
        decoder = self._ensure_decoder(always=True)
        if decoder is None:
            return None
        time_ms, height, vr = key
        scratch = self.disk_dir / f".near_{threading.get_ident()}.jpg"
        try:
            written, offset_ms = decoder.extract_near(
                self._seekable_seconds(time_ms) * 1000.0, height, vr, scratch,
                within * 1000.0, priority=priority)
        except Exception as e:      # an older decoder, or one that just died
            print(f"⚠️ ThumbnailCache: keyframe thumbnails unavailable ({e})")
            return None
        if offset_ms is not None:
            self._keyframe_gap = max(self._keyframe_gap, offset_ms / 1000.0)
        if not written:
            return None
        frame = cv2.imread(str(scratch))
        if frame is None:
            return None
        distance = (offset_ms or 0.0) / 1000.0
        try:
            os.replace(scratch, self._near_path(key, distance))
        except OSError:
            pass                    # shown this session, decoded again the next
        self._near[key] = distance
        return frame

    def _ensure_decoder(self, always: bool = False):
        """The persistent decoder for this video, started on first need."""
        # `always`: ordinary footage wants it too, for filmstrip slots a
        # keyframe can answer (see _extract_near_keyframe).
        if self._decoder is not None or not (self._prefer_ffmpeg or always):
            return self._decoder
        with self._lock:
            if self._decoder is None:
                try:
                    from . import thumbnail_decoder
                    self._decoder = thumbnail_decoder.acquire(self.video_path)
                except Exception as e:      # pragma: no cover - defensive
                    print(f"⚠️ No persistent thumbnail decoder: {e}")
        return self._decoder

    def _extract_via_decoder(self, time_ms: int, height: int, out_path: Path,
                             vr: bool, priority: int = PRIORITY_VISIBLE) -> bool:
        """Ask the persistent decoder for one frame. False → use ffmpeg."""
        decoder = self._ensure_decoder()
        if decoder is None:
            return False
        # The priority the request was queued with decides its turn at the
        # decoder too, or a hover waits behind every filmstrip slot ahead of it.
        return decoder.extract(self._seekable_seconds(time_ms) * 1000.0,
                               height, vr, out_path, priority=priority)

    def _extract_via_ffmpeg(self, time_ms: int, height: int, out_path: Path,
                            vr: bool) -> bool:
        """Decode one keyframe with ffmpeg, scaled (and VR-cropped) to `height`.

        Three things keep this fast enough for 8K VR (~0.4s vs ~4-5s naively):
          - `-ss` before `-i` seeks the demuxer to the nearest keyframe;
          - `-noaccurate_seek` stops ffmpeg decoding the rest of the GOP just to
            land on the exact timestamp — a filmstrip thumb doesn't need it;
          - `-skip_frame nokey` makes the decoder decode *only* keyframes, so we
            pay for one 8K intra frame instead of a whole run of them.
        The crop/scale run inside the decode filter, so a full 8K frame is never
        handed back to Python. The thumb snaps to the nearest keyframe, which is
        imperceptible at 60px.
        """
        if not self._ffmpeg:
            return False

        seconds = self._seekable_seconds(time_ms)
        if vr:
            # Crop the left eye first, then scale — half the pixels to scale.
            vf = f"crop=iw/2:ih:0:0,scale=-2:{height}"
        else:
            vf = f"scale=-2:{height}"

        # Software first, hardware as the fallback — the reverse of what this
        # used to do. Measured on 5760×2880 across six workers, software ran
        # 8.5 thumbs/s against 6.9 for d3d11va: the hardware attempt is not
        # merely not faster, it costs a D3D11 device *per process*, six of them
        # competing with the player's own decoder for the same GPU. That is
        # where "Failed setup for format d3d11: hwaccel initialisation returned
        # error" comes from on every seek. Hardware stays in the list for a
        # source software cannot handle.
        hardware = list(self._hwaccels)
        attempts = ([None] + hardware if PREFER_SOFTWARE_DECODE
                    else hardware + [None])
        for hw in attempts:
            cmd = [self._ffmpeg, "-nostdin", "-v", "error"]
            if hw:
                cmd += ["-hwaccel", hw]
            cmd += [
                "-ss", f"{seconds:.3f}",
                "-noaccurate_seek",
                "-skip_frame", "nokey",
                "-i", self.video_path,
                "-frames:v", "1",
                "-vf", vf,
                "-q:v", "5",
                "-y", str(out_path),
            ]
            ok, error = self._run_ffmpeg(cmd)
            if ok and out_path.exists():
                # Pin the winner so later frames skip what failed here: [] when
                # software worked (the normal case now), [hw] when it took
                # hardware to get a frame at all.
                self._hwaccels = [hw] if hw else []
                return True
            self._report_ffmpeg_failure(hw, error)

        # Nothing produced a frame (bad seek / unreadable). Leave the candidate
        # list untouched and let the caller's OpenCV fallback try.
        return False

    def _seekable_seconds(self, time_ms: int) -> float:
        """The requested moment, pulled back inside the file if it sits past it.

        The last slot of a filmstrip is at the end of the *timeline*, whose
        length comes from the analysis cache; when that runs even slightly long
        the seek lands past the final keyframe and ffmpeg returns nothing. The
        nearest real frame is a far better answer than an empty slot, and it
        costs nothing to ask for.
        """
        seconds = max(0.0, time_ms / 1000.0)
        if self._src_duration > 0:
            seconds = min(seconds, max(0.0, self._src_duration - 0.5))
        return seconds

    def _report_extraction_gap(self, time_ms: int, height: int):
        """A frame this source could not produce. Said once, then counted."""
        self._gaps += 1
        if self._gaps == 1:
            print(f"⚠️ No thumbnail at {time_ms / 1000:.1f}s "
                  f"({self._src_w}x{self._src_h}) — leaving the slot empty "
                  f"rather than decoding the whole frame")
        if repaint_trace is not None:
            repaint_trace.note("thumb.gap", t_ms=time_ms, h=height,
                               total=self._gaps)

    def _report_ffmpeg_failure(self, hw, error: str):
        """Say why an extraction failed — once per distinct reason.

        These used to go to DEVNULL, which is how a filmstrip could spend its
        time failing over from a decoder that never works on this machine
        without anyone being able to tell. Once per message, because the same
        failure repeats for every frame and a line each would bury everything
        else in the log.
        """
        message = (error or "").strip().splitlines()
        message = message[-1] if message else "no output"
        key = (hw, message)
        with self._lock:
            if key in self._reported_failures:
                return
            self._reported_failures.add(key)
        via = hw or "software"
        print(f"⚠️ Thumbnail decode via {via} failed: {message}")
        if repaint_trace is not None:
            repaint_trace.note("thumb.decoder_failed", via=via, error=message)

    def _run_ffmpeg(self, cmd: list) -> tuple:
        """Run one extraction. → (succeeded, stderr text)."""
        creationflags = 0
        if sys.platform.startswith("win"):
            # Keep console windows from flashing for every extraction.
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            r = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=30,
                creationflags=creationflags,
            )
            error = (r.stderr or b"").decode("utf-8", "replace")
            return (r.returncode == 0, error)
        except Exception as e:
            return (False, f"{type(e).__name__}: {e}")

    def _extract_via_opencv(self, time_ms: int, height: int, cap=None,
                            vr: bool = False,
                            priority: int = PRIORITY_VISIBLE):
        """Full-frame decode + resize: the exact frame at `time_ms`.

        The frame comes from the cache's one FrameReader, which reads on from
        the frame before when that is cheaper than seeking - what makes a
        zoomed-in filmstrip, whose slots are a second or two apart, cost a
        fraction of a seek per slot. `cap` is no longer used and is handed
        back as it came; it stays in the signature for its callers.
        Returns (frame_or_None, cap).
        """
        frame = self._frame_reader().frame_at(time_ms, priority)
        if frame is None:
            return None, cap

        h, w = frame.shape[:2]
        if vr:
            frame = frame[:, : w // 2]
            w = w // 2
        if h != height:
            new_w = max(1, int(round(w * height / h)))
            frame = cv2.resize(frame, (new_w, height), interpolation=cv2.INTER_AREA)
        return frame, cap

    def prefetch_range(self, start_time: float, end_time: float,
                    height_px: int, n_slots: int, exact: bool = False):
        """
        Queue up all thumbs for a clip's filmstrip in one go.
        Match the slot calculation in filmstrip_painter so we request
        exactly the frames paint() will ask for.
        """
        duration = max(1e-6, end_time - start_time)
        for i in range(n_slots):
            t = start_time + (i + 0.5) / n_slots * duration
            # Bulk look-ahead: queue behind anything on screen. When one of
            # these clips scrolls into view its paint() re-requests at
            # PRIORITY_VISIBLE and promotes the frame to the front.
            # A strip's slot may be answered from a keyframe inside it, as
            # paint() allows; `exact` is for frames that will be shown as the
            # moment itself - the hover preview's.
            self.request(t, height_px, priority=PRIORITY_PREFETCH,
                         tolerance=0.0 if exact else duration / n_slots / 2)

    @Slot(int, int, bool, QImage)
    def _on_near_ready(self, time_ms: int, height: int, vr: bool, qimg: QImage):
        """A keyframe frame arrived. Runs on the main thread."""
        self._on_image_ready(time_ms, height, vr, qimg)
        if (time_ms, height, vr) in self._mem:
            self._mem_near.add((time_ms, height, vr))

    @Slot(int, int, bool, QImage)
    def _on_image_ready(self, time_ms: int, height: int, vr: bool, qimg: QImage):
        """Runs on the main thread."""
        pix = QPixmap.fromImage(qimg)
        if pix.isNull():
            return
        key = (time_ms, height, vr)
        self._mem_near.discard(key)
        self._add_to_mem(key, pix)
        self.thumbnail_ready.emit(time_ms / 1000.0, height, pix)