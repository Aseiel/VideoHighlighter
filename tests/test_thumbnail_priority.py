"""The filmstrip in front gets the decoding (video_ai_editor/thumbnail_cache.py).

Every viewer has thumbnail caches and every cache in the process shares a few
extraction slots. Two things kept the strip on screen waiting: a slot went to
whichever worker asked first, and a hidden tab's caches kept working through
their backlog after its player had paused. With seven viewers opened from a
report, a long film's strip took minutes to fill.
"""
import os
import sys
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import real_opencv  # noqa: E402

from video_ai_editor import thumbnail_cache as tc  # noqa: E402


def test_the_next_slot_goes_to_the_most_urgent_waiter():
    gate = tc._ExtractionGate(1)
    gate.acquire(0)                                    # the one slot is busy
    order = []

    def wait(priority, name):
        gate.acquire(priority)
        order.append(name)
        gate.release()

    prefetch = threading.Thread(target=wait, args=(tc.PRIORITY_PREFETCH, "prefetch"))
    prefetch.start()
    time.sleep(0.05)                                   # it asks first...
    visible = threading.Thread(target=wait, args=(tc.PRIORITY_VISIBLE, "visible"))
    visible.start()
    time.sleep(0.05)
    gate.release()
    prefetch.join(2)
    visible.join(2)
    assert order == ["visible", "prefetch"]            # ...but the frame on screen goes first


def test_several_slots_run_at_once():
    gate = tc._ExtractionGate(3)
    inside, peak = [0], [0]
    lock, done = threading.Lock(), threading.Event()

    def work():
        with gate.slot(tc.PRIORITY_VISIBLE):
            with lock:
                inside[0] += 1
                peak[0] = max(peak[0], inside[0])
            done.wait(2)
            with lock:
                inside[0] -= 1

    threads = [threading.Thread(target=work) for _ in range(5)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    done.set()
    for t in threads:
        t.join(2)
    assert peak[0] == 3


class _Cache:
    """What set_video_paused touches of a ThumbnailCache."""

    def __init__(self, path):
        self.video_path = path
        self.paused = []

    def set_paused(self, paused):
        self.paused.append(paused)


def test_pausing_a_video_reaches_its_caches_and_no_others():
    a_rel = _Cache("a.mp4")
    a_abs = _Cache(os.path.join(os.getcwd(), "a.mp4"))   # the edit timeline's spelling
    b = _Cache("b.mp4")
    for c in (a_rel, a_abs, b):
        tc._live_caches.add(c)
    try:
        assert tc.set_video_paused(os.path.join(".", "a.mp4"), True) == 2
    finally:
        for c in (a_rel, a_abs, b):
            tc._live_caches.discard(c)
    assert a_rel.paused == [True] and a_abs.paused == [True] and b.paused == []


@pytest.fixture
def clip(tmp_path):
    cv2 = real_opencv()
    if cv2 is None:
        pytest.skip("needs a real OpenCV to build the fixture")
    import numpy as np
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 90))
    if not writer.isOpened():
        pytest.skip("no encoder available for the fixture")
    try:
        for i in range(30):
            writer.write(np.full((90, 160, 3), i * 8, np.uint8))
    finally:
        writer.release()
    return str(path)


def test_a_hidden_cache_drops_its_backlog_and_queues_nothing(clip, tmp_path):
    cache = tc.ThumbnailCache(clip, cache_dir=str(tmp_path / "thumbs"), n_workers=1)
    held = 0
    try:
        # Hold every slot, so the worker parks on the gate and the rest stay queued.
        for _ in range(tc.MAX_CONCURRENT_EXTRACTIONS):
            tc._extraction_gate.acquire(-100)
            held += 1
        for i in range(10):
            cache.request(i * 0.25, 40, priority=tc.PRIORITY_PREFETCH)
        time.sleep(0.1)

        cache.set_paused(True)                         # the tab is left
        assert cache._queue.empty() and not cache._pending
        assert cache.request(2.5, 40) is None
        assert not cache._pending                      # nothing new while hidden

        cache.set_paused(False)                        # in front again
        cache.request(2.5, 40)
        assert cache._pending                          # its repaint asks, and is queued
    finally:
        for _ in range(held):
            tc._extraction_gate.release()
        cache.stop()
