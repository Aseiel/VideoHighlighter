"""The object detector run live on OBS's program output, on the device the
placement planner chose.

One thread, its own obs-websocket connection: ask OBS for a screenshot (scaled
down by OBS on the GPU to the detector's input width, so only a small JPEG
reaches this process — ``npu_obs.sources.ObsScreenshotSource``), detect, hand
``(wall, seen, ms)`` to a callback, sleep to the next slot. Where the detector
runs is decided before it starts (:mod:`modules.capture.placement`) and passed
in as ``device``; the detector is built with **no fallback**, so if that device
will not compile it the runner stops and says so instead of quietly landing on
the processor next to the game.

Callbacks run on the runner's thread; the window forwards them through Qt
signals. No Qt here.
"""
from __future__ import annotations

import glob
import os
import threading
import time
from typing import Callable, Optional

from modules.capture import placement as pl

SampleFn = Callable[[float, dict, float], None]     # wall, label -> conf, detect ms
TextFn = Callable[[str], None]
BLACK_LEVEL = 16          # brightest pixel at or under this: the frame is empty


def installed_sizes() -> list[str]:
    """Stock YOLOX sizes under models/yolox/, smallest first."""
    from modules.vision.detection_backend import DEFAULT_MODEL_DIR
    order = {s: i for i, s in enumerate(("nano", "tiny", "s", "m", "l", "x"))}
    sizes = [os.path.basename(p)[len("yolox_"):-len(".xml")]
             for p in glob.glob(os.path.join(DEFAULT_MODEL_DIR, "yolox_*.xml"))]
    return sorted(sizes, key=lambda s: order.get(s, 99))


def build_detector(size: str, device: str, score: float = 0.35):
    """The stock YOLOX of ``size`` on ``device`` and nowhere else."""
    from modules.vision.detection_backend import DEFAULT_MODEL_DIR, load_class_names
    from modules.vision.npu_detector import COCO_LABELS, NpuYoloxDetector
    xml = os.path.join(DEFAULT_MODEL_DIR, f"yolox_{size}.xml")
    if not os.path.exists(xml):
        raise FileNotFoundError(f"yolox_{size} is not installed — "
                                f"python tools/get_yolox_model.py {size}")
    return NpuYoloxDetector(xml, load_class_names(COCO_LABELS), device=device,
                            fallback=(), score_thr=score)


def seen_in(dets) -> dict:
    """label -> best confidence among one frame's detections."""
    seen: dict = {}
    for d in dets:
        seen[d.class_name] = max(seen.get(d.class_name, 0.0), float(d.confidence))
    return seen


class ObjectRunner:
    def __init__(self, host: str, port: int, password: str, *, size: str,
                 device: str, interval: float = 0.25, source: str = "",
                 on_sample: SampleFn, on_status: TextFn, on_error: TextFn,
                 detector_factory: Optional[Callable] = None):
        if device.startswith(pl.REMOTE) and detector_factory is None:
            # Another machine's detector needs that machine's address and token
            # (remote_detector.build_remote_detector); never run it here instead.
            raise ValueError(f"{device}: no route to that machine was given")
        self.args = (host, port, password)
        self.size = size
        self.device = device
        self.interval = max(0.05, float(interval))
        self.source = source
        self.on_sample, self.on_status, self.on_error = on_sample, on_status, on_error
        self._factory = detector_factory or (lambda: build_detector(size, device))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="obs-objects", daemon=True)
        self.detector = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    @property
    def running(self) -> bool:
        return self._thread.is_alive() and not self._stop.is_set()

    def _run(self) -> None:
        from npu_obs.obs_ws import ObsClient
        from npu_obs.sources import ObsScreenshotSource
        try:
            self.on_status(f"Loading yolox_{self.size} on {pl.describe_device(self.device)}…")
            det = self.detector = self._factory()
        except Exception as e:  # noqa: BLE001 - the reason is the message
            self.on_error(f"The detector will not run on {pl.describe_device(self.device)}: {e}")
            return
        try:
            client = ObsClient(*self.args).connect()
        except Exception as e:  # noqa: BLE001
            self.on_error(str(e))
            return
        try:
            src = ObsScreenshotSource(client, self.source, width=max(det.input_size))
            self.on_status(f"yolox_{self.size} on {det.device}, watching "
                           f"{src.source!r} every {self.interval:g}s")
            checked = False
            while not self._stop.is_set():
                tick = time.perf_counter()
                wall = time.time()
                _t, frame = src.read()
                if not checked:
                    checked = True
                    if frame.size and int(frame.max()) <= BLACK_LEVEL:
                        # Seen live: a scene with no sources records black and
                        # the detector finds nothing, which looks like it works.
                        self.on_status(f"OBS's program output ({src.source!r}) is black — "
                                       "add a source to the scene, or nothing will be found")
                d0 = time.perf_counter()
                dets = det.detect(frame)
                ms = (time.perf_counter() - d0) * 1000
                self.on_sample(wall, seen_in(dets), ms)
                self._stop.wait(max(0.0, self.interval - (time.perf_counter() - tick)))
        except Exception as e:  # noqa: BLE001 - OBS closed, scene gone, …
            if not self._stop.is_set():
                self.on_error(f"Object detection stopped: {e}")
        finally:
            client.close()
