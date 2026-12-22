"""
Shared pytest fixtures + heavy-dependency import shims.

Why shims?
==========
The production code imports heavy ML libraries (torch, opencv, whisper,
openvino) at module-load time. We deliberately want
the test suite to run **without** those installed so a CI job can validate
pure logic (forbidden-range math, clustering, SRT formatting) in seconds rather
than minutes, and so a contributor can run `pytest` after `pip install -r
requirements-dev.txt` (a 5 MB install) instead of `requirements.txt` (1.9 GB).

The shims here replace those heavy deps with `MagicMock` *only if* they are not
already importable. If a contributor has a full dev env installed, the real
libraries are used.

What is NOT shimmed
===================
`yaml` is deliberately NOT shimmed either. It is a ~250 KB parser rather than a
heavy ML library, so it costs nothing to install, and mocking it is actively
wrong: `MagicMock.safe_load()` returns a MagicMock instead of a dict, so
anything driven by a YAML file (the composition rules engine) silently parses
to nothing and its tests assert against an empty rule set that looks valid. It
is in `requirements-dev.txt` for the same reason a real parser always is.

`numpy` is a real dependency of the tests (the pipeline math operates on numpy
arrays) and is installed alongside pytest. `collections`, `os`, `re`, etc. are
stdlib.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Heavy-dependency shims
# ---------------------------------------------------------------------------
# Each of these is imported at module-load time by code we want to exercise.
# Order matters only for submodules: shim the parent first so attribute access
# returns a fresh MagicMock that we can further specialize if needed.

_HEAVY_DEPS = [
    "cv2",
    "torch",
    "torchaudio",
    "torchvision",
    "torch.nn",
    "torch.nn.functional",
    "whisper",
    "openvino",
    "openvino.runtime",
    "tqdm",
    "resemblyzer",
    "librosa",
    "webrtcvad",
    "sklearn",
    "sklearn.cluster",
    "transformers",
    "sentencepiece",
]

for _name in _HEAVY_DEPS:
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()


def real_opencv():
    """The installed OpenCV, or None — for tests that need actual pixels.

    A MagicMock cannot encode a frame or measure one: under the shim above,
    every video a test writes is 1×1 and every comparison of one is vacuous.
    Tests about what real pixels do borrow the real module through this and
    hand the shim straight back, because the rest of the suite is written
    against the shim and must keep getting it.
    """
    shim = sys.modules.pop("cv2", None)
    if shim is not None and not isinstance(shim, MagicMock):
        sys.modules["cv2"] = shim
        return shim
    try:
        import cv2 as real
        return real
    except Exception:
        return None
    finally:
        if shim is not None:
            sys.modules["cv2"] = shim


# ---------------------------------------------------------------------------
# Device selection must not leak between tests
# ---------------------------------------------------------------------------

import os                                        # noqa: E402

import pytest                                    # noqa: E402

# Both are read on *every* device probe, and both are plain environment
# variables that a test can set without monkeypatch noticing — `os.environ[...]`
# inside the code under test, most of all. One test leaving `VH_BACKEND=cpu`
# behind silently steers every probe that runs after it, and the failure lands
# in an unrelated file: exactly what happened when the backend setting was
# added (three routing tests failed in the full run and passed alone).
_DEVICE_VARS = ("VH_BACKEND", "VH_DIRECTML", "VH_DIRECTML_FP16",
                "VH_DIRECTML_DEVICE")


@pytest.fixture(autouse=True, scope="module")
def _free_qt_leftovers_on_the_main_thread():
    """Collect each module's garbage when the module ends, on the main thread.

    Some tests leave Qt objects in reference cycles (a timeline scene with its
    items, a widget, a QObject), which only the garbage collector frees. The
    collector runs in whichever thread happens to allocate when it is due, and
    the teach windows run Python on worker QThreads. When it fired there, it
    deleted those GUI objects off the GUI thread - undefined in Qt - and the
    whole run died with a segfault in a teach test that had nothing to do with
    them, at a point that moved with any change in allocation (a new test file
    elsewhere was enough). Collecting at every module boundary frees them here
    instead; once per module costs seconds, once per test doubled the run.
    """
    yield
    import gc
    gc.collect()


@pytest.fixture(autouse=True)
def _no_device_choice_leaks():
    """Every test starts and ends with the automatic backend."""
    before = {name: os.environ.get(name) for name in _DEVICE_VARS}
    for name in _DEVICE_VARS:
        os.environ.pop(name, None)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        try:
            from modules.system import directml_device
            directml_device.set_mode(None)
        except Exception:
            pass


# The trained action model a run uses is the user's choice, read from the
# environment or else from config.yaml. Tests start from "the newest", whatever
# the checkout's own config.yaml says, and a test that picks one (os.environ,
# through action_siglip.choose_model) does not steer the tests after it.
@pytest.fixture(autouse=True)
def _no_action_model_choice_leaks():
    before = os.environ.get("VH_ACTION_MODEL")
    os.environ["VH_ACTION_MODEL"] = ""
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("VH_ACTION_MODEL", None)
        else:
            os.environ["VH_ACTION_MODEL"] = before


# Whisper on an Intel GPU (modules/audio/whisper_openvino.py) is taken on its
# own when openvino-genai is installed and an Arc is present. On such a
# machine every transcript test would load the real pipeline and download a
# model. Off by default here; the tests of that route turn it back on.
@pytest.fixture(autouse=True)
def _no_whisper_on_the_intel_gpu():
    before = os.environ.get("VH_WHISPER_OPENVINO")
    os.environ["VH_WHISPER_OPENVINO"] = "0"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("VH_WHISPER_OPENVINO", None)
        else:
            os.environ["VH_WHISPER_OPENVINO"] = before


# The UI language is module state, and the Qt hooks that read it stay
# installed once any test installs them. A test that switched to Turkish and
# stopped there ran every later Qt test in Turkish: the teach window's buttons
# were found by their English labels, and failed in the full run only.
@pytest.fixture(autouse=True)
def _no_ui_language_leaks():
    yield
    try:
        from modules.i18n import core
        if core.current_language() != "en":
            core.set_language("en")
    except Exception:
        pass


# --- the real cv2 and openvino, for tests that need pixels and a runtime ----

_REAL_LIBS: dict = {}


def _is_heavy(name: str) -> bool:
    return name == "cv2" or name.split(".")[0] == "openvino"


@pytest.fixture
def real_libs():
    """Borrow the installed cv2 and openvino, then hand the shims back.

    Here rather than in a test file because openvino cannot be imported twice
    in one process: a second copy of this would skip whatever ran after it.
    """
    shims = {k: v for k, v in sys.modules.items() if _is_heavy(k)}
    for k, v in shims.items():
        if isinstance(v, MagicMock):
            del sys.modules[k]
    if _REAL_LIBS:
        sys.modules.update(_REAL_LIBS)
    else:
        try:
            import cv2  # noqa: F401
            import openvino  # noqa: F401
            import openvino.preprocess  # noqa: F401
        except Exception:
            for k in [k for k in sys.modules if _is_heavy(k)]:
                del sys.modules[k]
            sys.modules.update(shims)
            pytest.skip("needs the real OpenCV and OpenVINO")
        _REAL_LIBS.update({k: v for k, v in sys.modules.items() if _is_heavy(k)})
    try:
        yield
    finally:
        for k in [k for k in sys.modules if _is_heavy(k)]:
            del sys.modules[k]
        sys.modules.update(shims)
