"""Every package in the requirements files is there for a reason.

A package nothing uses still has to install on every machine, and it brings its
own demands with it. moviepy sat in the list for ten months without one import:
it caps Pillow below 12, Pillow 11 has no wheel for Python 3.15, and an install
on a new Linux died compiling an image library for a package the app never
touched (issue #47).

So each listed package is either imported by the app, or named in NOT_IMPORTED
with the reason it is needed anyway.

This reads the source only. It cannot tell that removing a package is safe:
another one may lean on it without saying so, which is what pandas is here for.
"""
import ast
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [f for f in ("requirements.txt", "requirements-pro.txt")
         if os.path.isfile(os.path.join(ROOT, f))]

# What ships. Tests, developer tools and local folders do not count as a use.
APP_FOLDERS = ("llm", "mcp_server", "model_hub", "model_training", "modules",
               "npu_obs", "packaging", "sidecar", "training", "video_ai_editor")

# Packages whose import name is not their own name.
IMPORT_NAMES = {
    "beautifulsoup4": "bs4",
    "opencv-python": "cv2",
    "openai-whisper": "whisper",
    "optimum-intel": "optimum",
    "pillow": "PIL",
    "pyside6": "PySide6",
    "pyyaml": "yaml",
    "scikit-learn": "sklearn",
    "websocket-client": "websocket",
}

# Needed, though no app code imports it. Say why, so the next reader can tell
# whether it still holds.
NOT_IMPORTED = {
    "httpx": "a version floor: pip could pick an old one that imports cgi, gone in Python 3.13",
    "loguru": "yolox imports it, and yolox is installed with --no-deps",
    "more-itertools": "openai-whisper uses it",
    "numba": "openai-whisper uses it",
    "onnxruntime-directml": "imported as onnxruntime (modules/system/ort_directml.py)",
    "onnxscript": "torch.onnx.export uses it (modules/vision/r3d_onnx.py)",
    "pandas": "its pandas.libs holds the MSVC runtime ml_dtypes links against, which the "
              "release build's numpy lacks (packaging/pyinstaller-hooks/hook-ml_dtypes.py)",
    "protobuf": "onnx uses it",
    "pycocotools": "yolox reads COCO datasets with it, and yolox is installed with --no-deps",
    "regex": "tiktoken and transformers use it; the release build copies its metadata",
    "scipy": "scikit-learn uses it",
    "tabulate": "yolox imports it, and yolox is installed with --no-deps",
    "tiktoken": "openai-whisper uses it",
    "trio": "selenium uses it",
    "trio-websocket": "selenium uses it",
    "yt-dlp": "run as a program (downloader.py)",
}


def listed(text):
    """The package names in a requirements file, spelled the way pip compares them."""
    names = []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            name = re.match(r"[A-Za-z0-9._-]+", line)[0]
            names.append(re.sub(r"[-_.]+", "-", name).lower())
    return list(dict.fromkeys(names))


def imports(source):
    """Top-level names a piece of source imports, the lazy ones included."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names = [node.module]
        elif isinstance(node, ast.Call) and node.args \
                and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str) \
                and getattr(node.func, "attr", getattr(node.func, "id", "")) \
                in ("import_module", "find_spec", "__import__"):
            names = [node.args[0].value]
        else:
            continue
        found.update(n.split(".")[0] for n in names)
    return found


def app_sources():
    for name in sorted(os.listdir(ROOT)):
        if name.endswith(".py"):
            yield os.path.join(ROOT, name)
    for folder in APP_FOLDERS:
        for base, _dirs, files in os.walk(os.path.join(ROOT, folder)):
            for name in files:
                if name.endswith(".py"):
                    yield os.path.join(base, name)


@pytest.fixture(scope="module")
def used():
    found = set()
    for path in app_sources():
        with open(path, encoding="utf-8-sig") as fh:
            found |= imports(fh.read())
    return found


def packages(filename):
    with open(os.path.join(ROOT, filename), encoding="utf-8") as fh:
        return listed(fh.read())


def is_imported(package, used):
    return IMPORT_NAMES.get(package, package.replace("-", "_")) in used


@pytest.mark.parametrize("filename", FILES)
def test_every_listed_package_is_needed(filename, used):
    unused = [p for p in packages(filename)
              if not is_imported(p, used) and p not in NOT_IMPORTED]
    assert not unused, (
        f"{filename} lists {', '.join(unused)}, which no app code imports. Take it "
        f"out, or add it to NOT_IMPORTED here with the reason it is needed.")


def test_the_exceptions_are_still_exceptions(used):
    """An entry that outlives its package, or that the app has started to
    import, is a reason nobody can trust."""
    everywhere = {p for f in FILES for p in packages(f)}
    assert not [p for p in NOT_IMPORTED if p not in everywhere]
    assert not [p for p in NOT_IMPORTED if is_imported(p, used)]


def test_the_list_is_read_the_way_pip_reads_it():
    text = ("# a comment\n-r other.txt\n\nnumpy\nPySide6\nopencv-python>=4.7,<5  # why\n"
            'openvino==1.0; python_version < "3.15"\nopenvino==2.0; python_version >= "3.15"\n'
            "huggingface_hub[cli]>=1\n")
    assert listed(text) == ["numpy", "pyside6", "opencv-python", "openvino", "huggingface-hub"]


def test_a_lazy_import_counts_and_a_mention_does_not():
    source = ('"""Uses moviepy, says the docstring."""\n'
              "from . import near\nimport cv2 as cv\n"
              "def f():\n    from PIL import Image\n    import_module('onnx.checker')\n")
    assert imports(source) == {"cv2", "PIL", "onnx"}


def test_optimum_intel_is_pinned():
    """Left open, pip took the newest transformers, found no current
    optimum-intel that accepts it, and went back to one from 2024 without the
    class visual search loads. The 0.16.0 build was green and the search dead."""
    for filename in FILES:
        with open(os.path.join(ROOT, filename), encoding="utf-8") as fh:
            lines = [l.strip() for l in fh if l.startswith("optimum-intel")]
        assert len(lines) == 1 and re.match(r"optimum-intel==\d", lines[0]), (filename, lines)


def test_torch_stays_below_2_16():
    """2.16 has no torch.jit.trace, which OpenVINO needs to convert the visual
    search model. Lift this once a newer OpenVINO converts it without."""
    for filename in FILES:
        with open(os.path.join(ROOT, filename), encoding="utf-8") as fh:
            lines = [l.strip() for l in fh if re.match(r"torch\b(?!-)", l)]
        assert lines == ["torch<2.16"], (filename, lines)
