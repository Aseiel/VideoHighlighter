"""Serve the first half of Qwen 4's split under llama.cpp (:mod:`llm.qwen4_split.llama`) to the other PC.
Same HTTP calls, token and port as :mod:`llm.qwen4_split.node`.

    set VH_SPLIT_TOKEN=<secret>
    python -m llm.qwen4_split.node_llama <folder of split.dll> <first half.gguf> --whole 21 --last 28
"""
from __future__ import annotations

import argparse
import os
import threading

from llm.qwen4_split.llama import HalfA4, high_priority
from llm.qwen4_split.node import make_handler, open_port_first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dll_dir")
    ap.add_argument("gguf")
    ap.add_argument("--whole", type=int, required=True, help="layers kept whole on the card")
    ap.add_argument("--last", type=int, required=True, help="the last layer of this half")
    ap.add_argument("--device", default="Vulkan0")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    token = os.environ.get("VH_SPLIT_TOKEN", "")
    if len(token) < 16:
        raise SystemExit("set VH_SPLIT_TOKEN (16+ characters)")
    high_priority()
    srv, ready = open_port_first(a.host, a.port, "half A")
    ready(make_handler(HalfA4(a.dll_dir, a.gguf, a.whole, a.last, a.device, a.threads), token))
    print(f"serving half A on {a.host}:{a.port}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
