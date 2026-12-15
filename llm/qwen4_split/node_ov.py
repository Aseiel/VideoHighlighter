"""Serve the first part of Qwen 4's three-way split (:mod:`llm.qwen4_split.three`) to the other PC.
Same HTTP calls, token and port as :mod:`llm.qwen4_split.node`.

    set VH_SPLIT_TOKEN=<secret>
    python -m llm.qwen4_split.node_ov models\\Qwen4-35B-A3B-int4-ov --whole 22 --last 28 --device GPU.1
"""
from __future__ import annotations

import argparse
import os
import threading

from llm.qwen4_split.three import HalfA3, high_priority
from llm.qwen4_split.node import make_handler, open_port_first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--whole", type=int, required=True, help="layers kept whole on the card")
    ap.add_argument("--last", type=int, required=True, help="the last layer of this half")
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    token = os.environ.get("VH_SPLIT_TOKEN", "")
    if len(token) < 16:
        raise SystemExit("set VH_SPLIT_TOKEN (16+ characters)")
    high_priority()
    srv, ready = open_port_first(a.host, a.port, "half A")
    ready(make_handler(HalfA3(a.model_dir, a.whole, a.last, a.device, a.threads), token))
    print(f"serving half A on {a.host}:{a.port}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
