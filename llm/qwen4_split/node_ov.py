"""Serve the first part of Qwen 4's three-way split (:mod:`llm.qwen4_split.three`), or of the 27B
(:mod:`llm.qwen4_split.dense27`), to the other PC.
Same HTTP calls, token and port as :mod:`llm.qwen4_split.node`.

    set VH_SPLIT_TOKEN=<secret>
    python -m llm.qwen4_split.node_ov models\\Qwen4-35B-A3B-int4-ov --whole 22 --last 28 --device GPU.1
    python -m llm.qwen4_split.node_ov models\\Qwen3.8-27B-int4-ov --last 45 --device GPU.1
"""
from __future__ import annotations

import argparse
import json
import os
import threading

from llm.qwen4_split.three import HalfA3, high_priority
from llm.qwen4_split.node import make_handler, open_port_first


def has_experts(model_dir: str) -> bool:
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    return bool((cfg.get("text_config") or cfg).get("num_experts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--whole", type=int, help="a model with experts: the layers kept whole on the card")
    ap.add_argument("--last", type=int, required=True, help="the last layer of this half")
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    experts = has_experts(a.model_dir)
    if experts and a.whole is None:
        ap.error("this model has experts: --whole says how many layers stay whole on the card")
    token = os.environ.get("VH_SPLIT_TOKEN", "")
    if len(token) < 16:
        raise SystemExit("set VH_SPLIT_TOKEN (16+ characters)")
    high_priority()
    srv, ready = open_port_first(a.host, a.port, "half A")
    if experts:
        half = HalfA3(a.model_dir, a.whole, a.last, a.device, a.threads)
    else:
        from llm.qwen4_split.dense27 import HalfA27
        half = HalfA27(a.model_dir, a.last, a.device)
    ready(make_handler(half, token))
    print(f"serving half A on {a.host}:{a.port}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
