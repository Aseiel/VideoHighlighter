"""Serve the first half of a cut OpenVINO language model to another PC.

Runs on the machine with the bigger card: the word embeddings on its
processor, layers 0..CUT on its GPU. The other PC runs the rest
(:mod:`llm.ov_split_chat`) and calls this once per word.

Standard-library HTTP; every request must carry the pairing token in
``X-VH-Token`` (the header the app's other LAN services use). Answers on the
LAN, so this PC's firewall has to let its Python in.

    set VH_SPLIT_TOKEN=<16+ characters, the same on both PCs>
    python -m llm.ov_split_node D:\\models\\Qwen3.8-27B-int4-ov --cut 52 --device GPU.1

    POST /reset                 forget the conversation (state variables)
    POST /forward  {"ids": [[...]], "past": N}
        -> float32 hidden states [1, T, hidden] as raw bytes, shape in X-Shape
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

TOKEN_HEADER = "X-VH-Token"
TOKEN_ENV = "VH_SPLIT_TOKEN"


def model_inputs(embeds, past: int) -> dict:
    """What one step feeds a Qwen3.5-family OpenVINO model besides the words:
    the mask over everything so far, the positions (three rope sections plus
    text, hence 4 rows) and the beam index."""
    t = embeds.shape[1]
    return {"inputs_embeds": np.asarray(embeds, dtype=np.float32),
            "attention_mask": np.ones((1, past + t), dtype=np.int64),
            "position_ids": np.arange(past, past + t, dtype=np.int64)[None, None, :].repeat(4, axis=0),
            "beam_idx": np.zeros((1,), dtype=np.int32)}


class HalfA:
    def __init__(self, model_dir: str, cut: int, device: str, cache: str | None = None):
        import openvino as ov

        from llm.ov_split import load_half
        core = ov.Core()
        if cache:
            core.set_property({"CACHE_DIR": cache})
        t = time.time()
        self.emb = core.compile_model(os.path.join(model_dir, "openvino_text_embeddings_model.xml"), "CPU")
        half = load_half(os.path.join(model_dir, "openvino_language_model.xml"), cut, "a", core)
        self.req = core.compile_model(half, device).create_infer_request()
        self.lock = threading.Lock()
        print(f"half A (layers 0..{cut}) on {device} in {time.time() - t:.0f} s", flush=True)

    def reset(self) -> None:
        with self.lock:
            self.req.reset_state()

    def forward(self, ids: np.ndarray, past: int) -> np.ndarray:
        with self.lock:
            out = self.req.infer(model_inputs(self.emb({"input": ids})[0], past))
            return np.ascontiguousarray(out[0], dtype=np.float32)


def make_handler(half, token: str):
    """``half`` has ``reset()`` and ``forward(ids, past) -> ndarray``."""
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"          # keep-alive: one connection for a whole answer
        # Headers and body go out as two writes; with Nagle on, the second waits
        # for the first one's ACK, which the other side delays ~200 ms: 225 ms per
        # word over the LAN against 36 ms on the same PC (measured 2026-12-04).
        disable_nagle_algorithm = True

        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            if not hmac.compare_digest((self.headers.get(TOKEN_HEADER) or "").encode(), token.encode()):
                return self._send(401, b'{"error": "token"}')
            body = json.loads(raw or b"{}")
            if self.path == "/reset":
                half.reset()
                return self._send(200, b"{}")
            if self.path == "/forward":
                h = half.forward(np.asarray(body["ids"], dtype=np.int64), int(body["past"]))
                return self._send(200, h.tobytes(), "application/octet-stream",
                                  {"X-Shape": ",".join(map(str, h.shape))})
            return self._send(404, b'{"error": "path"}')
    return H


def main():
    ap = argparse.ArgumentParser(description="Serve half A of a cut OpenVINO model on the LAN.")
    ap.add_argument("model_dir")
    ap.add_argument("--cut", type=int, required=True, help="last layer of half A")
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--cache", default=None, help="OpenVINO compiled-model cache folder")
    a = ap.parse_args()
    token = os.environ.get(TOKEN_ENV, "")
    if len(token) < 16:
        raise SystemExit(f"set {TOKEN_ENV} (16+ characters, the same on both PCs)")
    half = HalfA(a.model_dir, a.cut, a.device, a.cache)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(half, token))
    srv.daemon_threads = True
    print(f"serving half A on {a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
