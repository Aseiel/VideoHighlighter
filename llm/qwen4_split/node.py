"""The first half of a split model, served to the other PC: the HTTP calls and the
simple two-card half. :mod:`.node_ov` and :mod:`.node_llama` are the programs that
serve Qwen 4 with it, on the PC with the bigger card; the other PC runs the rest
(:mod:`llm.qwen4_split.chat`) and calls this once per step.

Same shape as the app's pool node (``modules/cluster/gpu_node.py``):
standard-library HTTP, every request must carry the pairing token in
``X-VH-Token``, and it serves on the LAN: that PC's firewall has to let this
Python in on the port.

    GET  /health                503 while the model loads, 200 once it serves
    POST /reset                 forget the conversation (state variables)
    POST /save {"slot": n}      keep a copy of the state as it is now (a prompt's fixed start)
    POST /restore {"slot": n}   go back to that copy -> {"ok": false} when there is none
    POST /forward  {"ids": [[...]], "past": N}
        -> float32 hidden states [1, T, hidden] as raw bytes, shape in X-Shape
"""
from __future__ import annotations

import hmac
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import openvino as ov

from llm.ov_split import load_half

TOKEN_HEADER = "X-VH-Token"            # the pool node's header
WARM_S = 20.0                          # idle this long: one keep-warm word through half A (HalfA._keep_warm)
WARM_SLOW_MS = 400.0                   # a tick slower than this found its memory moved out to RAM


class ExclusiveServer(ThreadingHTTPServer):
    """Owns its port alone. HTTPServer sets SO_REUSEADDR, which on Windows lets a
    second process bind a port already in use - so a second copy of a half could
    load its 10 GB beside the first. Here the bind fails at once instead."""
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def open_port_first(host: str, port: int, what: str):
    """Bind the port and answer 503 at once, before the model loads; returns
    (server, ready) - call ``ready(handler_class)`` once it is loaded.
    A second copy exits here, before it touches the GPU (two half A
    copies filled the B580 while one waited to find its port taken)."""
    state = {"handler": None}

    class Loading(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True          # see make_handler

        def log_message(self, *a):
            pass

        def _busy(self):
            body = json.dumps({"status": "loading", "what": what}).encode()
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _pass(self, method):
            h = state["handler"]
            if h is None:
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                return self._busy()
            self.__class__ = h                   # loaded: the real handler takes over this connection
            return getattr(self, method)()

        def do_GET(self):
            return self._pass("do_GET")

        def do_POST(self):
            return self._pass("do_POST")

    try:
        srv = ExclusiveServer((host, port), Loading)
    except OSError as e:
        raise SystemExit(f"{what}: port {port} is taken ({e}) - is another copy running? Not loading.")
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def ready(handler_cls):
        state["handler"] = handler_cls
        srv.RequestHandlerClass = handler_cls     # new connections go straight to it
    return srv, ready


def save_state(req) -> dict:
    """A copy of every state variable (attention memory and the linear layers' running
    state), in this PC's memory: {name: Tensor}."""
    out = {}
    for v in req.query_state():
        st = v.state
        t = ov.Tensor(st.element_type, st.shape)
        st.copy_to(t)
        out[v.name] = t
    return out


def restore_state(req, saved: dict) -> bool:
    """Put a save_state() copy back. False (state untouched) when it does not fit."""
    states = req.query_state()
    if not saved or {v.name for v in states} != set(saved):
        return False
    for v in states:
        v.state = saved[v.name]
    return True


class StateLost(Exception):
    """A step that does not go on from the tokens the state holds."""


class HalfA:
    def __init__(self, model_dir: str, cut: int, device: str, cache: str | None):
        core = ov.Core()
        if cache:
            core.set_property({"CACHE_DIR": cache})
        t = time.time()
        self.emb = core.compile_model(os.path.join(model_dir, "openvino_text_embeddings_model.xml"), "CPU")
        half = load_half(os.path.join(model_dir, "openvino_language_model.xml"), cut, "a", core)
        self.req = core.compile_model(half, device).create_infer_request()
        self.lock = threading.Lock()
        self.saved: dict = {}          # slot -> save_state() copy (chat.SplitChat._resume)
        self.saved_n: dict = {}        # slot -> how many tokens that copy holds
        self.n = 0                     # tokens in the state now: a step must go on from exactly here
        self.used = time.time()
        self.warm = {"ticks": 0, "last_ms": 0.0, "slow": 0, "slowest_ms": 0.0}
        print(f"half A (layers 0..{cut}) on {device} in {time.time() - t:.0f} s", flush=True)
        threading.Thread(target=self._keep_warm, daemon=True).start()

    def _keep_warm(self) -> None:
        """Left idle a few minutes, Windows moved this half's ~10 GB out of the B580's memory
        into the PC's RAM (the PC also drives a screen and a browser), and the next answer
        waited while it came back. One word through the layers every WARM_S
        while idle keeps it in use; a slow tick says it had been moved out anyway.

        On the conversation's own request, then reset: every answer begins by restoring a
        kept start or resetting (chat.SplitChat._resume), so the state between answers
        is never used. A second request of its own broke the answers instead - on the GPU the
        two shared memory: "9 times 6?" -> "9 times 9", then garbage."""
        x = np.zeros((1, 1), dtype=np.int64)
        while True:
            time.sleep(WARM_S)
            if time.time() - self.used < WARM_S:
                continue
            with self.lock:
                t0 = time.perf_counter()
                try:
                    self.req.infer({
                        "inputs_embeds": self.emb({"input": x})[0].astype(np.float32),
                        "attention_mask": np.ones((1, 1), dtype=np.int64),
                        "position_ids": np.zeros((4, 1, 1), dtype=np.int64),
                        "beam_idx": np.zeros((1,), dtype=np.int32)})
                    self.req.reset_state()
                    self.n = 0                 # half B finds out at its next step (StateLost)
                except Exception as e:  # noqa: BLE001 - a missed tick only costs speed
                    print("half A: keep-warm failed:", e, flush=True)
                    continue
                ms = (time.perf_counter() - t0) * 1000
            w = self.warm
            w["ticks"] += 1
            w["last_ms"] = round(ms, 1)
            w["slowest_ms"] = round(max(w["slowest_ms"], ms), 1)
            if ms > WARM_SLOW_MS:
                w["slow"] += 1
                print(time.strftime("%H:%M:%S"), f"half A: keep-warm tick {ms:.0f} ms - its memory had been moved out",
                      flush=True)

    def reset(self) -> None:
        with self.lock:
            self.req.reset_state()
            self.n = 0

    def save(self, slot: int = 0) -> int:
        with self.lock:
            self.saved[slot] = save_state(self.req)
            self.saved_n[slot] = self.n
            return sum(t.byte_size for t in self.saved[slot].values())

    def restore(self, slot: int = 0) -> bool:
        with self.lock:
            ok = restore_state(self.req, self.saved.get(slot))
            if ok:
                self.n = self.saved_n.get(slot, 0)
            return ok

    def forward(self, ids: np.ndarray, past: int) -> np.ndarray:
        t = ids.shape[1]
        with self.lock:
            if past != self.n:
                # Half B goes on from the state the last answer left (chat
                # SplitChat._resume): if a keep-warm tick or a restart reset it meanwhile,
                # going on would mix two conversations - say so, half B reads it all again
                raise StateLost(f"state holds {self.n} tokens, not {past}")
            self.used = time.time()
            embeds = self.emb({"input": ids})[0]
            out = self.req.infer({
                "inputs_embeds": embeds.astype(np.float32),
                "attention_mask": np.ones((1, past + t), dtype=np.int64),
                "position_ids": np.arange(past, past + t, dtype=np.int64)[None, None, :].repeat(4, axis=0),
                "beam_idx": np.zeros((1,), dtype=np.int32)})
            # Half B sends a prompt in pieces of at most 512 tokens (chat
            # PROMPT_CHUNK), which keeps this card's work buffers small.
            self.n = past + t
            return np.ascontiguousarray(out[0], dtype=np.float32)


def make_handler(half: HalfA, token: str):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"          # keep-alive: one connection for a whole answer
        # Headers and body go out as two writes; with Nagle on, the second waits
        # for the first one's ACK, which the other side delays ~200 ms: 225 ms per
        # word over the LAN against 36 ms on the same PC.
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

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, json.dumps({"status": "ok", "warm": half.warm,
                                                    "ms": {k: [round(float(np.median(v)), 1), round(float(np.percentile(v, 90)), 1)]
                                                           for k, v in getattr(half, "ms", {}).items() if v}}).encode())
            return self._send(404, b'{"error": "path"}')

        def do_POST(self):
            if not hmac.compare_digest((self.headers.get(TOKEN_HEADER) or "").encode(), token.encode()):
                return self._send(401, b'{"error": "token"}')
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/reset":
                half.reset()
                return self._send(200, b"{}")
            if self.path == "/save":
                return self._send(200, json.dumps({"bytes": half.save(int(body.get("slot", 0)))}).encode())
            if self.path == "/restore":
                return self._send(200, json.dumps({"ok": half.restore(int(body.get("slot", 0)))}).encode())
            if self.path == "/forward":
                ids = np.asarray(body["ids"], dtype=np.int64)
                t0 = time.perf_counter()
                try:
                    h = half.forward(ids, int(body["past"]), **({"order": body["order"]} if "order" in body and hasattr(half, "turn") else {}))
                except StateLost as e:
                    return self._send(409, json.dumps({"error": "state", "detail": str(e)}).encode())
                return self._send(200, h.tobytes(), "application/octet-stream",
                                  {"X-Shape": ",".join(map(str, h.shape)), "X-Type": str(h.dtype),
                                   "X-Ms": f"{(time.perf_counter() - t0) * 1000:.1f}"})
            return self._send(404, b'{"error": "path"}')
    return H
