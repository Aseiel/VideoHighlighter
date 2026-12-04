"""An OpenAI-style chat endpoint in front of a split (or whole) OpenVINO model,
so the app's LM Studio backend (:mod:`llm.lmstudio`) - or any other client of
that protocol - talks to it like to LM Studio or llama-server.

Two cards in two PCs hold a model neither holds alone. On the PC with the
bigger card, :mod:`llm.ov_split_node` serves layers 0..CUT; this runs on the
other PC with the rest:

    set VH_SPLIT_TOKEN=<the same as on the other PC>
    python -m llm.ov_split_server D:\\models\\Qwen3.8-27B-int4-ov --cut 52 --remote http://<other PC>:8766

and in the app, the LM Studio address is ``http://127.0.0.1:8081``. Leave
``--cut`` out to serve a model that fits one card, whole.

    GET  /health                   200 once the model is loaded
    GET  /v1/models                the one model, by --name
    POST /v1/chat/completions      {messages, max_tokens, temperature, stop, stream}

One conversation at a time: the halves keep their state between words, so a
second request waits for the first to finish. By default it answers only on
this PC; with ``--host 0.0.0.0`` set ``VH_SPLIT_API_KEY`` too, and callers must
send it as ``Authorization: Bearer``.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY_ENV = "VH_SPLIT_API_KEY"
DEFAULT_MAX_TOKENS = 1024


class _ClientGone(Exception):
    pass


def message_text(content) -> str:
    """A message's text: a string, or the text parts of an OpenAI parts list
    (images are dropped - these models are served text-only here)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def chat_args(req: dict) -> dict:
    """The generate() arguments an OpenAI chat request asks for."""
    stop = req.get("stop") or ()
    kwargs = req.get("chat_template_kwargs") or {}
    return {"messages": [{"role": m.get("role", "user"), "content": message_text(m.get("content"))}
                         for m in req.get("messages", [])],
            "max_new": int(req.get("max_tokens") or DEFAULT_MAX_TOKENS),
            "temperature": float(0.7 if req.get("temperature") is None else req["temperature"]),
            "stop": [stop] if isinstance(stop, str) else list(stop),
            "enable_thinking": bool(kwargs.get("enable_thinking", False))}


def make_handler(chat, key: str, name: str):
    """``chat`` has ``generate(messages, max_new, temperature, on_text, stop,
    enable_thinking) -> dict`` (:class:`llm.ov_split_chat.SplitChat`)."""
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code: int, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authed(self) -> bool:
            got = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
            return not key or hmac.compare_digest(got.encode(), key.encode())

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"status": "ok", "model": name})
            if not self._authed():
                return self._json(401, {"error": {"message": "wrong or missing API key"}})
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [
                    {"id": name, "object": "model", "owned_by": "local", "type": "llm"}]})
            return self._json(404, {"error": {"message": "no such path"}})

        def _event(self, obj) -> None:
            data = obj if isinstance(obj, str) else json.dumps(obj)
            try:
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()
            except OSError as e:
                raise _ClientGone from e

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            if not self._authed():
                return self._json(401, {"error": {"message": "wrong or missing API key"}})
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": {"message": "no such path"}})
            try:
                req = json.loads(raw or b"{}")
                args = chat_args(req)
            except (ValueError, TypeError, AttributeError) as e:
                return self._json(400, {"error": {"message": f"bad request: {e}"}})
            rid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

            def chunk(delta, finish=None):
                return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            streaming = bool(req.get("stream"))
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")    # the stream ends when the answer does
                self.end_headers()
                self.close_connection = True
                self._event(chunk({"role": "assistant", "content": ""}))
            t = time.time()
            try:
                with lock:
                    r = chat.generate(on_text=(lambda piece: self._event(chunk({"content": piece})))
                                      if streaming else None, **args)
            except _ClientGone:
                print("[split] the caller went away mid-answer", flush=True)
                return
            except Exception as e:  # noqa: BLE001 - e.g. the other PC went away
                print(f"[split] answer failed: {e}", flush=True)
                if not streaming:
                    return self._json(500, {"error": {"message": f"the model failed: {e}"}})
                try:
                    self._event({"error": {"message": f"the model failed: {e}"}})
                except _ClientGone:
                    pass
                return
            usage ={"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["tokens"],
                     "total_tokens": r["prompt_tokens"] + r["tokens"]}
            print(f"[split] prompt {r['prompt_tokens']} tok, first word {r['first_s'] * 1000:.0f} ms, "
                  f"{r['tokens']} tok at {r['tok_s']:.1f} tok/s, {time.time() - t:.1f} s "
                  f"(per word: other PC + network {r.get('remote_ms', 0):.0f} ms, "
                  f"here {r.get('local_ms', 0):.0f} ms)", flush=True)
            if not streaming:
                return self._json(200, {
                    "id": rid, "object": "chat.completion", "created": created, "model": name,
                    "choices": [{"index": 0, "finish_reason": r.get("finish", "stop"),
                                 "message": {"role": "assistant", "content": r["text"]}}],
                    "usage": usage})
            try:
                self._event(chunk({}, r.get("finish", "stop")))
                if (req.get("stream_options") or {}).get("include_usage"):
                    self._event({"id": rid, "object": "chat.completion.chunk", "created": created,
                                 "model": name, "choices": [], "usage": usage})
                self._event("[DONE]")
            except _ClientGone:
                pass
    return H


class _IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def serve(host: str, port: int, handler) -> ThreadingHTTPServer:
    """The server for ``host``. On this PC only (127.0.0.1 / localhost) it also
    answers on IPv6's ::1: Windows tries "localhost" as ::1 first, and an
    IPv4-only server made every request to http://localhost wait ~2 s for the
    fallback (measured 2026-12-04)."""
    loopback = host in ("127.0.0.1", "localhost")
    srv = ThreadingHTTPServer(("127.0.0.1" if loopback else host, port), handler)
    srv.daemon_threads = True
    if loopback and socket.has_ipv6:
        try:
            six = _IPv6Server(("::1", port), handler)
            six.daemon_threads = True
            threading.Thread(target=six.serve_forever, daemon=True).start()
        except OSError:
            pass
    return srv


def main():
    ap = argparse.ArgumentParser(description="OpenAI-style endpoint for a split or whole OpenVINO model.")
    ap.add_argument("model_dir")
    ap.add_argument("--cut", type=int, help="last layer of half A (with --remote); "
                                            "left out, the whole model runs here")
    ap.add_argument("--remote", help="half A's address, http://<other PC>:8766")
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--cache", default=None, help="OpenVINO compiled-model cache folder")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--name", default=None, help="model name it answers to (default: the folder's)")
    a = ap.parse_args()
    key = os.environ.get(KEY_ENV, "")
    if a.host not in ("127.0.0.1", "localhost") and not key:
        raise SystemExit(f"--host {a.host} answers the whole network: set {KEY_ENV} first")
    from llm.ov_split_chat import SplitChat, WholeChat
    from llm.ov_split_node import TOKEN_ENV
    if a.cut is None:
        chat = WholeChat(a.model_dir, a.device, a.cache)
    else:
        if not a.remote:
            ap.error("--cut needs --remote")
        chat = SplitChat(a.model_dir, a.cut, a.remote, os.environ.get(TOKEN_ENV, ""), a.device, a.cache)
    name = a.name or os.path.basename(os.path.normpath(a.model_dir)).lower()
    srv = serve(a.host, a.port, make_handler(chat, key, name))
    print(f"{'whole' if a.cut is None else 'split'} model '{name}' on http://{a.host}:{a.port}/v1", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
