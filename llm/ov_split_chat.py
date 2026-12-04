"""The second half of a cut OpenVINO language model, and the loop that writes
the answer one word at a time.

Runs on the PC with the smaller card: the tokenizer, layers CUT+1..end and the
output on its GPU, and picks each next word. For every step it asks the other
PC's :mod:`llm.ov_split_node` for the first half's hidden states - one small
HTTP request (about 20 KB back per word) over a kept-alive connection.

    set VH_SPLIT_TOKEN=<the same as on the other PC>
    python -m llm.ov_split_chat D:\\models\\Qwen3.8-27B-int4-ov --cut 52 --remote http://<other PC>:8766

prints the speed of two runs of a short prompt. :mod:`llm.ov_split_server`
puts the same loop behind an OpenAI-style endpoint.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import time
from typing import Callable, Optional
from urllib.parse import urlparse

import numpy as np

from llm.ov_split_node import TOKEN_ENV, TOKEN_HEADER, model_inputs


class Remote:
    """The other PC's half A, over one kept-alive HTTP connection."""

    def __init__(self, url: str, token: str):
        u = urlparse(url)
        self.host, self.port, self.token = u.hostname, u.port or 80, token
        self.conn = http.client.HTTPConnection(self.host, self.port, timeout=600)

    def _nodelay(self):
        if self.conn.sock is None:
            self.conn.connect()
        # see ov_split_node: without it every word waits ~200 ms for a delayed ACK
        self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _post(self, path: str, body: dict):
        data = json.dumps(body).encode()
        for attempt in (0, 1):
            try:
                self._nodelay()
                self.conn.request("POST", path, data, {TOKEN_HEADER: self.token, "Content-Type": "application/json"})
                r = self.conn.getresponse()
                payload = r.read()
                if r.status != 200:
                    raise RuntimeError(f"{path}: HTTP {r.status} {payload[:200]!r}")
                return r, payload
            except (http.client.HTTPException, ConnectionError, OSError):
                if attempt:
                    raise
                self.conn.close()
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=600)

    def reset(self) -> None:
        self._post("/reset", {})

    def forward(self, ids: np.ndarray, past: int) -> np.ndarray:
        r, payload = self._post("/forward", {"ids": ids.tolist(), "past": past})
        shape = tuple(int(x) for x in r.getheader("X-Shape").split(","))
        return np.frombuffer(payload, dtype=np.float32).reshape(shape)


class TextStream:
    """Turns the growing list of written tokens into new text, piece by piece.

    Decoding token by token breaks characters that span tokens (an emoji, a
    Polish letter in some vocabularies), so the whole answer is decoded each
    time and only what was added is handed on; a decode that ends in half a
    character waits for the next token. Also ends the answer at the first stop
    string, the way an OpenAI-style server does with ``stop``."""

    def __init__(self, decode: Callable[[list], str], stop=()):
        self.decode, self.stop = decode, [s for s in (stop or ()) if s]
        self.text, self.sent, self.done = "", "", False

    def push(self, tokens: list) -> str:
        """The text the latest token added ("" if none yet); sets ``done`` when
        a stop string has appeared (the stop string itself is not returned).
        An ending that may be the start of a stop string ("\\nUs" of
        "\\nUser:") is held back until the next tokens settle it."""
        text = self.decode(tokens)
        if text.endswith("\ufffd"):
            return ""
        for s in self.stop:
            i = text.find(s)
            if i >= 0:
                text, self.done = text[:i], True
        self.text = text
        safe = len(text)
        if not self.done:
            for s in self.stop:
                for k in range(min(len(s) - 1, len(text)), 0, -1):
                    if text.endswith(s[:k]):
                        safe = min(safe, len(text) - k)
                        break
        return self._send_to(safe)

    def flush(self) -> str:
        """What was held back, once the answer has ended without a stop string."""
        return self._send_to(len(self.text))

    def _send_to(self, end: int) -> str:
        # A later token can change how earlier ones decode (rarely); then what
        # was already handed on stands and only ``text`` holds the correction.
        if not self.text.startswith(self.sent) or end <= len(self.sent):
            return ""
        new, self.sent = self.text[len(self.sent):end], self.text[:end]
        return new


def pick_next(row: np.ndarray, temperature: float, rng) -> int:
    """Greedy at temperature 0, else nucleus sampling (top-p 0.9 over the top 64)."""
    if temperature <= 0:
        return int(row.argmax())
    top = np.argpartition(row, -64)[-64:]
    z = row[top] / temperature
    p = np.exp(z - z.max())
    p /= p.sum()
    order = np.argsort(-p)
    keep = order[: int(np.searchsorted(np.cumsum(p[order]), 0.9)) + 1]
    return int(top[rng.choice(keep, p=p[keep] / p[keep].sum())])


class SplitChat:
    def __init__(self, model_dir: str, cut: int, remote: str, token: str, device: str = "GPU",
                 cache: str | None = None):
        import openvino as ov

        from llm.ov_split import load_half
        self._tokenizer(model_dir)
        core = ov.Core()
        if cache:
            core.set_property({"CACHE_DIR": cache})
        t = time.time()
        half = load_half(os.path.join(model_dir, "openvino_language_model.xml"), cut, "b", core)
        self.req = core.compile_model(half, device).create_infer_request()
        print(f"half B (layers {cut + 1}..end) on {device} in {time.time() - t:.0f} s", flush=True)
        self.remote = Remote(remote, token)

    def _tokenizer(self, model_dir: str) -> None:
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        stop = [self.tok.eos_token_id] + [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.stop_ids = {s for s in stop if isinstance(s, int) and s >= 0}

    def _hidden(self, ids: np.ndarray, past: int) -> np.ndarray:
        return self.remote.forward(ids, past)

    def _step(self, ids: np.ndarray, past: int) -> np.ndarray:
        t0 = time.perf_counter()
        h = self._hidden(ids, past)
        t1 = time.perf_counter()
        row = self.req.infer(model_inputs(h, past))[0][0, -1]
        if ids.shape[1] == 1:                         # per written word: where the time goes
            self.timing["remote_ms"].append((t1 - t0) * 1000)
            self.timing["local_ms"].append((time.perf_counter() - t1) * 1000)
        return row

    def generate(self, messages: list, max_new: int = 512, temperature: float = 0.0,
                 on_text: Optional[Callable[[str], None]] = None, stop=(),
                 enable_thinking: bool = False) -> dict:
        """The answer to a chat. ``on_text`` gets each new piece as it is
        written; generation ends at an end-of-turn token, a ``stop`` string or
        ``max_new`` tokens."""
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                            enable_thinking=enable_thinking)
        ids = np.array([self.tok(text).input_ids], dtype=np.int64)
        self.timing = {"remote_ms": [], "local_ms": []}
        self.req.reset_state()
        self.remote.reset()
        stream = TextStream(lambda t: self.tok.decode(t, skip_special_tokens=True), stop)
        t0 = time.time()
        row = self._step(ids, 0)
        first = time.time() - t0
        past, out, finish = ids.shape[1], [], "length"
        rng = np.random.default_rng()
        t1 = time.time()
        for _ in range(max_new):
            nxt = pick_next(row, temperature, rng)
            if nxt in self.stop_ids:
                finish = "stop"
                break
            out.append(nxt)
            piece = stream.push(out)
            if piece and on_text:
                on_text(piece)
            if stream.done:
                finish = "stop"
                break
            row = self._step(np.array([[nxt]], dtype=np.int64), past)
            past += 1
        rest = stream.flush()
        if rest and on_text:
            on_text(rest)
        gen = time.time() - t1
        med = lambda v: float(np.median(v)) if v else 0.0  # noqa: E731
        return {"text": stream.text.strip(), "prompt_tokens": int(ids.shape[1]), "tokens": len(out),
                "finish": finish, "first_s": first, "tok_s": len(out) / gen if gen > 0 else 0.0,
                "remote_ms": med(self.timing["remote_ms"]), "local_ms": med(self.timing["local_ms"])}


class _NoRemote:
    def reset(self) -> None:
        pass


class WholeChat(SplitChat):
    """The same loop with the whole model on one card - for a model that fits,
    and the baseline the split is measured against (Qwen3.5-9B on a B580:
    52 tokens a second, against 38 under llama.cpp on the same card)."""

    def __init__(self, model_dir: str, device: str = "GPU", cache: str | None = None):
        import openvino as ov

        from llm.ov_split import load_whole
        self._tokenizer(model_dir)
        core = ov.Core()
        if cache:
            core.set_property({"CACHE_DIR": cache})
        t = time.time()
        self.emb = core.compile_model(os.path.join(model_dir, "openvino_text_embeddings_model.xml"), "CPU")
        whole = load_whole(os.path.join(model_dir, "openvino_language_model.xml"), core)
        self.req = core.compile_model(whole, device).create_infer_request()
        print(f"whole model on {device} in {time.time() - t:.0f} s", flush=True)
        self.remote = _NoRemote()

    def _hidden(self, ids: np.ndarray, past: int) -> np.ndarray:
        return self.emb({"input": ids})[0]


def main():
    ap = argparse.ArgumentParser(description="Speed of the split model on a short prompt.")
    ap.add_argument("model_dir")
    ap.add_argument("--cut", type=int, help="last layer of half A; left out, the whole model runs here")
    ap.add_argument("--remote", help="half A's address, http://<other PC>:8766")
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--prompt", default="In two short sentences: is it worth working these days when we have AI?")
    a = ap.parse_args()
    if a.cut is None:
        chat = WholeChat(a.model_dir, a.device, a.cache)
    else:
        chat = SplitChat(a.model_dir, a.cut, a.remote, os.environ.get(TOKEN_ENV, ""), a.device, a.cache)
    for i in range(2):
        r = chat.generate([{"role": "user", "content": a.prompt}], max_new=96)
        print(f"run {i}: prompt {r['prompt_tokens']} tokens, first word {r['first_s'] * 1000:.0f} ms, "
              f"{r['tok_s']:.1f} tok/s ({r['tokens']} tokens)", flush=True)
    print("answer:", r["text"], flush=True)


if __name__ == "__main__":
    main()
