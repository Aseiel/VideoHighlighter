"""The conversation loop on the PC with a split model's last layers: the tokenizer, reading a prompt in
pieces, picking each next word, and the starts of prompts both halves keep, so a chat's next question
does not read everything again. :class:`.three.ThreeChat` and :class:`.llama.LlamaChat` are Qwen 4's.

For every step it asks the other PC (:mod:`llm.qwen4_split.node`) for the first half's result over a
kept-alive connection."""
from __future__ import annotations

import http.client
import json
import os
import socket
import time
from urllib.parse import urlparse

import numpy as np
import openvino as ov

from llm.qwen4_split.guess import likely
from llm.ov_split import load_half
from llm.qwen4_split.node import StateLost, restore_state, save_state

TOKEN_HEADER = "X-VH-Token"
PROMPT_CHUNK = int(os.environ.get("VH_SPLIT_PROMPT_CHUNK", "512"))   # see SplitChat.generate
MIN_KEEP = 256          # a fixed start shorter than this is not worth saving
# How many fixed starts both halves keep. One was not enough: another kind of
# request (a 624-token start) saved over the questions' start (~2,100), and
# the next question read everything again - 7.4 s instead of ~2 s.
SLOTS = int(os.environ.get("VH_SPLIT_SLOTS", "3"))


class Remote:
    """The other PC's half A, over one kept-alive HTTP connection."""

    def __init__(self, url: str, token: str):
        u = urlparse(url)
        self.host, self.port, self.token = u.hostname, u.port or 80, token
        self.conn = http.client.HTTPConnection(self.host, self.port, timeout=600)

    def _nodelay(self):
        if self.conn.sock is None:
            self.conn.connect()
        self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # see node

    def _post(self, path: str, body: dict):
        data = json.dumps(body).encode()
        for attempt in (0, 1):
            try:
                self._nodelay()
                self.conn.request("POST", path, data, {TOKEN_HEADER: self.token, "Content-Type": "application/json"})
                r = self.conn.getresponse()
                payload = r.read()
                if r.status == 409:              # half A's state is not where we left it (node)
                    raise StateLost(payload[:200].decode(errors="replace"))
                if r.status != 200:
                    raise RuntimeError(f"{path}: HTTP {r.status} {payload[:200]!r}")
                return r, payload
            except (http.client.HTTPException, ConnectionError, OSError):
                if attempt:
                    raise
                self.conn.close()
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=600)

    def alive(self) -> bool:
        """Does half A answer? On a connection of its own: the other one may be mid-step."""
        c = http.client.HTTPConnection(self.host, self.port, timeout=3)
        try:
            c.request("GET", "/health")
            return c.getresponse().status == 200
        except (http.client.HTTPException, OSError):
            return False
        finally:
            c.close()

    def reset(self) -> None:
        self._post("/reset", {})

    def save(self, slot: int = 0) -> int:
        return int(json.loads(self._post("/save", {"slot": slot})[1] or b"{}").get("bytes", 0))

    def restore(self, slot: int = 0) -> bool:
        try:
            return bool(json.loads(self._post("/restore", {"slot": slot})[1] or b"{}").get("ok"))
        except RuntimeError:                    # an older half A without /restore
            return False

    def forward(self, ids: np.ndarray, past: int, order: list | None = None) -> np.ndarray:
        r, payload = self._post("/forward", {"ids": ids.tolist(), "past": past, **({"order": order} if order else {})})
        shape = tuple(int(x) for x in r.getheader("X-Shape").split(","))
        return np.frombuffer(payload, dtype=r.getheader("X-Type") or "float32").reshape(shape)


class SplitChat:
    slots = None            # [{"kept": token ids, "saved": this half's state, "used": time}] (_resume)
    hit = False             # the last prompt went on from a kept state
    live: list = []         # the tokens both halves' states hold now (_feed); see _resume
    went_on = False         # the last prompt went on from the answer before it
    def __init__(self, model_dir: str, cut: int, remote: str, token: str, device: str = "GPU",
                 cache: str | None = None):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        core = ov.Core()
        if cache:
            core.set_property({"CACHE_DIR": cache})
        t = time.time()
        half = load_half(os.path.join(model_dir, "openvino_language_model.xml"), cut, "b", core)
        self.req = core.compile_model(half, device).create_infer_request()
        print(f"half B (layers {cut + 1}..end) on {device} in {time.time() - t:.0f} s", flush=True)
        self.remote = Remote(remote, token)
        stop = [self.tok.eos_token_id] + [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.stop = {s for s in stop if isinstance(s, int) and s >= 0}

    def _step(self, ids: np.ndarray, past: int) -> np.ndarray:
        t0 = time.perf_counter()
        h = self.remote.forward(ids, past)
        t1 = time.perf_counter()
        t = ids.shape[1]
        logits = self.req.infer({
            "inputs_embeds": h,
            "attention_mask": np.ones((1, past + t), dtype=np.int64),
            "position_ids": np.arange(past, past + t, dtype=np.int64)[None, None, :].repeat(4, axis=0),
            "beam_idx": np.zeros((1,), dtype=np.int32)})[0]
        row = logits[0, -1]
        if t == 1:                                   # per written word: where the time goes
            self.timing["remote_ms"].append((t1 - t0) * 1000)
            self.timing["local_ms"].append((time.perf_counter() - t1) * 1000)
        return row

    # this half's state; another engine has its own (llm/qwen4_split/llama.py)
    def _save_here(self):
        return save_state(self.req)

    def _restore_here(self, saved) -> bool:
        return restore_state(self.req, saved)

    def _reset_here(self) -> None:
        self.req.reset_state()

    @staticmethod
    def _bytes_here(saved) -> int:
        return sum(t.byte_size for t in saved.values())

    def _feed(self, ids: np.ndarray, past: int) -> np.ndarray:
        """A step that also keeps count of what the states now hold."""
        row = self._step(ids, past)
        if past == len(self.live):
            self.live.extend(ids[0].tolist())       # (_resume always gives it a list of its own first)
        else:
            self.live = []
        return row

    def _read(self, ids: np.ndarray, start: int, end: int) -> np.ndarray:
        """Feed tokens start..end in pieces; the scores after the last one."""
        for s in range(start, end, PROMPT_CHUNK):
            row = self._feed(ids[:, s:min(s + PROMPT_CHUNK, end)], s)
        return row

    def _resume(self, text: str, ids: np.ndarray, go_on: bool = True) -> int:
        """Where reading the prompt starts. Everything before the last user turn - the
        persona, the examples, the earlier turns - is the same from one question to the
        next, and reading it again was most of the wait: 3,679 tokens took 6.7 s before
        a 9-word answer. Both halves keep a copy of their state after that
        fixed start; a prompt that begins with it goes on from the copy.

        Better still, a prompt that begins with everything the states hold now - the last
        prompt and the answer written to it, as in a coding chat's next step - goes on from
        there with no copy at all: a work step re-read its whole ~9,000-token conversation,
        9-12 s before each first word. The model's 48 linear-attention layers
        carry a running state that cannot be cut back, so it must be an exact continuation;
        anything else starts over as before."""
        n_live = len(self.live)
        if go_on and 0 < n_live < ids.shape[1] and ids[0, :n_live].tolist() == self.live:
            self.hit = self.went_on = True
            return n_live
        self.went_on = False
        cut = text.rfind("<|im_start|>user")
        fixed = self.tok(text[:cut]).input_ids if cut > 0 else []
        n = len(fixed)
        if n < MIN_KEEP or n >= ids.shape[1] or ids[0, :n].tolist() != fixed:
            n = 0                               # tokenised differently at the seam: no fixed start
        if self.slots is None:
            self.slots = []
        best = None                             # the longest kept start this prompt begins with
        for i, sl in enumerate(self.slots):
            k = sl["kept"]
            if n and k and len(k) <= n and ids[0, :len(k)].tolist() == k                     and (best is None or len(k) > len(self.slots[best]["kept"])):
                best = i
        if best is not None:
            sl = self.slots[best]
            if self._restore_here(sl["saved"]) and self.remote.restore(best):
                sl["used"] = time.time()
                self.hit = True
                self.live = list(sl["kept"])
                return len(sl["kept"])
            self.slots[best]["kept"] = []       # half A lost it (restarted): never matches again
        self.hit = False
        self._say_where_it_parts(ids[0].tolist(), n)
        self.live = []
        self._reset_here()
        self.remote.reset()
        if not n:
            return 0
        self._read(ids, 0, n)
        # the slot to fill: one whose copy was lost, a new one, or the one used longest ago
        dead = [i for i, sl in enumerate(self.slots) if not sl["kept"]]
        if dead:
            slot = dead[0]
        elif len(self.slots) < SLOTS:
            self.slots.append({"kept": [], "saved": None, "used": 0.0})
            slot = len(self.slots) - 1
        else:
            slot = min(range(len(self.slots)), key=lambda i: self.slots[i]["used"])
        sl = self.slots[slot]
        sl.update(kept=[], saved=self._save_here(), used=time.time())
        there = self.remote.save(slot)
        if there:
            sl["kept"] = fixed
            here = self._bytes_here(sl["saved"])
            print(f"kept the state after the prompt's fixed first {n} tokens in slot {slot} "
                  f"({here / 2**20:.0f} MB here, {there / 2**20:.0f} MB on half A's PC)", flush=True)
        return n

    def _say_where_it_parts(self, ids: list, n: int) -> None:
        """Nothing kept fits this prompt, so all of it is read again: say how far one did (no words of it)."""
        same = [(next((i for i, (a, b) in enumerate(zip(sl["kept"], ids)) if a != b), min(len(sl["kept"]), len(ids))), j)
                for j, sl in enumerate(self.slots) if sl["kept"]]
        if not same or not n:
            return
        at, j = max(same)
        kept = self.slots[j]["kept"]
        print(f"no kept start fits: the same for {at} of {len(kept)} tokens (this prompt's start: {n})", flush=True)

    def read_ahead(self, text: str) -> int:
        """Read a prompt's beginning before its question is known; the question then goes on from
        there (_resume). The last two tokens are left out: they may join what comes after them."""
        ids = np.array([self.tok(text).input_ids[:-2]], dtype=np.int64)
        start = self._resume(text, ids)
        self._read(ids, start, ids.shape[1])
        return ids.shape[1] - start

    def _luck(self, words: np.ndarray, rng) -> np.ndarray:
        """Gumbel noise: the word with the best log-probability + noise is drawn exactly as often as
        its probability says."""
        return rng.gumbel(size=len(words))

    def words(self, ids: list) -> str:
        """The reply as text, without the model's control tokens - but with the tags around a tool
        call. Qwen 4 counts those as control tokens too, and without them the coding chat could not
        read one call."""
        if self._mute is None:
            keep = set(self.tok.convert_tokens_to_ids(["<tool_call>", "</tool_call>"]))
            self._mute = set(self.tok.all_special_ids) - keep
            self._thought = set(self.tok.convert_tokens_to_ids(["<think>", "</think>"]))
        mute = self._mute - self._thought if self.think else self._mute     # or nobody could tell thought from answer
        return self.tok.decode([i for i in ids if i not in mute], skip_special_tokens=False)

    _mute = None
    think = False               # this answer may think first; only when its request asks for it (server.ForTheEndpoint)

    def _next(self, tok: int, past: int, said) -> np.ndarray | None:
        """Say the new word, then the next step; None when the asker has left."""
        if said() is False:
            return None
        return self._feed(np.array([[tok]], dtype=np.int64), past)

    def generate(self, messages: list, max_new: int = 160, temperature: float = 0.0, on_token=None) -> dict:
        """``on_token(ids)``: called with the answer's token ids so far after each new one
        (streaming: the first sentence can be shown or spoken before the last is written).
        Returning False ends the answer there."""
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                            enable_thinking=self.think)
        ids = np.array([self.tok(text).input_ids], dtype=np.int64)
        self.timing = {"remote_ms": [], "local_ms": []}
        t0 = time.time()
        # The prompt is read in pieces of at most PROMPT_CHUNK tokens: its attention
        # work buffers grow with the piece length squared (~1.1 GB for one 3,385-token
        # piece), and each new length kept another set until the B580 was full;
        # CompiledModel.release_memory() after each prompt did not stop that. Both halves see the same pieces: half A only answers forwards.
        start = self._resume(text, ids)
        try:
            row = self._read(ids, start, ids.shape[1])
        except StateLost as e:                  # half A was reset meanwhile (keep-warm, restart)
            print(f"half A lost the conversation ({e}) - reading the prompt again", flush=True)
            self.live = []
            start = self._resume(text, ids, go_on=False)
            row = self._read(ids, start, ids.shape[1])
        first = time.time() - t0
        past, out, why = ids.shape[1], [], "length"
        rng = np.random.default_rng()
        t1 = time.time()
        for _ in range(max_new):
            if temperature > 0:                 # nucleus sampling, top-p 0.9, over the top 64
                words, logp = likely(row, temperature)
                nxt = int(words[(logp + self._luck(words, rng)).argmax()])      # the same draw as by chance p
            else:
                nxt = int(row.argmax())
            if nxt in self.stop:
                why = "stop"
                break
            out.append(nxt)
            row = self._next(nxt, past, (lambda: on_token(out)) if on_token is not None else lambda: True)
            if row is None:
                why = "stop"
                break                           # the asker left (a chat's Stop): free the brain
            past += 1
        gen = time.time() - t1
        med = lambda v: float(np.median(v)) if v else 0.0  # noqa: E731
        # the median hides slow words: after a 3,755-token prompt the median word
        # was 74 ms but the answer averaged ~100 ms a word
        words = [a + b for a, b in zip(self.timing["remote_ms"], self.timing["local_ms"])]
        return {"text": self.words(out).strip(), "why": why, "prompt_tokens": ids.shape[1],
                "reused": start if self.hit else 0, "saved": 0 if self.hit else start, "went_on": self.went_on,
                "tokens": len(out), "first_s": first, "tok_s": len(out) / gen if gen > 0 else 0.0,
                "remote_ms": med(self.timing["remote_ms"]), "local_ms": med(self.timing["local_ms"]),
                "word_ms": words, "remote_all": self.timing["remote_ms"], "local_all": self.timing["local_ms"]}
