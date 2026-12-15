"""Qwen 4 over two PCs. The graph cuts and the cards are not run here (measured on real ones:
docs/SPLIT-QWEN4.md); pinned is what would break quietly: the adapter to the app's endpoint, the pairing
token, a state that moved on, and the lengths a prompt is read in."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from llm.ov_split_server import make_handler as endpoint
from llm.qwen4_split import node, three
from llm.qwen4_split.server import ForTheEndpoint


class _Tok:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class _Chat:
    """Writes ``text`` a character at a time, like SplitChat.generate with on_token."""
    tok = _Tok()

    def __init__(self, text):
        self.text, self.asked, self.written = text, None, 0

    def generate(self, messages, max_new, temperature, on_token=None):
        self.asked, out, why = (messages, max_new, temperature), [], "stop"
        for c in self.text:
            out.append(ord(c))
            if on_token is not None and on_token(out) is False:
                break
        self.written = len(out)
        return {"text": self.tok.decode(out), "why": why, "prompt_tokens": 3, "tokens": len(out),
                "first_s": 0.1, "tok_s": 25.0, "remote_ms": 1.0, "local_ms": 1.0, "guessed": (1, 2)}


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_pieces_make_up_the_answer():
    got = []
    r = ForTheEndpoint(_Chat("Dzień dobry.")).generate([], on_text=got.append)
    assert "".join(got) == r["text"] == "Dzień dobry." and r["finish"] == "stop"


def test_a_stop_string_ends_the_writing_and_is_not_shown():
    chat, got = _Chat("Yes.\nUser: and then"), []
    r = ForTheEndpoint(chat).generate([], on_text=got.append, stop=["\nUser:"])
    assert "".join(got) == r["text"] == "Yes."
    assert chat.written == len("Yes.\nUser:")


def test_a_caller_who_left_ends_the_answer_and_is_reported():
    def leave(_piece):
        raise ConnectionError
    chat = _Chat("a long answer")
    with pytest.raises(ConnectionError):
        ForTheEndpoint(chat).generate([], on_text=leave)
    assert chat.written == 1


def test_the_apps_endpoint_serves_it():
    chat = _Chat("Hello")
    srv, url = _serve(endpoint(ForTheEndpoint(chat), "", "qwen4-35b-split"))
    try:
        models = json.load(urllib.request.urlopen(url + "/v1/models", timeout=5))
        assert models["data"][0]["id"] == "qwen4-35b-split"
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 9}).encode()
        r = json.load(urllib.request.urlopen(url + "/v1/chat/completions", body, timeout=5))
        assert r["choices"][0]["message"]["content"] == "Hello" and chat.asked[1] == 9
    finally:
        srv.shutdown()


class _Half:
    n = 0

    def forward(self, ids, past):
        if past != self.n:
            raise node.StateLost("moved on")
        self.n = past + ids.shape[1]
        return np.zeros((1, ids.shape[1], 4), np.float32)


def _forward(url, past, token):
    req = urllib.request.Request(url + "/forward", json.dumps({"ids": [[1, 2]], "past": past}).encode(),
                                 {"X-VH-Token": token})
    try:
        return urllib.request.urlopen(req, timeout=5).status
    except urllib.error.HTTPError as e:
        return e.code


def test_the_first_half_wants_the_token_and_says_when_its_state_moved_on():
    srv, url = _serve(node.make_handler(_Half(), "t" * 20))
    try:
        assert _forward(url, 0, "wrong") in (401, 403)
        assert _forward(url, 0, "t" * 20) == 200
        assert _forward(url, 0, "t" * 20) == 409
    finally:
        srv.shutdown()


@pytest.mark.parametrize("start,end", [(0, 1), (0, 16), (7, 1300), (5, 5 + three.PROMPT_CHUNK)])
def test_a_prompt_is_read_whole_in_a_few_known_lengths(start, end):
    pieces = three.cuts(start, end)
    assert pieces[0][0] == start and pieces[-1][1] == end
    assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:]))
    lengths = {b - a for a, b in pieces}
    assert all(n == three.PROMPT_CHUNK or n < three.STEP or n % three.STEP == 0 for n in lengths)
