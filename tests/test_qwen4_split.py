"""Qwen 4 over two PCs. The graph cuts and the cards are not run here (measured on real ones:
docs/SPLIT-QWEN4.md); pinned is what would break quietly: the adapter to the app's endpoint, the pairing
token, a state that moved on, and the lengths a prompt is read in."""
from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

from llm.ov_split_server import make_handler as endpoint
from llm.qwen4_split import node, node_ov, three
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


def test_failed_guesses_never_make_the_writing_wait_for_itself():
    """The thread that guesses also draws the luck it needs: two failed guesses used up what was drawn,
    and it waited for itself for good."""
    class Helper:
        words, asked = np.arange(9), 0

        def guess(self, *_a):
            self.asked += 1
            if self.asked <= 3:
                raise RuntimeError("no guess this time")
            return 5

    chat = object.__new__(three.ThreeChat)
    chat.helper, chat.helping, chat.lucks = Helper(), ThreadPoolExecutor(1), queue.SimpleQueue()
    chat.heat, chat.helper_ms, chat.stop, chat._send = 0.7, [], set(), lambda word, past: word
    chat._draw(), chat._draw()
    got = []
    for past in range(5):
        chat.job = chat.helping.submit(chat._guess, None, 1, past)
        chat.job.exception(timeout=5)
        got.append(chat._settle()[0])
    assert got == [None, None, None, 5, 5]


class _TagTok(_Tok):
    """Counts the thinking tags as control tokens, as Qwen 4's tokenizer does."""
    tags = {1: "<think>", 2: "</think>", 3: "<tool_call>", 4: "</tool_call>", 5: "<|im_end|>"}
    all_special_ids = list(tags)

    def convert_tokens_to_ids(self, words):
        return [next(i for i, w in self.tags.items() if w == word) for word in words]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.tags.get(i) or chr(i) for i in ids if not (skip_special_tokens and i in self.tags))


@pytest.mark.parametrize("think,text", [(True, "hm</think>Yes"), (False, "hmYes")])
def test_a_thought_keeps_its_tags_only_when_thinking_was_asked_for(think, text):
    class Chat(three.SplitChat):
        def __init__(self):
            self.tok = _TagTok()

        def generate(self, messages, max_new, temperature, on_token=None):
            out = []
            for i in [ord("h"), ord("m"), 2, ord("Y"), ord("e"), ord("s"), 5]:
                out.append(i)
                on_token(out)
            return {"why": "stop"}

    chat, got = Chat(), []
    r = ForTheEndpoint(chat).generate([], on_text=got.append, enable_thinking=think)
    assert chat.think is think and r["text"] == "".join(got) == text


def _installed(name: str) -> bool:
    try:
        return bool(metadata.version(name))
    except metadata.PackageNotFoundError:
        return False


@pytest.mark.skipif(not _installed("openvino"), reason="needs OpenVINO itself")
def test_the_27b_goes_back_from_wrong_guesses_and_to_a_kept_start():
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("split27_undo.py"))],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "went back and on" in r.stdout, r.stderr


def test_a_model_with_experts_must_say_how_many_layers_stay_whole(tmp_path, monkeypatch, capsys):
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"num_experts": 256}}), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["node_ov", str(tmp_path), "--last", "28"])
    with pytest.raises(SystemExit):
        node_ov.main()
    assert "--whole" in capsys.readouterr().err
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {}}), encoding="utf-8")
    assert not node_ov.has_experts(str(tmp_path))
