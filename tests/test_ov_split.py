"""A language model split over two PCs: the wire between the halves and the
OpenAI-style endpoint in front of them.

OpenVINO is a MagicMock in this suite, so the graph cut itself is not run here
(it was measured on real cards: docs/SPLIT-LLM.md). What is pinned is what
would break quietly: the pairing token, the hidden states arriving in the
shape they left in, text handed on piece by piece without breaking a
character, stop strings, and the stream ending the way the app's LM Studio
backend reads it (``data:`` lines, a finish reason, usage, ``[DONE]``).
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from llm import ov_split_chat as chat_mod
from llm import ov_split_node as node_mod
from llm import ov_split_server as server_mod
from llm.ov_split import suggest_cut

TOKEN = "t" * 20


def _start(handler, server_cls=ThreadingHTTPServer):
    srv = server_cls(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


# --------------------------------------------------------------------------- #
# choosing the cut
# --------------------------------------------------------------------------- #
def test_the_cut_is_the_last_layer_that_fits_the_first_cards_free_memory():
    gb = 1024 ** 3
    weights = {-1: 3 * gb, 0: gb // 4, 1: gb // 4, 2: gb // 4, 3: gb // 4}   # -1: not in a layer
    assert suggest_cut(weights, free_gb=1.7, spare_gb=1.2) == 1       # 0.5 GB of room
    assert suggest_cut(weights, free_gb=12, spare_gb=1.2) == 3        # all of it


def test_the_measured_27b_cut_comes_out_for_a_b580_beside_a_desktop():
    # Qwen3.8-27B: 64 layers of ~0.19 GB; ~10.5 GB of the B580 free beside the
    # desktop. 0-48 ran at 14.6 tok/s, 0-52 spilled (2026-12-04).
    weights = {k: int(0.19 * 1024 ** 3) for k in range(64)}
    assert suggest_cut(weights, free_gb=10.5) == 48


def test_a_card_too_small_for_one_layer_is_refused():
    with pytest.raises(ValueError):
        suggest_cut({0: 2 * 1024 ** 3}, free_gb=2, spare_gb=1.2)


# --------------------------------------------------------------------------- #
# half A on the other PC
# --------------------------------------------------------------------------- #
class _FakeHalf:
    def __init__(self):
        self.resets, self.calls = 0, []

    def reset(self):
        self.resets += 1

    def forward(self, ids, past):
        self.calls.append((ids.tolist(), past))
        t = ids.shape[1]
        return (np.arange(t * 4, dtype=np.float32) + past).reshape(1, t, 4)


def test_half_a_refuses_a_caller_without_the_pairing_token():
    srv, url = _start(node_mod.make_handler(_FakeHalf(), TOKEN))
    try:
        req = urllib.request.Request(url + "/reset", data=b"{}", headers={node_mod.TOKEN_HEADER: "wrong"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == 401
    finally:
        srv.shutdown()


def test_hidden_states_cross_the_network_in_the_shape_they_left_in():
    half = _FakeHalf()
    srv, url = _start(node_mod.make_handler(half, TOKEN))
    try:
        remote = chat_mod.Remote(url, TOKEN)
        remote.reset()
        h = remote.forward(np.array([[5, 6, 7]], dtype=np.int64), past=10)
        assert h.shape == (1, 3, 4) and h.dtype == np.float32
        assert h[0, 0, 0] == 10.0 and h[0, 2, 3] == 21.0
        h2 = remote.forward(np.array([[8]], dtype=np.int64), past=13)   # the same kept-alive connection
        assert h2.shape == (1, 1, 4)
        assert half.resets == 1 and half.calls == [([[5, 6, 7]], 10), ([[8]], 13)]
    finally:
        srv.shutdown()


def test_each_step_feeds_the_whole_models_inputs():
    x = chat_mod.model_inputs(np.zeros((1, 3, 8)), past=5)
    assert x["attention_mask"].shape == (1, 8)                 # everything so far
    assert x["position_ids"].shape == (4, 1, 3)                # 3 rope sections + text
    assert x["position_ids"][0, 0].tolist() == [5, 6, 7]
    assert x["inputs_embeds"].dtype == np.float32


# --------------------------------------------------------------------------- #
# text out, piece by piece
# --------------------------------------------------------------------------- #
def _decoder(pieces):
    return lambda toks: "".join(pieces[t] for t in toks)


def test_text_is_handed_on_as_it_grows():
    s = chat_mod.TextStream(_decoder({1: "Hel", 2: "lo", 3: " there"}))
    assert [s.push([1]), s.push([1, 2]), s.push([1, 2, 3])] == ["Hel", "lo", " there"]
    assert s.sent == "Hello there"


def test_half_a_character_waits_for_the_rest():
    # one token ends in the first byte of "ł": the tokenizer decodes it as U+FFFD
    dec = lambda toks: {1: "Zaż", 2: "Zażół�", 3: "Zażółć"}[len(toks)]   # noqa: E731
    s = chat_mod.TextStream(dec)
    assert s.push([1]) == "Zaż"
    assert s.push([1, 2]) == ""
    assert s.push([1, 2, 3]) == "ółć"


def test_a_stop_string_ends_the_answer_and_is_not_sent():
    s = chat_mod.TextStream(_decoder({1: "Fine.", 2: "\nUs", 3: "er: again"}), stop=["\nUser:"])
    assert s.push([1]) == "Fine."
    assert s.push([1, 2]) == "" and not s.done        # may be the start of "\nUser:": held back
    assert s.push([1, 2, 3]) == "" and s.done
    assert s.sent == s.text == "Fine."


def test_what_was_held_back_goes_out_when_it_was_not_a_stop_string():
    s = chat_mod.TextStream(_decoder({1: "Fine.", 2: "\nUs", 3: "ually, yes."}), stop=["\nUser:"])
    assert s.push([1]) == "Fine."
    assert s.push([1, 2]) == ""
    assert s.push([1, 2, 3]) == "\nUsually, yes."
    s2 = chat_mod.TextStream(_decoder({1: "Fine.", 2: "\n"}), stop=["\nUser:"])
    assert s2.push([1]) == "Fine." and s2.push([1, 2]) == ""
    assert s2.flush() == "\n"                         # the answer ended there


def test_temperature_zero_picks_the_best_word():
    row = np.array([0.1, 3.0, 2.0], dtype=np.float32)
    assert chat_mod.pick_next(row, 0.0, np.random.default_rng(0)) == 1


# --------------------------------------------------------------------------- #
# the OpenAI-style endpoint
# --------------------------------------------------------------------------- #
class _FakeChat:
    def __init__(self, pieces=("Two ", "words.")):
        self.pieces, self.calls = pieces, []

    def generate(self, messages, max_new, temperature, on_text=None, stop=(), enable_thinking=False):
        self.calls.append({"messages": messages, "max_new": max_new, "temperature": temperature,
                           "stop": stop, "enable_thinking": enable_thinking})
        for p in self.pieces:
            if on_text:
                on_text(p)
        return {"text": "".join(self.pieces), "prompt_tokens": 12, "tokens": len(self.pieces),
                "finish": "stop", "first_s": 0.1, "tok_s": 14.2, "remote_ms": 40.0, "local_ms": 30.0}


def _post(url, body, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions",
                                                         data=json.dumps(body).encode(), headers=headers),
                                  timeout=5)


def test_the_model_list_names_the_one_model():
    srv, url = _start(server_mod.make_handler(_FakeChat(), "", "qwen3.8-27b-split"))
    try:
        data = json.load(urllib.request.urlopen(url + "/v1/models", timeout=5))["data"]
        assert [m["id"] for m in data] == ["qwen3.8-27b-split"]
        assert json.load(urllib.request.urlopen(url + "/health", timeout=5))["status"] == "ok"
    finally:
        srv.shutdown()


def test_a_plain_request_gets_one_answer_with_usage():
    fake = _FakeChat()
    srv, url = _start(server_mod.make_handler(fake, "", "m"))
    try:
        r = json.load(_post(url, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 50,
                                  "temperature": 0, "stop": "\nUser:"}))
        assert r["choices"][0]["message"]["content"] == "Two words."
        assert r["usage"] == {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}
        assert fake.calls[0]["max_new"] == 50 and fake.calls[0]["temperature"] == 0.0
        assert fake.calls[0]["stop"] == ["\nUser:"]
    finally:
        srv.shutdown()


def test_a_streamed_answer_reads_the_way_the_lm_studio_backend_reads_it():
    srv, url = _start(server_mod.make_handler(_FakeChat(), "", "m"))
    try:
        resp = _post(url, {"messages": [{"role": "user", "content": "hi"}], "stream": True,
                           "stream_options": {"include_usage": True}})
        assert resp.headers["Content-Type"].startswith("text/event-stream")
        events = [ln[5:].strip() for ln in resp.read().decode().splitlines() if ln.startswith("data:")]
    finally:
        srv.shutdown()
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c["choices"])
    assert text == "Two words."
    assert [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1] == "stop"
    assert chunks[-1]["usage"]["completion_tokens"] == 2


def test_parts_lists_become_text_and_images_are_dropped():
    fake = _FakeChat()
    srv, url = _start(server_mod.make_handler(fake, "", "m"))
    try:
        _post(url, {"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "What is "},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA"}},
                                         {"type": "text", "text": "this?"}]}]}).read()
    finally:
        srv.shutdown()
    assert fake.calls[0]["messages"] == [{"role": "system", "content": "Be brief."},
                                         {"role": "user", "content": "What is this?"}]
    assert fake.calls[0]["max_new"] == server_mod.DEFAULT_MAX_TOKENS


def test_with_a_key_set_a_caller_without_it_is_refused():
    srv, url = _start(server_mod.make_handler(_FakeChat(), "k" * 20, "m"))
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(url, {"messages": [{"role": "user", "content": "hi"}]})
        assert e.value.code == 401
        assert json.load(_post(url, {"messages": [{"role": "user", "content": "hi"}]}, key="k" * 20))["choices"]
        # /health stays open: it says only that the model is up
        assert urllib.request.urlopen(url + "/health", timeout=5).status == 200
    finally:
        srv.shutdown()


def test_a_failed_answer_is_an_error_not_a_dead_connection():
    class Broken(_FakeChat):
        def generate(self, *a, **k):
            raise ConnectionError("the other PC went away")
    srv, url = _start(server_mod.make_handler(Broken(), "", "m"))
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(url, {"messages": [{"role": "user", "content": "hi"}]})
        assert e.value.code == 500
        resp = _post(url, {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        events = [ln[5:].strip() for ln in resp.read().decode().splitlines() if ln.startswith("data:")]
        assert "the other PC went away" in json.loads(events[-1])["error"]["message"]
    finally:
        srv.shutdown()
