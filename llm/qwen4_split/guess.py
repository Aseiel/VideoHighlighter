"""Both cards at work while Qwen 4's split writes.

Writing, the two halves took turns: the B580 PC ~27 ms, then the A750 ~20, for every word. Now the
B580 PC goes on with a guess of the next word while the A750 finishes this one. A right guess hides the
shorter half's time; a wrong one is undone there and costs one step of the B580 PC.

* :class:`Helper` guesses: the model's own small draft head (MTP), on this PC's processor;
* :func:`undoable` lets half A go back one step: attention memories are cut to a length, the linear
  layers' running states are kept twice. ~2 ms a word on the B580, and the same numbers bit for bit.

What is written does not depend on the guesses: the model itself picks every word, as before.
"""
from __future__ import annotations

import os
import re

import numpy as np
import openvino as ov

op = ov.opset13
WORDS = 40000       # how many words the helper may guess (:func:`common_words`): 94% of English, 96% of
#                     code, 77% of Polish. All 248,320 take 17 ms on the processor, 32,000 took 1.8
_LATIN = re.compile("[\x00-\x7fąćęłńóśźżĄĆĘŁŃÓŚŹŻ–—’‘“”…•°]+")


def common_words(tok) -> np.ndarray:
    """Numbers of the words in Latin letters, the commonest first (the tokenizer numbers them so), and
    every one with a Polish letter."""
    text = tok.batch_decode([[i] for i in range(len(tok))])
    latin = [i for i, t in enumerate(text) if _LATIN.fullmatch(t)]
    polish = [i for i in latin if re.search("[ąćęłńśźż]", text[i])]
    return np.union1d(latin[:WORDS - len(polish)], polish).astype(np.int64)


def likely(row: np.ndarray, temperature: float) -> tuple:
    """(word numbers, their log-probabilities) to draw from: top-p 0.9 over the top 64."""
    # nothing 12 temperatures below the best can be drawn; sorting out all 248,000 took 3x as long
    top = np.flatnonzero(row >= row.max() - 12 * temperature)
    if len(top) > 64:
        top = top[np.argpartition(row[top], -64)[-64:]]
    z = row[top] / temperature
    p = np.exp(z - z.max())
    p /= p.sum()
    order = np.argsort(-p)
    keep = order[: int(np.searchsorted(np.cumsum(p[order]), 0.9)) + 1]
    return top[keep], np.log(p[keep])


def undoable(m):
    """The model with three more inputs: ``keep_tokens`` / ``keep_blocks`` (how much of the attention
    memories counts) and ``pick`` (1: go on after the last step, 0: from before it)."""
    k = lambda x: op.constant(np.array([x], np.int64))  # noqa: E731
    ps = []
    for name in ("keep_tokens", "keep_blocks", "pick"):
        p = op.parameter(ov.PartialShape([1]), ov.Type.i64)
        p.set_friendly_name(name)
        p.output(0).get_tensor().set_names({name})
        ps.append(p)
    assigns, sinks = {a.get_variable_id(): a for a in m.get_sinks()}, []
    for o in list(m.get_ordered_ops()):
        if o.get_type_name() != "ReadValue":
            continue
        vid = o.get_variable_id()
        v, a = vid.split("cache_params.present")[0], assigns[vid]
        axis = 2 if ".key." in v or ".value." in v else 1 if ".block_index_key." in v else None
        if axis is not None:
            src = o.output(0)
            us = list(src.get_target_inputs())
            if len(us) == 1 and us[0].get_node().get_type_name() == "Gather":
                src = us[0].get_node().output(0)
            us = list(src.get_target_inputs())
            cut = op.slice(src, k(0), ps[0] if axis == 2 else ps[1], k(1), k(axis))
            for u in us:
                u.replace_source_output(cut.output(0))
            sinks.append(a)
            continue
        init, us = o.input_value(0), list(o.output(0).get_target_inputs())
        dims = [-1] + [d.get_length() if d.is_static else -1 for d in list(o.get_output_partial_shape(0))[1:]]
        two = op.read_value(op.concat([init, init], 0), "two." + vid, o.get_output_element_type(0), ov.PartialShape(dims))
        now = op.gather(two, ps[2], op.constant(np.array(0, np.int64)))
        for u in us:
            u.replace_source_output(now.output(0))
        sinks.append(op.assign(op.concat([now.output(0), a.input_value(0)], 0), "two." + vid))
    return ov.Model(list(m.get_results()), sinks, list(m.get_parameters()) + ps, m.get_friendly_name())


def with_streams(m):
    """Half B also hands out what its last layer made of the last word: the helper starts from it."""
    # the 27B has one stream: its last layer's, before the final norm
    o = next(x for x in m.get_ordered_ops() if x.get_friendly_name().endswith(
        ("hyper_connection_mixer.hc_norm/aten::reshape/Reshape", "language_model.norm/aten::pow/Power")))
    k = lambda x: op.constant(np.array([x], np.int64))  # noqa: E731
    last = op.slice(o.input_value(0), k(-1), k(np.iinfo(np.int64).max), k(1), k(1))
    return ov.Model(list(m.get_results()) + [op.result(last)], list(m.get_sinks()), list(m.get_parameters()),
                    m.get_friendly_name())


def _load_mtp(core, d):
    """OpenVINO 2027.0 fails on the helper's empty index memory as it ships: a length of 0 must not be
    known beforehand (shape(beam)[0] - shape(beam)[0])."""
    m = core.read_model(os.path.join(d, "openvino_mtp_model.xml"))
    beam = next(p for p in m.get_parameters() if p.get_friendly_name() == "beam_idx")
    for o in m.get_ordered_ops():
        if o.get_type_name() != "ReadValue" or not o.get_input_size():
            continue
        dims = [0 if x.is_dynamic else x.get_length() for x in list(o.input_value(0).get_partial_shape())[1:]]
        b = op.shape_of(beam, "i64")
        zero = op.subtract(b, b)
        parts = [b] + [zero if x == 0 else op.constant(np.array([x], np.int64)) for x in dims]
        o.input(0).replace_source_output(
            op.broadcast(op.constant(np.array(0, np.float32)), op.concat(parts, 0)).output(0))
    m.validate_nodes_and_infer_types()
    return m


class Helper:
    """Guesses the word after the next from the last layer's streams and the word just picked. It reads
    nothing of the prompt: with all of it 62% of the guesses were right, with its last 4 words 57%."""

    def __init__(self, core, d: str, words: np.ndarray, threads: int = 4):
        self.words = words
        cpu = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"}
        self.emb = core.compile_model(os.path.join(d, "openvino_text_embeddings_model.xml"), "CPU", cpu).create_infer_request()
        self.mtp = core.compile_model(_load_mtp(core, d), "CPU", cpu).create_infer_request()
        m = core.read_model(os.path.join(d, "openvino_language_model.xml"))
        out = next(o for o in m.get_ordered_ops() if o.get_friendly_name().endswith("lm_head/ov_ext::linear/MatMul"))
        rows = op.gather(out.input_value(1), op.constant(words), op.constant(np.array(0, np.int64)))
        w = np.array(core.compile_model(ov.Model([op.result(rows)], [], "words"), "CPU")([])[0], np.float32)
        del m
        scale = np.abs(w).max(1, keepdims=True) / 127
        p = op.parameter(ov.PartialShape([-1, -1, w.shape[1]]), ov.Type.f32)
        c = op.multiply(op.convert(op.constant(np.round(w / scale).astype(np.int8)), ov.Type.f32),
                        op.constant(scale.astype(np.float32)))
        self.out = core.compile_model(ov.Model([op.result(op.matmul(p, c, False, True))], [p], "common words"),
                                      "CPU", cpu).create_infer_request()
        places = next(i for i in self.mtp.model_inputs if "position_ids" in i.get_names()).get_partial_shape()
        self.place = (4, 1, 1) if places.rank.get_length() == 3 else (1, 1)      # Qwen 4's, the 27B's
        self.reset()

    def reset(self) -> None:
        self.mtp.reset_state()
        self.n = 0

    def guess(self, streams: np.ndarray, word: int, temperature: float, noise: np.ndarray) -> int:
        e = self.emb.infer({"input": np.array([[word]], np.int64)})[0].astype(np.float32)
        r = self.mtp.infer({"hidden_states": streams, "inputs_embeds": e,
                            "attention_mask": np.ones((1, self.n + 1), np.int64),
                            "position_ids": np.full(self.place, self.n, np.int64),
                            "beam_idx": np.zeros((1,), np.int32)})
        self.n += 1
        row = self.out.infer([np.array(r["last_hidden_state"])[:, -1:]])[0][0, -1]
        if temperature <= 0:
            return int(self.words[row.argmax()])
        at, logp = likely(row, temperature)
        return int(self.words[at[(logp + noise[at]).argmax()]])     # with the luck the model itself will draw with
