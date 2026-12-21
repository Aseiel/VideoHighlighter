"""HalfA27's going back, on a small model that OpenVINO really runs. tests/conftest.py puts a stand-in in
OpenVINO's place, so test_qwen4_split.py starts this in a process of its own:

    python tests/split27_undo.py
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openvino as ov

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.qwen4_split import dense27, node  # noqa: E402


def _adding_up():
    """A model with the 27B's two kinds of memory: a running sum (a linear layer's state) and every word so
    far (an attention memory). It answers the running sum, and the sum of the words the mask lets through."""
    op, F, I = ov.opset13, ov.Type.f32, ov.Type.i64
    par = {n: op.parameter(ov.PartialShape(s), t) for n, s, t in (
        ("inputs_embeds", [1, -1, 1], F), ("attention_mask", [1, -1], I),
        ("position_ids", [4, 1, -1], I), ("beam_idx", [-1], ov.Type.i32))}
    for n, p in par.items():
        p.set_friendly_name(n)
        p.output(0).get_tensor().set_names({n})
    zero, one = op.constant(np.array(0, np.int64)), op.constant(np.array(1, np.int64))
    name = "cache_params.past.{0}cache_params.present.{0}".format
    run = op.read_value(op.constant(np.zeros((1, 1), np.float32)), name("x.ssm.0"), F, ov.PartialShape([-1, 1]))
    new = op.add(op.gather(run, par["beam_idx"], zero), op.reduce_sum(par["inputs_embeds"], one, False))
    old = op.read_value(op.constant(np.zeros((1, 0, 1), np.float32)), name("x.key.1"), F, ov.PartialShape([1, -1, 1]))
    every = op.concat([old, par["inputs_embeds"]], 1)
    seen = op.reduce_sum(op.multiply(every, op.convert(op.unsqueeze(par["attention_mask"], op.constant(np.array(2, np.int64))), F)),
                         one, False)
    return ov.Model([op.result(op.concat([new, seen], 1))],
                    [op.assign(new, name("x.ssm.0")), op.assign(every, name("x.key.1"))], list(par.values()), "adding up")


def _half27():
    half = object.__new__(dense27.HalfA27)
    m, half.names = dense27.states_outside(_adding_up())
    half.req = ov.Core().compile_model(m, "CPU").create_infer_request()
    half.shapes = {n: [1, 1] for n in half.names}
    half.states = [{n: ov.Tensor(ov.Type.f16, ov.Shape([1, 1])) for n in half.names} for _ in (0, 1)]
    half.zeros, half.x = {n: ov.Tensor(np.zeros((1, 1), np.float16)) for n in half.names}, 0
    half.emb, half.ngram, half.pad = lambda d: [d["input"][..., None].astype(np.float32)], None, 0
    half.awake, half.lock = SimpleNamespace(working=lambda: None, waiting=lambda: None), threading.RLock()
    half._line_up()
    half.saved, half.saved_n = {}, {}
    half.reset()
    return half


def main():
    half = _half27()
    say = lambda words, past: half.forward(np.array([words], np.int64), past).ravel().tolist()  # noqa: E731
    assert half.names == ["x.ssm.0"]
    assert say([1, 2, 3], 0) == [6, 6]
    half.save()
    assert say([100], 3) == [106, 106]                      # a wrong guess
    assert say([200], 3) == [206, 206]                      # and another in its place
    assert say([4], 3) == [10, 10]                          # the right word: nothing left of either
    assert say([5], 4) == [15, 15]
    try:
        say([6], 3)                                         # only the last step can be undone
    except node.StateLost:
        pass
    else:
        raise AssertionError("went back two steps")
    assert half.restore() and say([7], 3) == [13, 13]
    half.reset()
    assert say([9], 0) == [9, 9]
    print("went back and on")


if __name__ == "__main__":
    main()
