"""What the 27B (Qwen 3.8, dense) needs of its own to run as Qwen 4's split does: both cards
reading at once, and the B580 going on with a guessed word while the A750 finishes the last one.

* :func:`own_shapes`: half B had to run layers 0-2 and part of 3 for nothing;
* :class:`HalfA27`: goes back a word without copying anything. guess.undoable, as Qwen 4 has it, stops
  OpenVINO from using its own attention memory here: 36 ms a word instead of 27.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import openvino as ov

from llm.qwen4_split.three import Awake, HalfA3, leaner
from llm.qwen4_split.node import StateLost, restore_state, save_state


def own_shapes(m):
    """Qwen 3.5 and 3.8 (the 27B): what the exporter computes once, in layers 0 and 3, and every later layer
    reads - lengths, the mask, the rotary tables - made from the inputs instead. Half B had to run layers
    0-2 and part of 3 for them: 0.6 GB of the A750 and their time, for every word, for a few lengths.
    For one text with nothing padded."""
    op, ops = ov.opset13, {o.get_friendly_name(): o for o in m.get_ordered_ops()}
    L = "__module.model.model.language_model"
    if L + ".layers.3.self_attn/aten::unsqueeze/Unsqueeze" not in ops: return m
    par = {n: p for p in m.get_parameters() for n in p.output(0).get_names()}
    k = lambda x, t=ov.Type.i64: op.constant(np.array(x), t)  # noqa: E731
    cfg = ops[L + ".layers.3.self_attn/prim::ListConstruct/SequenceMark_3"]          # batch, heads, copies, length, size
    heads = cfg.input_value(0).get_node().input_value(0).get_node().input_value(0).get_partial_shape()[1].get_length()
    copies, size = (int(np.ravel(cfg.input_value(i).get_node().get_data())[0]) for i in (1, 3))
    two = op.shape_of(par["inputs_embeds"], "i64")
    b, t = op.gather(two, k([0]), k(0)), op.gather(two, k([1]), k(0))
    all_ = op.gather(op.shape_of(par["attention_mask"], "i64"), k([1]), k(0))
    # the linear layers' length comes out of layer 0's input projection: found by what it is, not by its number
    length = next(o for o in ops.values() if o.get_type_name() == "Gather" and o.get_output_partial_shape(0) == ov.PartialShape([1])
                  and o.input_value(0).get_node().get_type_name() == "ShapeOf"
                  and o.input_value(0).get_node().input_value(0).get_node().get_friendly_name() == L + ".layers.0.linear_attn/aten::transpose/Transpose"
                  and np.ravel(o.input_value(1).get_node().get_data()).tolist() == [2])
    half = int(ops[L + ".layers.3.self_attn/aten::view/Reshape"].get_output_partial_shape(0)[3].get_length()) // 2
    where = ops[L + "/aten::where/Select"]
    yes, no = (float(np.ravel(where.input_value(i).get_node().get_data())[0]) for i in (1, 2))
    at = op.gather(par["position_ids"], k(1), k(0))                                   # [batch, words]
    here = op.unsqueeze(op.range(op.squeeze(op.subtract(all_, t), k(0)), op.squeeze(all_, k(0)), k(1), "i64"), k(1))
    seen = op.less_equal(op.unsqueeze(op.range(k(0), op.squeeze(all_, k(0)), k(1), "i64"), k(0)), here)
    seen = op.logical_and(seen, op.greater(par["attention_mask"], k([[0]])))          # 0: a wrong guess (HalfA27)
    mask = op.unsqueeze(op.select(seen, k(yes, ov.Type.f32), k(no, ov.Type.f32)), k([0, 1]))
    freq = ops[L + ".rotary_emb/aten::to/Convert"].get_data().reshape(1, 1, -1).astype(np.float32)
    angle = op.multiply(op.convert(op.unsqueeze(at, k(2)), ov.Type.f32), op.constant(freq))
    angle = op.unsqueeze(op.concat([angle, angle], 2), k(1))
    new = {L + ".layers.3.self_attn/aten::unsqueeze/Unsqueeze": op.cos(angle),
           L + ".layers.3.self_attn/aten::unsqueeze/Unsqueeze_1": op.sin(angle),
           L + ".layers.0.linear_attn/prim::ListConstruct/SequenceMark_5": op.concat([b, t, k([-1])], 0),
           L + ".layers.3.self_attn/prim::ListUnpack/Concat": k([half, -1], ov.Type.i32),
           L + ".layers.3.self_attn/prim::ListConstruct/SequenceMark_3": op.concat([b, k([heads, copies]), all_, k([size])], 0),
           L + "/aten::where/Select": mask,
           length.get_friendly_name(): t}
    for n, v in new.items():
        for u in list(ops[n].output(0).get_target_inputs()):
            u.replace_source_output(v.output(0))
    m.validate_nodes_and_infer_types()
    return m


def states_outside(m):
    """The linear layers' running states as inputs and outputs, not kept inside the model: whoever runs it
    swaps two sets of buffers, and going back a word is not swapping them (HalfA27). Returns the names."""
    op, names = ov.opset13, []
    assigns, pars, outs = {a.get_variable_id(): a for a in m.get_sinks()}, list(m.get_parameters()), list(m.get_results())
    for o in m.get_ordered_ops():
        if o.get_type_name() != "ReadValue" or not any(x in o.get_variable_id() for x in (".conv.", ".ssm.")): continue
        vid = o.get_variable_id(); n = vid.split("cache_params.present")[0].replace("cache_params.past.", "")
        p = op.parameter(ov.PartialShape([1] + [d.get_length() for d in list(o.get_output_partial_shape(0))[1:]]), ov.Type.f16)
        p.set_friendly_name("in." + n); p.output(0).get_tensor().set_names({"in." + n})
        x = op.convert(p, ov.Type.f32)                          # the card works in half precision anyway
        for u in list(o.output(0).get_target_inputs()):
            g = u.get_node()                                    # past the beams' reordering: there is one text
            for t in list(g.output(0).get_target_inputs()) if g.get_type_name() == "Gather" else [u]: t.replace_source_output(x.output(0))
        r = op.result(op.convert(op.reshape(assigns.pop(vid).input_value(0), op.constant(np.array(list(p.get_output_shape(0)), np.int64)), False), ov.Type.f16))
        r.output(0).get_tensor().set_names({"out." + n})
        pars.append(p); outs.append(r); names.append(n)
    return ov.Model(outs, list(assigns.values()), pars, m.get_friendly_name()), names


class HalfA27(HalfA3):
    """Layers 0..last in one piece on the card. A wrong guess is undone by going on from before it: its
    place in the attention memory stays, masked out, and the running states come from the other buffers."""

    def __init__(self, model_dir: str, last: int, device: str):
        from llm.ov_split import load_half
        core, t = ov.Core(), time.time()
        self.emb = core.compile_model(os.path.join(model_dir, "openvino_text_embeddings_model.xml"), "CPU")
        self.ngram, self.pad = None, 0
        m, self.names = states_outside(load_half(os.path.join(model_dir, "openvino_language_model.xml"), last, "a",
                                                 core, own_shapes))
        self.req = core.compile_model(leaner(m), device).create_infer_request()
        self.shapes = {n: list(p.get_shape()) for p in m.get_parameters() for n in [p.get_friendly_name()[3:]] if n in self.names}
        new = (lambda s: ov.Tensor(ov.Type.f16, ov.Shape(s))) if device == "CPU" else (
            lambda s: card.create_tensor(ov.Type.f16, ov.Shape(s), {}))
        card = None if device == "CPU" else core.get_default_context(device)
        # [x]: after the last step, [1 - x]: before it
        self.states, self.x = [{n: new(s) for n, s in self.shapes.items()} for _ in (0, 1)], 0
        self.zeros = {n: ov.Tensor(np.zeros(s, np.float16)) for n, s in self.shapes.items()}
        self.awake, self.lock = Awake(core, device), threading.RLock()
        self._line_up()
        self.saved, self.saved_n = {}, {}
        self.warm = {"ticks": 0, "last_ms": 0.0, "slow": 0, "slowest_ms": 0.0}
        self.reset()
        self.used = time.time()
        print(f"half A: layers 0-{last} on {device} in {time.time() - t:.0f} s", flush=True)
        threading.Thread(target=self._keep_warm3, daemon=True).start()

    def _put(self, states: dict) -> None:
        for n, x in states.items():
            self.states[self.x][n].copy_from(x)

    def reset(self) -> None:
        with self.lock:
            self.req.reset_state()
            self._put(self.zeros)
            self.places = np.zeros((1, 0), np.int64)    # of the attention memory: 1 a word of the text, 0 a wrong guess
            self.history = np.full((1, 2), self.pad, np.int64)
            self.n, self.before, self.after = 0, None, {0: self.history}

    def save(self, slot: int = 0) -> int:
        with self.lock:
            own = {}
            for n, x in self.states[self.x].items():
                own[n] = ov.Tensor(ov.Type.f16, ov.Shape(self.shapes[n]))
                x.copy_to(own[n])
            memory = save_state(self.req)
            self.saved[slot], self.saved_n[slot] = (memory, own, self.places), self.n
            return sum(t.byte_size for s in (memory, own) for t in s.values())

    def restore(self, slot: int = 0) -> bool:
        with self.lock:
            if slot not in self.saved:
                return False
            memory, own, places = self.saved[slot]
            if not restore_state(self.req, memory):
                self.reset()
                return False
            self._put(own)
            self.places, self.n, self.before = places, self.saved_n[slot], None
            self.after = {self.n: self.history}
            return True

    def _run(self, ids: np.ndarray, past: int, got: tuple | None = None, mine: int = -1) -> np.ndarray:
        t, t0 = ids.shape[1], time.perf_counter()
        self.awake.working()
        with self.lock:
            if mine in self.dropped:
                raise StateLost("a wrong guess, dropped before it began")
            undo = self.before is not None and past == self.before[0]       # the last step was a wrong guess
            if past != self.n and not undo:
                raise StateLost(f"state holds {self.n} tokens, not {past}")
            places, source = self.places, self.x
            if undo:
                places, source = places.copy(), 1 - self.x
                places[0, self.before[1]:] = 0
            self.used = time.time()
            self.n, self.before = -1, None              # a step that fails leaves no state to go on from
            now = np.concatenate([places, np.ones((1, t), np.int64)], 1)
            feed = {"inputs_embeds": (got[1] if got else self._fetch(ids, self.history))["inputs_embeds"],
                    "attention_mask": ov.Tensor(now),
                    "position_ids": ov.Tensor(np.ascontiguousarray(
                        np.arange(past, past + t, dtype=np.int64)[None, None, :].repeat(4, axis=0))),
                    "beam_idx": ov.Tensor(np.zeros((1,), np.int32))}
            for k, v in feed.items():
                self.req.set_tensor(k, v)
            for n in self.names:
                self.req.set_tensor("in." + n, self.states[source][n])
                self.req.set_tensor("out." + n, self.states[1 - source][n])
            self.req.start_async()
            self.req.wait()
            self.x, self.places = 1 - source, now
            self.n, self.before = past + t, (past, places.shape[1])
            h = np.array(self.req.get_output_tensor(0).data, dtype=np.float32 if t == 1 else np.float16)
            with self.turn:
                self.after.setdefault(self.n, self.history)
            if t == 1:
                self.awake.waiting()
                self.ms["run"] = self.ms["run"][-99:] + [(time.perf_counter() - t0) * 1000]
            return h
