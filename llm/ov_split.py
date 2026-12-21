"""Cut an OpenVINO language model in two, so one half runs on one PC's GPU and
the other half on another PC's.

OpenVINO GenAI spreads a model over several GPUs only inside one computer; this
does it across machines, the way llama.cpp's RPC does for GGUF files. Measured
2026-12-04 with OpenVINO/Qwen3.8-27B-int4-ov (14.9 GB, too big for either card
alone): layers 0..52 on an Arc B580 (12 GB) in one PC, the rest on an Arc A750
(8 GB) in the other, joined over the home network - 14.2 tokens a second, first
word in 0.17 s, the same text as the whole model. The same model on the B580
with the rest in that PC's RAM (GenAI HETERO) ran 0.9; llama.cpp's own two-GPU
split of the GGUF ran 4.2 (SYCL) and 2.9 (Vulkan).

Built for Qwen3.8 (64 layers: 48 Gated-DeltaNet + 16 full attention, 128 state
variables), but nothing here is specific to it beyond the layer naming
(``...layers.<k>...``) that the Optimum exporter produces.

The cut is made when the model is read - no second copy of the weights on
disk. Both halves keep the whole model's inputs, so they are fed exactly what
the whole model would be (mask, positions, beam index); half B receives the
hidden state through the ``inputs_embeds`` input, which has the same shape.

    half_a = load_half(xml, cut_after=52, half="a")   # layers 0..52 -> hidden
    half_b = load_half(xml, cut_after=52, half="b")   # hidden -> layers 53.. -> logits

Each half keeps only the state variables (KV cache, conv/ssm state) that its
own layers read, so running A then B on every step is the same computation as
the whole model. The rest is in :mod:`llm.ov_split_node` (half A, served on the
LAN), :mod:`llm.ov_split_chat` (half B and the word-by-word loop) and
:mod:`llm.ov_split_server` (an OpenAI-style endpoint the app's LM Studio
backend can use). How to run it: docs/SPLIT-LLM.md.
"""
from __future__ import annotations

import collections
import re

import openvino as ov

_LAYER = re.compile(r"layers\.(\d+)[./]")


def _layer_of(node) -> int | None:
    m = _LAYER.search(node.get_friendly_name())
    return int(m.group(1)) if m else None


def _read_variables(outputs) -> set:
    """Ids of the state variables whose ReadValue the given outputs depend on.

    A half must own exactly the states it reads. Guessing each state's layer
    from the name above its Assign put 7 of Qwen3.8's 128 in the wrong half
    ("ReadValue ... doesn't have sibling output" when compiling half B)."""
    # Keyed by the node's unique name, not id(): the Python wrappers are
    # short-lived and a new one can reuse a dead one's id, which ended the
    # walk early (found 0 states) in the first version.
    seen, ids = set(), set()
    queue = collections.deque(o.get_node() for o in outputs)
    while queue:
        n = queue.popleft()
        key = n.get_name()
        if key in seen:
            continue
        seen.add(key)
        if n.get_type_name() == "ReadValue":
            ids.add(n.get_variable_id())
        for i in range(n.get_input_size()):
            queue.append(n.input_value(i).get_node())
    return ids


def _cut_output(model, cut_after: int):
    """The hidden state leaving layer ``cut_after``: the output that the next
    layer's ops consume and that no later-layer op produces."""
    nxt = cut_after + 1
    best = None
    for op in model.get_ordered_ops():
        if _layer_of(op) != cut_after:
            continue
        for out in op.outputs():
            users = [t.get_node() for t in out.get_target_inputs()]
            if any(_layer_of(u) == nxt for u in users) and out.get_partial_shape().rank.get_length() == 3:
                best = out           # the last such output in order is the residual
    if best is None:
        raise ValueError(f"no output of layer {cut_after} feeds layer {nxt}")
    return best


def _last_position_only(model) -> None:
    """Make the output layer score only the last position.

    The exported model scores every position: for a ~1,700-token prompt that is
    a [1, 1700, 248320] float32 tensor, ~1.7 GB, which OpenVINO keeps allocated
    on the GPU afterwards - an 8 GB card overflowed and every later word ran
    from shared memory (0.6 s each instead of ~0.05). Only the last position's
    scores are ever used, so slice the hidden state before the output MatMul."""
    node = model.get_results()[0].input_value(0).get_node()
    while node.get_type_name() != "MatMul":
        node = node.input_value(0).get_node()
    x = node.input_value(0)
    last = ov.opset13.slice(x, ov.opset13.constant([-1], ov.Type.i64), ov.opset13.constant([2**62], ov.Type.i64),
                            ov.opset13.constant([1], ov.Type.i64), ov.opset13.constant([1], ov.Type.i64))
    node.input(0).replace_source_output(last.output(0))
    model.validate_nodes_and_infer_types()


def num_layers(model) -> int:
    return 1 + max(k for k in (_layer_of(op) for op in model.get_ordered_ops()) if k is not None)


def layer_weight_bytes(model) -> dict:
    """Bytes of constants used by each layer - to choose a cut that fits each card."""
    out = collections.Counter()
    for op in model.get_ordered_ops():
        if op.get_type_name() != "Constant":
            continue
        k = _layer_of(op)                            # weights are named after their layer
        if k is None:                                # else: the layer of the first user
            for t in op.output(0).get_target_inputs():
                k = _layer_of(t.get_node())
                if k is not None:
                    break
        out[k if k is not None else -1] += op.get_byte_size()
    return dict(out)


def suggest_cut(weights: dict, free_gb: float, spare_gb: float = 1.1) -> int:
    """The last layer half A can hold: layers are added from 0 while their
    weights fit the first card's free memory (what the desktop and other
    programs leave - not the card's size) minus ``spare_gb`` for the state,
    the compiled kernels and the activations. Measured 2026-12-04 on a 12 GB
    B580 with ~10.5 GB free: layers 0-48 (9.3 GB) ran at 14.6 tokens a second,
    0-52 spilled and ran at 2.4. ``weights`` is :func:`layer_weight_bytes`."""
    room = (free_gb - spare_gb) * 1024 ** 3
    used, cut = 0, -1
    for k in sorted(k for k in weights if k >= 0):
        used += weights[k]
        if used > room:
            break
        cut = k
    if cut < 0:
        raise ValueError(f"not even layer 0 fits in {free_gb} GB free")
    return cut


def load_whole(xml: str, core=None):
    """The whole model, scoring only the last position - for a model that fits
    one card, and the baseline the split is measured against."""
    m = (core or ov.Core()).read_model(xml)
    _last_position_only(m)
    return m


def load_half(xml: str, cut_after: int, half: str, core=None, change=None):
    """Read the model and return half ``"a"`` (inputs -> hidden after layer
    ``cut_after``) or half ``"b"`` (hidden -> logits). ``change`` is applied to
    the whole model before the cut (:func:`llm.qwen4_split.dense27.own_shapes`)."""
    if half not in ("a", "b"):
        raise ValueError("half is 'a' or 'b'")
    core = core or ov.Core()
    m = core.read_model(xml)
    m = change(m) if change else m
    params = list(m.get_parameters())
    by_name = {p.get_friendly_name(): p for p in params}
    cut = _cut_output(m, cut_after)
    sinks = m.get_sinks()
    if half == "a":
        res = ov.opset13.result(cut)
        res.get_output_tensor(0).set_names({"hidden_states"})
        used = _read_variables([res.output(0)])
        mine = [s for s in sinks if s.get_variable_id() in used]
        return ov.Model([res], mine, params, f"half_a_0_{cut_after}")
    emb = by_name.get("inputs_embeds") or next(p for p in params if "embeds" in p.get_friendly_name())
    for target in list(cut.get_target_inputs()):
        target.replace_source_output(emb.output(0))
    results = list(m.get_results())
    used = _read_variables([r.output(0) for r in results])
    mine = [s for s in sinks if s.get_variable_id() in used]
    half_b = ov.Model(results, mine, params, f"half_b_{cut_after + 1}_end")
    _last_position_only(half_b)
    return half_b
