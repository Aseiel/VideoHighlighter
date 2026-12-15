"""Experts in RAM for an OpenVINO mixture-of-experts model - llama.cpp's
``-ncmoe`` done by hand.

OpenVINO places whole layers on a device; it has no way to keep only a layer's
expert tables in RAM. Qwen3.6-35B-A3B's 18 GB do not fit the B580's 12 GB, and
moving whole layers to the CPU crawled (HETERO GPU+CPU, 0.4 tok/s).
Here the graph is cut *inside* the layers instead:

    GPU  layers 0..W-1 whole, + layer W up to its MoE block
    CPU  layer W's MoE block (router, shared expert, the 256 experts) + residual
    GPU  layer W+1 up to its MoE block
    CPU  layer W+1's MoE block ...
    GPU  final norm + output

Each expert block is ~0.4 GB of the layer's 0.408 GB, so the GPU pieces of the
offloaded layers are tiny; the CPU computes only the 8 chosen experts
(``GatherMatmul``). The price is a GPU -> CPU -> GPU hop per offloaded layer.

Shared tensors - attention mask, rotary tables, shape values, the zeroed routing
buffer - are built by the exporter under layer 0/3 names, from the cache of
layer 3. They are computed once per step by the first GPU piece and handed to
the later pieces as inputs ("globals"), so no piece recomputes layers 0-3.

    lm = OffloadedLM(r"models\\Qwen3.6-35B-A3B-int4-ov", whole=25)
    lm.reset(); logits = lm.step(input_ids, past=0)
"""
from __future__ import annotations

import collections
import json
import os
import re
import time

import numpy as np
import openvino as ov

_LAYER = re.compile(r"layers\.(\d+)[./]")
_VAR = re.compile(r"\.(key|value|conv|ssm|block_index_key|incomplete_index_key|incomplete_index_rope|ple_conv)\.(\d+)")
# inputs any piece may read; Qwen 4's n-gram embeddings come from their own model
BASE = ("attention_mask", "position_ids", "beam_idx", "ngram_embeddings")


def _layer_of(node) -> int | None:
    m = _LAYER.search(node.get_friendly_name())
    return int(m.group(1)) if m else None


def _key(out) -> str:
    return f"{out.get_node().get_friendly_name()}:{out.get_index()}"


def var_layers(model_dir: str, names=()) -> dict:
    """Which decoder layer each state variable kind/index belongs to. Variables are
    numbered per kind: ssm.23 is the 24th linear-attention layer, key.7 the 8th
    attention one (config ``layer_types``; Qwen 4's "indexed_attention" layers also
    keep the indexer's caches). Qwen 4's per-layer n-gram block (``ple``) keeps a
    conv state; its layer is read off the graph's op ``names``."""
    cfg = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
    types = (cfg.get("text_config") or cfg)["layer_types"]
    lin = [i for i, t in enumerate(types) if t == "linear_attention"]
    att = [i for i, t in enumerate(types) if t != "linear_attention"]
    ple = sorted({int(m.group(1)) for n in names for m in [re.search(r"layers\.(\d+)\.ple[./]", n)] if m})
    return {"conv": lin, "ssm": lin, "key": att, "value": att, "block_index_key": att,
            "incomplete_index_key": att, "incomplete_index_rope": att, "ple_conv": ple}


def _own_vars(model: ov.Model, layers: set, vmap: dict) -> set:
    out = set()
    for s in model.get_sinks():
        vid = s.get_variable_id()
        m = _VAR.search(vid)
        if m and vmap[m.group(1)][int(m.group(2))] in layers:
            out.add(vid)
    return out


def _piece(src: ov.Model, name: str, layers: set, inputs: list, outputs: list, allowed: set,
           vmap: dict, globals_ok: bool = True, states: bool = True):
    """Cut a piece out of a clone of ``src``: ``inputs`` (tensor keys) become
    parameters, ``outputs`` results. Walking up from the outputs (and the piece's
    own state writes), any tensor that depends on another layer, another layer's
    state, or a parameter not in ``allowed`` is cut too and returned as a global
    the piece needs fed. Returns (model, globals)."""
    m = src.clone()
    ops = {op.get_friendly_name(): op for op in m.get_ordered_ops()}

    def tensor(k):
        n, i = k.rsplit(":", 1)
        return ops[n].output(int(i))

    own = _own_vars(m, layers, vmap) if states else set()   # an MoE block keeps no state
    bnd = set(inputs)
    # A state's initial value is zeros broadcast to a shape whose batch comes from
    # inputs_embeds. Passed between pieces that is up to 2 MB a layer every word, so
    # each piece builds its own, with the batch taken from beam_idx (every piece has
    # it). A plain constant does not work: the CPU plugin then starts the state with
    # batch 0 ("Concat ... {0,8192,4}").
    beam = next(p for p in m.get_parameters() if p.get_friendly_name() == "beam_idx")
    for op in m.get_ordered_ops():
        if op.get_type_name() == "ReadValue" and op.get_variable_id() in own and op.get_input_size():
            init = op.input_value(0)
            b = init.get_node()
            if b.get_type_name() == "Broadcast" and b.input_value(0).get_node().get_type_name() == "Constant" \
                    and not np.any(b.input_value(0).get_node().get_data()):
                ps = init.get_partial_shape()
                if ps[0].is_static or not all(d.is_static for d in list(ps)[1:]):
                    continue
                rest = ov.opset13.constant(np.array([d.get_length() for d in list(ps)[1:]], dtype=np.int64))
                shape = ov.opset13.concat([ov.opset13.shape_of(beam, "i64"), rest], 0)
                z = ov.opset13.broadcast(b.input_value(0), shape)
                op.input(0).replace_source_output(z.output(0))
    memo = {}          # node -> (depends on something foreign, depends on something of this piece)

    def deps(node) -> tuple:                       # iterative: graphs are deep
        stack = [node]
        while stack:
            n = stack[-1]
            nm = n.get_name()
            if nm in memo:
                stack.pop()
                continue
            t = n.get_type_name()
            lay = _layer_of(n)
            if t == "Constant":
                memo[nm] = (False, False)
            elif t == "Parameter":
                memo[nm] = (n.get_friendly_name() not in allowed, False)
            elif t == "ReadValue":
                # another layer's state is foreign; the piece's own is local, even though
                # its initial value is shaped from inputs_embeds (that input gets cut)
                memo[nm] = (False, True) if n.get_variable_id() in own else (True, False)
            elif lay is not None and lay not in layers:
                memo[nm] = (True, False)
            else:
                ins = [n.input_value(i) for i in range(n.get_input_size())]
                pend = [v.get_node() for v in ins if _key(v) not in bnd and v.get_node().get_name() not in memo]
                if pend:
                    stack.extend(pend)
                    continue
                sub = [memo[v.get_node().get_name()] for v in ins if _key(v) not in bnd]
                memo[nm] = (any(f for f, _ in sub),
                            lay is not None or any(lo for _, lo in sub) or any(_key(v) in bnd for v in ins))
            stack.pop()
        return memo[node.get_name()]

    def include(p) -> bool:
        """Walk into producer ``p``? Yes for this piece's layers, for unnamed helpers that
        touch this piece's data (a GDN Loop mixes its layer's state with shared shapes),
        and for anything built only from allowed inputs. Cut where it is purely foreign."""
        if _layer_of(p) in layers or p.get_type_name() == "Constant":
            return True
        if _layer_of(p) is not None:
            return False
        f, lo = deps(p)
        return lo or not f

    sinks = [s for s in m.get_sinks() if s.get_variable_id() in own]
    cut, seen = [], set()
    queue = collections.deque([tensor(k).get_node() for k in outputs] + list(sinks))
    while queue:
        n = queue.popleft()
        if n.get_name() in seen:
            continue
        seen.add(n.get_name())
        for i in range(n.get_input_size()):
            src_out = n.input_value(i)
            k = _key(src_out)
            if k in bnd or k in cut:
                continue
            p = src_out.get_node()
            if include(p):
                queue.append(p)
            else:
                cut.append(k)
    if cut and not globals_ok:
        raise ValueError(f"{name}: needs tensors it cannot compute: {cut[:5]}")

    params = []
    for k in list(inputs) + cut:
        t = tensor(k)
        p = ov.opset13.parameter(t.get_partial_shape(), t.get_element_type())
        p.set_friendly_name(k)
        p.output(0).get_tensor().set_names({k})
        for ti in list(t.get_target_inputs()):
            ti.replace_source_output(p.output(0))
        params.append(p)
    results = []
    for k in outputs:
        t = tensor(k)
        r = ov.opset13.result(t)
        t.get_tensor().set_names({k})
        results.append(r)
    # original parameters the piece still reads
    reached, seen = set(), set()
    queue = collections.deque(results + sinks)
    while queue:
        n = queue.popleft()
        if n.get_name() in seen:
            continue
        seen.add(n.get_name())
        if n.get_type_name() == "Parameter" and n.get_friendly_name() in allowed:
            reached.add(n.get_friendly_name())
        if n.get_type_name() == "ReadValue" and n.get_variable_id() not in own:
            raise ValueError(f"{name}: still reads another layer's state {n.get_variable_id()}")
        for i in range(n.get_input_size()):
            queue.append(n.input_value(i).get_node())
    orig = [p for p in m.get_parameters() if p.get_friendly_name() in reached]
    return ov.Model(results, sinks, params + orig, name), cut


def build(xml: str, model_dir: str, whole: int, core: ov.Core | None = None, last: int | None = None):
    """The pieces, in running order: [(name, kind 'gpu'|'cpu', model, inputs, outputs)].
    Layers 0..whole-1 stay whole on the GPU; layers whole..last have their MoE block
    on the CPU."""
    core = core or ov.Core()
    src = core.read_model(xml)
    ops = {op.get_friendly_name(): op for op in src.get_ordered_ops()}
    vmap = var_layers(model_dir, ops)
    n_layers = len(vmap["conv"]) + len(vmap["key"])
    last = n_layers - 1 if last is None else last

    def find(suffix: str) -> str:
        hits = [n for n in ops if n.endswith(suffix)]
        if len(hits) != 1:
            raise ValueError(f"{suffix}: {len(hits)} matches")
        return f"{hits[0]}:0"

    def feeding(suffix: str) -> str:
        """The tensor going into the op whose name ends with ``suffix``."""
        return _key(ops[find(suffix)[:-2]].input_value(0))

    logits = _key(src.get_results()[0].input_value(0))
    if any(".mlp_hyper_connection" in n for n in ops):
        # Qwen 4: the residual is 4 streams side by side (8192 wide), kept as a chain
        # of unnamed Adds; each block reads it through its own "hyper connection" and
        # adds its output back. resid(k): the stream after layer k's attention, which
        # layer k's MoE block reads; h_out(k): after its MoE block. The CPU piece also
        # runs the MoE block's small hyper connection, so one tensor goes each way.
        hc = "hc_norm/aten::reshape/Reshape"
        resid = lambda k: feeding(f"layers.{k}.mlp_hyper_connection.{hc}")       # noqa: E731
        h_out = lambda k: feeding(f"layers.{k + 1}.attn_hyper_connection.{hc}" if k + 1 < n_layers
                                  else f"hyper_connection_mixer.{hc}")            # noqa: E731
        at = lambda k: [resid(k)]                                                 # noqa: E731
    else:
        resid = lambda k: find(f"layers.{k}/aten::add/Add")                     # noqa: E731
        h_out = lambda k: find(f"layers.{k}/aten::add/Add_1")                   # noqa: E731
        at = lambda k: [resid(k), find(f"layers.{k}.post_attention_layernorm/aten::mul/Multiply_1")]  # noqa: E731

    later, globals_ = [], []
    for k in range(whole, last + 1):
        if k > whole:                         # the GPU part of layer k: attention (+ norm)
            later.append((f"gpu{k}", "gpu", {k}, [h_out(k - 1)], at(k)))
        later.append((f"cpu{k}", "cpu", {k}, at(k), [h_out(k)]))
    if last == n_layers - 1:                  # a shorter stack (tests) ends at h_out(last)
        later.append(("tail", "gpu", set(), [h_out(last)], [logits]))
    pieces = []
    for name, kind, layers, ins, outs in later:
        model, cut = _piece(src, name, layers, ins, outs, set(BASE), vmap, states=kind == "gpu")
        for c in cut:
            if c not in globals_:
                globals_.append(c)
        pieces.append((name, kind, model, _inputs(model), outs))
    head, _ = _piece(src, "gpu0", set(range(whole + 1)), [], at(whole) + globals_,
                     set(BASE) | {"inputs_embeds"}, vmap, globals_ok=False)
    return [("gpu0", "gpu", head, _inputs(head), at(whole) + globals_)] + pieces, globals_


def _inputs(model: ov.Model) -> list:
    """The names a piece must be fed: its cut-in tensors and the original inputs it
    still reads (beam_idx - left out, OpenVINO ran it empty and the states came out
    with batch 0)."""
    return [p.output(0).get_any_name() for p in model.get_parameters()]


class OffloadedLM:
    """Run the pieces: GPU ones on ``gpu``, the MoE blocks on ``cpu``."""

    def __init__(self, model_dir: str, whole: int, gpu: str = "GPU", cpu: str = "CPU",
                 cache: str | None = None, cpu_config: dict | None = None, verbose: bool = True):
        core = ov.Core()
        if cache:
            core.set_property({"CACHE_DIR": cache})
        t = time.time()
        pieces, self.globals = build(os.path.join(model_dir, "openvino_language_model.xml"), model_dir, whole, core)
        if verbose:
            print(f"{len(pieces)} pieces, {len(self.globals)} shared tensors, cut in {time.time() - t:.0f} s", flush=True)
        self.emb = core.compile_model(os.path.join(model_dir, "openvino_text_embeddings_model.xml"), "CPU")
        # Qwen 4: hashed 2- and 3-gram lookups into a 20 GB int8 table, on the CPU (the
        # weights stay memory-mapped; a word reads 16 rows). It keeps the last two
        # token ids; the start is padded with the end-of-text id, as the graph assumes.
        ng = os.path.join(model_dir, "openvino_ngram_embeddings_model.xml")
        self.ngram = core.compile_model(ng, "CPU") if os.path.exists(ng) else None
        cfg = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
        self.pad = (cfg.get("text_config") or cfg).get("eos_token_id", 0)
        self.history = None
        self.runs = []
        for name, kind, model, ins, outs in pieces:
            t = time.time()
            cm = core.compile_model(model, gpu if kind == "gpu" else cpu,
                                    (cpu_config or {}) if kind == "cpu" else {})
            names = [o.get_any_name() for o in cm.outputs]
            self.runs.append((name, kind, cm.create_infer_request(), [i.get_any_name() for i in cm.inputs], names))
            if verbose and (kind == "gpu" and name in ("gpu0", "tail") or name.endswith(str(whole))):
                print(f"  {name} on {kind} in {time.time() - t:.1f} s", flush=True)
        self.timing = collections.defaultdict(float)
        self.by_piece = collections.defaultdict(list)
        self.share = os.environ.get("VH_SPLIT_MOE_SHARE", "1") == "1"

    def reset(self) -> None:
        for _, _, req, _, _ in self.runs:
            req.reset_state()
        self.history = np.full((1, 2), self.pad, dtype=np.int64)

    def step(self, ids: np.ndarray, past: int) -> np.ndarray:
        """Logits of the last position for ``ids`` [1, T] after ``past`` tokens."""
        t = ids.shape[1]
        env = {"inputs_embeds": self.emb({"input": ids})[0].astype(np.float32),
               "attention_mask": np.ones((1, past + t), dtype=np.int64),
               "position_ids": np.arange(past, past + t, dtype=np.int64)[None, None, :].repeat(4, axis=0),
               "beam_idx": np.zeros((1,), dtype=np.int32)}
        if self.ngram is not None:
            t0 = time.perf_counter()
            r = self.ngram({"input_ids": ids, "ngram_history": self.history})
            env["ngram_embeddings"] = r["ngram_embeddings"]
            self.history = r["new_ngram_history"].copy()
            self.timing["ngram"] += time.perf_counter() - t0
        for name, kind, req, ins, outs in self.runs:
            t0 = time.perf_counter()
            # no copies in or out: each output stays valid until its request runs again,
            # the next word, by when every later piece has read it
            feed = {k: env[k] for k in ins}
            if name == "tail" and t > 1:
                # only the last position's word is asked for: scored for all of them, the logits
                # (150,000 numbers a position) pushed layers off the card
                feed = {k: v[:, -1:] if v.ndim == 3 and v.shape[1] == t else v for k, v in feed.items()}
            res = req.infer(feed, share_inputs=self.share, share_outputs=self.share)
            for k, v in zip(outs, res.values()):
                env[k] = v
            dt = time.perf_counter() - t0
            self.timing[kind] += dt
            if t == 1:
                self.by_piece[name].append(dt)
        return env[self.runs[-1][4][0]][0, -1]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="time / check an experts-in-RAM model")
    ap.add_argument("model_dir")
    ap.add_argument("--whole", type=int, required=True, help="layers kept whole on the GPU")
    ap.add_argument("--gpu", default="GPU")
    ap.add_argument("--cpu", default="CPU")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--pcores", action="store_true", help="CPU pieces on performance cores only")
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--long", type=int, default=0, help="a prompt of about this many tokens instead")
    ap.add_argument("--chunk", type=int, default=470,
                    help="prompt read in pieces of this many tokens: the CPU's experts take 145 us a token at 256, "
                         "93 at 896, but the B580 overflows above ~500")
    ap.add_argument("--save", default=None, help="write greedy tokens + first logits here (.npz)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    cfg = {}
    if a.threads:
        cfg["INFERENCE_NUM_THREADS"] = a.threads
    if a.pcores:
        cfg["SCHEDULING_CORE_TYPE"] = "PCORE_ONLY"
    lm = OffloadedLM(a.model_dir, a.whole, a.gpu, a.cpu, cpu_config=cfg)
    msgs = [{"role": "user", "content": "You are a dry British assistant. In two short "
                                        "sentences: is it worth working these days when we have AI?"}]
    if a.long:
        facts = "The kitchen light is on, the phone is on the desk, the cat is asleep. "
        msgs = [{"role": "user", "content": "Facts about the house. " + facts * (a.long // 18)
                 + "Given that, where is the phone? One sentence."}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    ids = np.array([tok(text).input_ids], dtype=np.int64)
    for run in range(2):
        lm.reset()
        lm.timing.clear()
        t0 = time.perf_counter()
        for s0 in range(0, ids.shape[1], a.chunk):     # as chat: work buffers grow with chunk^2
            row = lm.step(ids[:, s0:s0 + a.chunk], s0)
        first_logits = row.copy()
        first = time.perf_counter() - t0
        print(f"reading {ids.shape[1] / first:.0f} tok/s: gpu {lm.timing['gpu']:.2f} s, cpu {lm.timing['cpu']:.2f} s", flush=True)
        out, past, ts = [], ids.shape[1], []
        lm.timing.clear()
        lm.by_piece.clear()
        for _ in range(a.new):
            nxt = int(row.argmax())
            out.append(nxt)
            t1 = time.perf_counter()
            row = lm.step(np.array([[nxt]], dtype=np.int64), past)
            ts.append(time.perf_counter() - t1)
            past += 1
        n = len(ts)
        print(f"run {run}: prompt {ids.shape[1]} tok, first word {first * 1000:.0f} ms, "
              f"{n / sum(ts):.1f} tok/s, word median {np.median(ts) * 1000:.0f} ms "
              f"(gpu {lm.timing['gpu'] / n * 1000:.0f} + cpu {lm.timing['cpu'] / n * 1000:.0f}"
              f" + n-gram {lm.timing['ngram'] / n * 1000:.1f} ms a word)", flush=True)
    med = {n: np.median(v[2:]) * 1000 for n, v in lm.by_piece.items()}
    gpu_small = [v for n, v in med.items() if n.startswith("gpu") and n != "gpu0"]
    cpu = [v for n, v in med.items() if n.startswith("cpu")]
    print(f"per piece, median ms: gpu0 {med['gpu0']:.1f}, small gpu {np.mean(gpu_small):.2f} each (x{len(gpu_small)}), "
          f"cpu block {np.mean(cpu):.2f} each (x{len(cpu)}), tail {med.get('tail', 0):.1f}", flush=True)
    print("answer:", tok.decode(out, skip_special_tokens=True), flush=True)
    if a.save:
        np.savez(a.save, tokens=np.array(out), logits=first_logits)


if __name__ == "__main__":
    main()
