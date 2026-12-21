"""Qwen 4 35B-A3B in three places: its first layers on the B580, a few layers with
their experts in that PC's RAM, the last ones on this PC's A750.

The same roles as the 27B's two halves, so :mod:`llm.qwen4_split.chat` and
:mod:`llm.qwen4_split.server` do the talking; what is new is here:

* half A (:class:`HalfA3`, served by :mod:`llm.qwen4_split.node_ov`) is many pieces that go
  card -> processor -> card for the layers whose experts are in RAM (:mod:`llm.qwen4_split.moe`);
* half B (:func:`load_b`) takes Qwen 4's four streams (8192 wide) instead of one;
* :class:`ThreeChat` lets both cards read a prompt at the same time, a piece each.

Measured (docs/SPLIT-QWEN4.md): reads ~780 tok/s where llama.cpp reads ~300 with the
experts of more layers in RAM, writes ~25 (:mod:`llm.qwen4_split.guess`) against its 28-39. Needs OpenVINO 2027.0 on both PCs.
"""
from __future__ import annotations

import ctypes
import json
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import openvino as ov

from llm.qwen4_split.chat import PROMPT_CHUNK, Remote, SplitChat
from llm.qwen4_split.node import HalfA, StateLost, restore_state, save_state


def high_priority() -> None:
    """Windows lets a program without a window wait: 18.7 -> 23.4 tok/s from this alone."""
    h = ctypes.windll.kernel32
    h.GetCurrentProcess.restype = ctypes.c_void_p
    h.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    h.SetPriorityClass(h.GetCurrentProcess(), 0x80)
    # and it slows down programs whose window is minimized, as the start scripts' are, to save power
    h.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    off = (ctypes.c_ulong * 3)(1, 0x1 | 0x4, 0)         # version, which: speed + fine timers, throttled: no
    h.SetProcessInformation(h.GetCurrentProcess(), 4, off, ctypes.sizeof(off))


def unfuse(m):
    """Qwen 4's stream mixer, written so OpenVINO 2027.0 does not merge it into its "GatedResidual":
    that step takes 1.74 ms on the A750, twice a layer (on the B580 it is the faster one). Mean of 4 = sum x 0.25."""
    n = 0
    for o in m.get_ordered_ops():
        if o.get_type_name() != "ReduceMean" or "hyper_connection" not in o.get_friendly_name(): continue
        sh = o.input_value(0).get_partial_shape(); ax = o.input_value(1).get_node()
        if ax.get_type_name() != "Constant" or ax.get_data().size != 1: continue
        dim = sh[int(ax.get_data().ravel()[0]) % len(sh)]
        if dim.is_dynamic or dim.get_length() != 4: continue           # the norm's mean, over 2048, stays
        users = list(o.output(0).get_target_inputs()); names = o.output(0).get_names()
        x = ov.opset13.reduce_sum(o.input_value(0), o.input_value(1), o.get_attributes().get("keep_dims", False))
        x = ov.opset13.multiply(x, ov.opset13.constant(np.array(.25, np.float32 if "32" in str(o.get_output_element_type(0)) else np.float16)))
        o.output(0).get_tensor().set_names(set()); x.output(0).get_tensor().set_names(names)
        for u in users: u.replace_source_output(x.output(0))
        n += 1
    if n: m.validate_nodes_and_infer_types()
    return m


def noreorder(m):
    """The linear layers' running states are put in the order of the beams before every word. Here
    there is one text and nothing to order: same numbers, ~0.6 ms a word less on the A750."""
    beam = next((p for p in m.get_parameters() if "beam_idx" in p.output(0).get_names()), None)
    for u in list(beam.output(0).get_target_inputs()) if beam else []:
        g = u.get_node()
        if g.get_type_name() != "Gather" or g.input_value(0).get_node().get_type_name() != "ReadValue": continue
        if any(x in g.input_value(0).get_node().get_variable_id() for x in (".conv.", ".ssm.")):
            for t in list(g.output(0).get_target_inputs()): t.replace_source_output(g.input_value(0))
    return m


def known_length(m):
    """Every attention layer sizes its work by how long the text is, which the model finds by adding up
    the attention mask - on the card, so the card stops while the sum is fetched. With one text and
    nothing padded it is the mask's own length: same numbers, ~1.5 ms a word less on the A750."""
    mask = next((p for p in m.get_parameters() if "attention_mask" in p.output(0).get_names()), None)
    for u in list(mask.output(0).get_target_inputs()) if mask else []:
        o = u.get_node()
        if o.get_type_name() != "ReduceSum" or o.get_output_partial_shape(0).rank.get_length() != 1: continue
        c = lambda x: ov.opset13.constant(np.array(x, np.int64))  # noqa: E731
        v = ov.opset13.gather(ov.opset13.shape_of(mask, "i64"), c([1]), c(0))
        if o.get_output_element_type(0) != ov.Type.i64: v = ov.opset13.convert(v, o.get_output_element_type(0))
        names = o.output(0).get_names(); o.output(0).get_tensor().set_names(set()); v.output(0).get_tensor().set_names(names)
        for t in list(o.output(0).get_target_inputs()): t.replace_source_output(v.output(0))
    m.validate_nodes_and_infer_types()
    return m


def leaner(m):
    """The same model with less to do for one unpadded text; results bit for bit the same."""
    return known_length(noreorder(m))


class Awake:
    """Tiny jobs for a card that waits for its next word. While the A750 has its turn (~20 ms) the
    B580 slows down, and its next word took 24-27 ms instead of 23. Only during an
    answer: FOR_S after a word it lets the card rest. On the A750 this changed nothing."""
    FOR_S = 0.15

    def __init__(self, core, device: str):
        op = ov.opset13
        p = op.parameter(ov.PartialShape([16, 16]), ov.Type.f32)
        x = op.reduce_sum(op.matmul(p, p, False, False), op.constant(np.array([0, 1], np.int64)), False)
        self.req = core.compile_model(ov.Model([op.result(x)], [p], "awake"), device).create_infer_request()
        self.req.set_input_tensor(0, ov.Tensor(np.zeros((16, 16), np.float32)))
        self.until, self.go = 0.0, threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def waiting(self) -> None:
        self.until = time.perf_counter() + self.FOR_S
        self.go.set()

    def working(self) -> None:
        self.go.clear()

    def _run(self) -> None:
        while True:
            self.go.wait()
            if time.perf_counter() > self.until:
                self.go.clear()
                continue
            self.req.start_async()
            self.req.wait()
            time.sleep(0.001)


def load_b(d, last, core):
    """Layers last+1..39 and the output. Qwen 4 hands on 4 streams side by side (8192 wide), in
    unnamed Adds: cut where the next layer's hyper connection reads them."""
    from llm import ov_split
    from llm.qwen4_split import moe
    xml = os.path.join(d, "openvino_language_model.xml"); m = core.read_model(xml); ops = {o.get_friendly_name(): o for o in m.get_ordered_ops()}
    end = f"layers.{last + 1}.attn_hyper_connection.hc_norm/aten::reshape/Reshape"
    hit = [o for n, o in ops.items() if n.endswith(end)]
    if not hit:                                                         # the 27B
        from llm.qwen4_split.dense27 import own_shapes
        return leaner(ov_split.load_half(xml, last, "b", core, own_shapes))
    vm = moe.var_layers(d, ops); cut = moe._key(hit[0].input_value(0)); out = moe._key(m.get_results()[0].input_value(0))
    m2, shared = moe._piece(m, f"half_b_{last + 1}", set(range(last + 1, len(vm["ssm"]) + len(vm["key"]))), [cut], [out], set(moe.BASE), vm)
    pars = {p.get_friendly_name(): p for p in m2.get_parameters()}; h = pars[cut]; h.output(0).get_tensor().set_names({"hidden"})
    # What the first layers make for all the others is only lengths and a mask of ones (one text, nothing
    # padded): made here instead, so the first layers are not needed and nothing more is sent.
    K = lambda x, t=ov.Type.i64: ov.opset13.constant(np.array(x), t)
    size = ov.opset13.gather(ov.opset13.shape_of(h, "i64"), K([0, 1]), K(0))
    for k in shared:
        t = pars[k].get_element_type()
        if k.endswith("linear_attn/aten::mul/Convert:0"): v = ov.opset13.broadcast(K(1, t), ov.opset13.concat([size, K([1])], 0))
        elif k.endswith("mlp/aten::size/ShapeOf:0"): v = ov.opset13.convert(ov.opset13.concat([size, K([2048])], 0), t)
        elif k == "prim::ListUnpack/Concat:0": v = K([256, -1], t)                      # 512 values a head, in two halves
        else: raise ValueError(f"half B needs something new from the first layers: {k}")
        for u in list(pars[k].output(0).get_target_inputs()): u.replace_source_output(v.output(0))
    m2 = ov.Model(list(m2.get_results()), list(m2.get_sinks()), [p for k, p in pars.items() if k not in shared], f"half_b_{last + 1}")
    ov_split._last_position_only(m2)
    return leaner(unfuse(m2))


def keep_in_ram(path: str, leave_gb: float = 4.0) -> None:
    """Read as much of a file as there is free RAM for, less ``leave_gb``. Windows keeps it as cache, which
    any program that needs the room takes back. A word's 16 rows of the 20 GB word table took 3.3 ms from
    the disk, 0.4 when they were in RAM."""
    class Memory(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]
    m = Memory(size=ctypes.sizeof(Memory))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    left, t = min(os.path.getsize(path), int(m.free - leave_gb * 2**30)), time.time()
    if left <= 0:
        return
    read = 0
    with open(path, "rb", buffering=0) as f:
        while read < left and (b := f.read(16 * 2**20)):
            read += len(b)
    print(f"word table: {read / 2**30:.1f} GB of {os.path.getsize(path) / 2**30:.1f} kept in free RAM, {time.time() - t:.0f} s", flush=True)


class HalfA3(HalfA):
    """Half A in pieces. Same calls as the 27B's (reset, save, restore, forward and the keep-warm
    word), so node's HTTP handler serves it unchanged."""

    def __init__(self, model_dir: str, whole: int, last: int, device: str, threads: int = 8):
        from llm.qwen4_split import moe
        core, t = ov.Core(), time.time()
        pieces, _ = moe.build(os.path.join(model_dir, "openvino_language_model.xml"), model_dir, whole, core, last=last)
        self.emb = core.compile_model(os.path.join(model_dir, "openvino_text_embeddings_model.xml"), "CPU")
        # Qwen 4's word table: 20 GB, stays on disk, a word reads 16 rows of it
        ng = os.path.join(model_dir, "openvino_ngram_embeddings_model.xml")
        self.ngram = core.compile_model(ng, "CPU").create_infer_request() if os.path.exists(ng) else None
        cfg = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
        self.pad = (cfg.get("text_config") or cfg).get("eos_token_id", 0)
        cpu = {"INFERENCE_NUM_THREADS": threads}
        self.runs = [(core.compile_model(m, device if kind == "gpu" else "CPU", {} if kind == "gpu" else cpu)
                      .create_infer_request(), ins, outs) for _, kind, m, ins, outs in
                     ((n, k, leaner(m) if k == "gpu" else m, i, o) for n, k, m, i, o in self._undo(pieces))]
        self.per_block = (cfg.get("text_config") or cfg).get("indexer_compress_ratio", 4)
        self.awake = Awake(core, device)
        self.lock = threading.RLock()
        self._line_up()
        self.saved, self.saved_n = {}, {}
        self.warm = {"ticks": 0, "last_ms": 0.0, "slow": 0, "slowest_ms": 0.0}
        self.reset()
        self.used = time.time()
        if self.ngram is not None:
            threading.Thread(target=keep_in_ram, args=(ng[:-3] + "bin",), daemon=True).start()
        print(f"half A: layers 0-{whole - 1} on {device}, {whole}-{last} with experts in RAM, "
              f"{len(self.runs)} pieces in {time.time() - t:.0f} s", flush=True)
        threading.Thread(target=self._keep_warm3, daemon=True).start()

    @staticmethod
    def _undo(pieces):
        """The card's pieces can go back one step: half B has them start on a guessed word (guess)."""
        from llm.qwen4_split.guess import undoable
        for n, k, m, i, o in pieces:
            if k == "gpu" and m.get_sinks():
                m, i = undoable(m), [*i, "keep_tokens", "keep_blocks", "pick"]
            yield n, k, m, i, o

    # Words come in over several connections, the next one while this one is still being worked on: each
    # takes a number, and what it needs from the processor and the disk (the 20 GB word table) is
    # fetched before its turn. Two sent at the same moment can arrive in the wrong order, which would undo
    # the right word: half B counts them (``order``: answer, place in it) and they are let in by that.
    def _line_up(self) -> None:
        self.turn, self.tickets, self.next_up = threading.Condition(), 0, 0
        self.fetching, self.after = threading.Lock(), {}     # {tokens: the ngram history there, as last heard}
        self.let_in, self.lined_up, self.dropped = (None, 0), {}, set()
        self.ms = {"fetch": [], "run": []}

    def _fetch(self, ids: np.ndarray, history: np.ndarray) -> dict:
        t0 = time.perf_counter()
        with self.fetching:
            env = {"inputs_embeds": ov.Tensor(self.emb({"input": ids})[0].astype(np.float32))}
            if self.ngram is not None:
                r = self.ngram.infer({"input_ids": ids, "ngram_history": history})
                env["ngram_embeddings"] = ov.Tensor(np.array(r["ngram_embeddings"]))
                env["history"] = np.array(r["new_ngram_history"])
        if ids.shape[1] == 1:
            self.ms["fetch"] = self.ms["fetch"][-99:] + [(time.perf_counter() - t0) * 1000]
        return env

    def forward(self, ids: np.ndarray, past: int, order: list | None = None) -> np.ndarray:
        with self.turn:
            if order is not None:
                if order[1] == 0:
                    self.let_in = (order[0], 0)
                    self.turn.notify_all()
                if not self.turn.wait_for(lambda: self.let_in == tuple(order), 10):
                    raise StateLost(f"word {order[1]} of an answer came without the ones before it")
                self.let_in = (order[0], order[1] + 1)
                self.turn.notify_all()
                # the same place again: what was sent for it before was a wrong guess
                self.dropped |= {k for k, p in self.lined_up.items() if p == past}
            mine = self.tickets
            self.tickets += 1
            self.lined_up[mine] = past
            history = self.after.get(past)
            if history is not None:
                self.after = {past: history, past + ids.shape[1]: np.concatenate([history, ids], 1)[:, -2:]}
        try:
            got = (history, self._fetch(ids, history)) if history is not None and ids.shape[1] == 1 else None
            with self.turn:
                self.turn.wait_for(lambda: self.next_up == mine)
            with self.lock:
                return self._run(ids, past, got, mine)
        finally:
            with self.turn:
                self.turn.wait_for(lambda: self.next_up == mine)
                self.next_up += 1
                self.lined_up.pop(mine, None)
                self.dropped.discard(mine)
                self.turn.notify_all()

    before = None           # (tokens, ngram history) before the last step: what one step can be undone to

    def reset(self) -> None:
        with self.lock:
            for q, _, _ in self.runs:
                q.reset_state()
            self.history = np.full((1, 2), self.pad, np.int64)
            self.n, self.before, self.after = 0, None, {0: self.history}

    def save(self, slot: int = 0) -> int:
        with self.lock:
            st = [save_state(q) for q, _, _ in self.runs]
            self.saved[slot], self.saved_n[slot] = (st, self.history.copy()), self.n
            return sum(t.byte_size for s in st for t in s.values())

    def restore(self, slot: int = 0) -> bool:
        with self.lock:
            if slot not in self.saved:
                return False
            st, history = self.saved[slot]
            for (q, _, _), s in zip(self.runs, st):
                if s and not restore_state(q, s):       # a piece without states has nothing to put back
                    self.reset()                        # never half one conversation, half another
                    return False
            self.history, self.n, self.before = history.copy(), self.saved_n[slot], None
            self.after = {self.n: self.history}
            return True

    ran = 0                 # how many pieces the last step got through: only those have something to undo

    def _run(self, ids: np.ndarray, past: int, got: tuple | None = None, mine: int = -1) -> np.ndarray:
        """``got``: (ngram history it was fetched for, what _fetch found)."""
        t, t0 = ids.shape[1], time.perf_counter()
        self.awake.working()
        with self.lock:
            if mine in self.dropped:
                raise StateLost("a wrong guess, dropped before it began")
            undo = self.before is not None and past == self.before[0]       # the last word was a wrong guess
            if past != self.n and not undo:
                raise StateLost(f"state holds {self.n} tokens, not {past}")
            if undo:
                self.history = self.before[1]
            before, undoing = (past, self.history), self.ran if undo else 0
            self.used = time.time()
            self.n, self.before = -1, None              # until every piece has run: a step that fails
            if got is None or not np.array_equal(got[0], self.history):     # leaves no state to go on from
                got = None, self._fetch(ids, self.history)
            env = {**got[1],
                   "attention_mask": ov.Tensor(np.ones((1, past + t), np.int64)),
                   "position_ids": ov.Tensor(np.ascontiguousarray(
                       np.arange(past, past + t, dtype=np.int64)[None, None, :].repeat(4, axis=0))),
                   "beam_idx": ov.Tensor(np.zeros((1,), np.int32)),
                   "keep_tokens": ov.Tensor(np.array([past], np.int64)),
                   "keep_blocks": ov.Tensor(np.array([past // self.per_block], np.int64)),
                   "pick": None}
            pick = [ov.Tensor(np.array([i], np.int64)) for i in (0, 1)]
            self.history = env.pop("history", self.history)
            at = [time.perf_counter()]
            for k, (q, ins, outs) in enumerate(self.runs):
                if k and mine in self.dropped and not undo:
                    self.before, self.ran = before, k   # the pieces that ran are undone by the next step
                    raise StateLost("a wrong guess, dropped on the way")
                env["pick"] = pick[k >= undoing]
                for i, x in enumerate(ins):
                    q.set_input_tensor(i, env[x])
                q.start_async()
                q.wait()
                for i, x in enumerate(outs):
                    env[x] = q.get_output_tensor(i)
                at.append(time.perf_counter())
            self.parts = np.diff(at) * 1000             # ms a piece, of the last step
            self.n, self.before, self.ran = past + t, before, len(self.runs)
            h = env[self.runs[-1][2][0]].data
            # a piece of a prompt goes over the network in half precision: 8 MB instead of 16
            h = np.ascontiguousarray(h, dtype=np.float32 if t == 1 else np.float16)
            with self.turn:
                self.after.setdefault(self.n, self.history)
            if t == 1:
                self.awake.waiting()
                self.ms["run"] = self.ms["run"][-99:] + [(time.perf_counter() - t0) * 1000]
            return h

    def _keep_warm3(self) -> None:
        """One word every WARM_S while idle, then a reset: see HalfA._keep_warm."""
        from llm.qwen4_split.node import WARM_S, WARM_SLOW_MS
        while True:
            time.sleep(WARM_S)
            with self.lock:
                used = self.used
                if time.time() - used < WARM_S:
                    continue
                t0 = time.perf_counter()
                try:
                    self.reset()
                    self._run(np.array([[100]], np.int64), 0)
                    self.reset()
                except Exception as e:  # noqa: BLE001 - a missed tick only costs speed
                    print("half A: keep-warm failed:", e, flush=True)
                    self.reset()
                    continue
                finally:
                    self.used = used                    # a tick is not use
                ms = (time.perf_counter() - t0) * 1000
            w = self.warm
            w["ticks"] += 1
            w["last_ms"], w["slowest_ms"] = round(ms, 1), round(max(w["slowest_ms"], ms), 1)
            if ms > WARM_SLOW_MS:
                w["slow"] += 1
                print(time.strftime("%H:%M:%S"), f"half A: keep-warm tick {ms:.0f} ms - its memory had been moved out", flush=True)


# A piece length the cards have not read before costs ~1.4 s: OpenVINO prepares its steps for that
# length (questions of a length seen before began in 1.27 s, others in 2.7 s). So
# prompts are cut into a few lengths only, all read once at start: whole chunks, one multiple of
# STEP, one shorter than STEP.
STEP = 16


def cuts(start: int, end: int) -> list:
    """[(from, to)] covering start..end with lengths of that small set only."""
    out, at = [], start
    while end - at >= PROMPT_CHUNK:
        out.append((at, at + PROMPT_CHUNK))
        at += PROMPT_CHUNK
    for n in ((end - at) // STEP * STEP, (end - at) % STEP):
        if n:
            out.append((at, at + n))
            at += n
    return out


class ThreeChat(SplitChat):
    """The conversation loop with half B on this PC's card."""

    def __init__(self, model_dir: str, last: int, remote: str, token: str, device: str = "GPU"):
        from transformers import AutoTokenizer
        high_priority()
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        core, t = ov.Core(), time.time()
        half = load_b(model_dir, last, core)
        guess = os.environ.get("VH_SPLIT_GUESS", "1") != "0" and os.path.exists(os.path.join(model_dir, "openvino_mtp_model.xml"))
        if guess:
            from llm.qwen4_split.guess import Helper, common_words, with_streams
            half = with_streams(half)
        self.req = core.compile_model(half, device).create_infer_request()
        if guess:
            self.helper, self.helping = Helper(core, model_dir, common_words(self.tok)), ThreadPoolExecutor(1)
            self.lucks = queue.SimpleQueue()
            self._draw(), self._draw()
            self.at = np.full(len(self.tok) + 10000, -1)        # word number -> its place in the helper's list
            self.at[self.helper.words] = np.arange(len(self.helper.words))
        self.name_in = "hidden" if any("hidden" in i.get_names() for i in self.req.model_inputs) else "inputs_embeds"
        print(f"half B (layers {last + 1}..end) on {device} in {time.time() - t:.0f} s", flush=True)
        self._connect(remote, token)

    def _connect(self, remote: str, token: str) -> None:
        self.remote = Remote(remote, token)
        self.ahead = ThreadPoolExecutor(1)
        # writing, up to three words are on their way: a wrong guess, the right word, the next guess
        lines = queue.SimpleQueue()
        for _ in range(3):
            lines.put(Remote(remote, token))
        self.sending = ThreadPoolExecutor(3, initializer=lambda: setattr(self.line, "remote", lines.get()))
        stop = [self.tok.eos_token_id] + [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.stop = {s for s in stop if isinstance(s, int) and s >= 0}
        self._get_ready()

    def _wait_for_a(self) -> None:
        until = time.time() + 360
        while True:
            try:
                self.remote.reset()
                break
            except (RuntimeError, OSError):             # 503 while it loads
                if time.time() > until:
                    raise
                time.sleep(2)

    def _get_ready(self) -> None:
        """Wait for half A, then read every piece length once (see STEP)."""
        self._wait_for_a()
        t, past = time.time(), 0
        for n in [PROMPT_CHUNK, *range(STEP, PROMPT_CHUNK, STEP), *range(1, STEP)]:
            self._here(self.remote.forward(np.full((1, n), 100, np.int64), past), past)
            past += n
            if past > 3000:                             # about as long as everyday prompts get
                self.req.reset_state()
                self.remote.reset()
                past = 0
        self.req.reset_state()
        self.remote.reset()
        if self.helper:
            self.helper.guess(self.streams, 100, 0.0, None)     # its first one is slow
        print(f"all piece lengths read once in {time.time() - t:.0f} s", flush=True)

    def _here(self, h: np.ndarray, past: int) -> np.ndarray:
        t = h.shape[1]
        # handed over without OpenVINO's own copies: 21.1 -> 19.1 ms a word
        feed = {self.name_in: h.astype(np.float32),
                "attention_mask": np.ones((1, past + t), dtype=np.int64),
                "position_ids": np.ascontiguousarray(
                    np.arange(past, past + t, dtype=np.int64)[None, None, :].repeat(4, axis=0)),
                "beam_idx": np.zeros((1,), dtype=np.int32)}
        self.fed = {k: ov.Tensor(v) for k, v in feed.items()}       # kept: the card reads them as they are
        for k, v in self.fed.items():
            self.req.set_tensor(k, v)
        self.req.infer()
        if self.helper:
            self.streams = np.array(self.req.get_output_tensor(1).data)
        return self.req.get_output_tensor(0).data[0, -1]            # good until the next step

    def _step(self, ids: np.ndarray, past: int) -> np.ndarray:
        t0 = time.perf_counter()
        h = self.remote.forward(ids, past)
        t1 = time.perf_counter()
        row = self._here(h, past)
        if ids.shape[1] == 1:
            self.timing["remote_ms"].append((t1 - t0) * 1000)
            self.timing["local_ms"].append((time.perf_counter() - t1) * 1000)
        return row

    line = threading.local()

    def _send(self, word: int, past: int):
        """Never from two threads at once: the helper's guess follows the word it was sent after."""
        order = [self.answer, self.sent]
        self.sent += 1
        return self.sending.submit(lambda: self.line.remote.forward(np.array([[word]], np.int64), past, order))

    answer, sent = 0, 0
    answering = None        # how long the prompt is, while an answer is being made
    first = None            # the warming-up word half A is on

    helper = None           # guesses words, so that half A need not wait (llm/qwen4_split/guess.py)
    job = None              # its work on the next guess: -> (word, half A's answer to it, the luck it drew with)
    drew = None             # the luck the next word is to be drawn with
    heat = 0.0

    def _guess(self, streams, tok: int, past: int) -> tuple:
        try:
            # drawn beforehand: 0.5 ms. Never waited for: this thread is also the one that draws, and after
            # two guesses that failed it waited for itself for good
            luck = None
            if self.heat > 0:
                try:
                    luck = self.lucks.get_nowait()
                except queue.Empty:
                    luck = self._new_luck()
            t0 = time.perf_counter()
            g = self.helper.guess(streams, tok, self.heat, luck)
            self.helper_ms.append((time.perf_counter() - t0) * 1000)
        finally:
            self.helping.submit(self._draw)
        # half A takes it as soon as it is through with ``tok``; after an end there is nothing to write
        return g, None if g in self.stop else self._send(g, past + 1), luck

    def _draw(self) -> None:
        if self.lucks.qsize() < 2:
            self.lucks.put(self._new_luck())

    def _new_luck(self) -> np.ndarray:
        return np.random.default_rng().gumbel(size=len(self.helper.words)).astype(np.float32)

    def _luck(self, words: np.ndarray, rng) -> np.ndarray:
        luck = super()._luck(words, rng)
        if self.drew is not None:                       # the helper's own: they then agree more often
            at = self.at[words]
            luck[at >= 0] = self.drew[at[at >= 0]]
        return luck

    def _resume(self, text: str, ids: np.ndarray, go_on: bool = True) -> int:
        if self.answering is not None:
            self.answering = ids.shape[1]
        return super()._resume(text, ids, go_on)

    def _settle(self) -> tuple:
        """The guess in flight, waited for: the connection is shared."""
        job, self.job, self.drew = self.job, None, None
        if job is None:
            return None, None
        if job.exception() is not None:                 # only speed is lost, but say so
            print(time.strftime("%H:%M:%S"), f"a guess failed: {job.exception()!r}", flush=True)
            return None, None
        return job.result()[:2]

    def generate(self, messages: list, max_new: int = 160, temperature: float = 0.0, on_token=None) -> dict:
        self.heat, self.guessed, self.helper_ms = temperature, [0, 0], []
        self.answer, self.sent = time.time_ns(), 0
        if self.helper:
            self.helper.reset()
            self.answering = -1                         # its length comes with _resume
        try:
            return {**super().generate(messages, max_new, temperature, on_token), "guessed": tuple(self.guessed),
                    "helper_ms": float(np.median(self.helper_ms)) if self.helper_ms else 0.0}
        finally:
            _, left = self._settle()                    # half A then holds a word too many: it undoes it
            for f in (left, self.first):
                if f is not None:
                    f.exception()
            self.answering = self.first = None

    def _next(self, tok: int, past: int, said) -> np.ndarray | None:
        """Half A starts on the new word while this PC still turns the last one into text - or has
        started already, when the helper guessed it."""
        t0 = time.perf_counter()
        kept, self.live = self.live, []                 # a failure on the way leaves nothing to go on from
        guess, nxt = self._settle()
        if guess is not None:
            self.guessed[0] += guess == tok
            self.guessed[1] += 1
        if nxt is None or guess != tok:                 # a wrong guess ends first, then half A undoes it
            nxt = self._send(tok, past)
        if self.helper:
            self.job = self.helping.submit(self._guess, self.streams, tok, past)
        try:
            go = said() is not False
        finally:
            nxt.exception()                             # let it end: the connection is shared
        h = nxt.result()
        t1 = time.perf_counter()
        row = self._here(h, past)                       # also when nobody listens any more: both halves stay level
        if self.job is not None and self.job.exception() is None:
            self.drew = self.job.result()[2]
        self.timing["remote_ms"].append((t1 - t0) * 1000)
        self.timing["local_ms"].append((time.perf_counter() - t1) * 1000)
        self.live = kept + [tok]
        return row if go else None

    cuts = staticmethod(cuts)

    def _read(self, ids: np.ndarray, start: int, end: int) -> np.ndarray:
        """Both cards at once: half A is at the next piece while this card does the last one."""
        pieces = self.cuts(start, end)
        ask = lambda p: self.ahead.submit(self.remote.forward, ids[:, p[0]:p[1]], p[0])  # noqa: E731
        goes_on, kept = start == len(self.live), self.live
        self.live = []                                  # a failure half way leaves nothing to go on from
        nxt, row = ask(pieces[0]), None
        for i, (a, b) in enumerate(pieces):
            h = nxt.result()                            # StateLost comes out here, with no piece in flight
            if i + 1 < len(pieces):
                nxt = ask(pieces[i + 1])
            elif self.answering == end:
                # going from reading to writing costs a card ~40 ms once: half A does it now, on any
                # word, while this card still reads. The first real word undoes it.
                self.first = self._send(100, end)
            try:
                row = self._here(h, a)
            except Exception:
                if i + 1 < len(pieces):
                    nxt.exception()                     # let it end: the connection is shared
                raise
        if goes_on:
            kept.extend(ids[0, start:end].tolist())
            self.live = kept
        return row
