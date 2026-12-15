"""Qwen 4's two halves under llama.cpp: the same division as :mod:`llm.qwen4_split.three`, written
for speed of writing. OpenVINO prepares every word's step anew; llama.cpp needs half the time for it on
both cards (docs/SPLIT-QWEN4.md).

``split.dll`` runs one half; ``llama.dll`` beside it is llama.cpp b13077 with a small patch
(``llm/qwen4_split/llama_build/qwen4-split.patch``): a model file may hold only the first layers, or only the last ones.
"""
from __future__ import annotations

import ctypes as C
import os
import threading
import time

import numpy as np

WIDE = 8192                 # Qwen 4 hands on 4 streams of 2,048
# Windows put 1.9 GB of the A750's share into ordinary RAM with room left on the card, because llama.cpp
# asks for blocks of up to 2 GB: 29 ms a word instead of 9.4
BLOCK = str(256 * 2**20)


class Half:
    """One half (``part`` 1 or 2), or a whole model (0), on one card."""

    def __init__(self, dll_dir: str, gguf: str, part: int, device: str = "Vulkan0", ram: str = "",
                 threads: int = 6, n_ctx: int = 16384, n_ubatch: int = 512, verbose: bool = False):
        for k in ("GGML_VK_FORCE_MAX_ALLOCATION_SIZE", "GGML_VK_SUBALLOCATION_BLOCK_SIZE"):
            if k not in os.environ:
                os.environ[k] = BLOCK                   # read when ggml-vulkan.dll is loaded
        os.add_dll_directory(os.path.abspath(dll_dir))
        d = self.dll = C.CDLL(os.path.join(os.path.abspath(dll_dir), "split.dll"))
        d.sp_open.restype, d.sp_error.restype = C.c_void_p, C.c_char_p
        d.sp_open.argtypes = [C.c_char_p, C.c_char_p, C.c_int, C.c_char_p, C.c_char_p] + [C.c_int] * 5
        d.sp_step.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
        d.sp_reset.argtypes = d.sp_close.argtypes = d.sp_vocab.argtypes = d.sp_state_size.argtypes = [C.c_void_p]
        d.sp_state_get.argtypes = d.sp_state_set.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
        d.sp_state_size.restype = d.sp_state_get.restype = d.sp_state_set.restype = C.c_size_t
        self.part, self.n_ctx = part, n_ctx
        self.h = d.sp_open(os.path.abspath(dll_dir).encode(), gguf.encode(), part, device.encode(), ram.encode(),
                           threads, n_ctx, n_ubatch, WIDE, int(verbose))
        if not self.h:
            raise RuntimeError(f"{gguf} did not load: {d.sp_error().decode(errors='replace').strip()}")
        self.vocab = d.sp_vocab(self.h)

    def step(self, ids, past: int, streams: np.ndarray | None = None) -> np.ndarray:
        """Part 1: the streams after these tokens [n, 8192]. Else: the scores after the last one."""
        ids = np.ascontiguousarray(np.asarray(ids).reshape(-1), np.int32)
        if past + len(ids) > self.n_ctx:
            raise RuntimeError(f"too long: {past + len(ids)} tokens, room for {self.n_ctx}")
        out = np.empty((len(ids), WIDE) if self.part == 1 else self.vocab, np.float32)
        if self.part == 2:
            streams = np.ascontiguousarray(streams, np.float32).reshape(len(ids), WIDE)
        rc = self.dll.sp_step(self.h, ids.ctypes.data, None if streams is None else streams.ctypes.data,
                              len(ids), past, out.ctypes.data)
        if rc:
            raise RuntimeError(f"llama.cpp step failed ({rc}): {self.dll.sp_error().decode(errors='replace').strip()}")
        return out

    def reset(self) -> None:
        self.dll.sp_reset(self.h)

    def save(self) -> np.ndarray:
        n = self.dll.sp_state_size(self.h)
        b = np.empty(n, np.uint8)
        return b[:self.dll.sp_state_get(self.h, b.ctypes.data, n)]

    def restore(self, b: np.ndarray) -> bool:
        ok = self.dll.sp_state_set(self.h, b.ctypes.data, b.size) > 0
        if not ok:
            self.reset()
        return ok

    def close(self) -> None:
        if self.h:
            self.dll.sp_close(self.h)
            self.h = None


def let_go_of_ram() -> None:
    """The model's file stays mapped after its layers went to the card, and Windows kept all 6 GB of it in
    this PC's 16 GB of RAM. Given back, it is read again from the file should anything ask for it."""
    k = C.WinDLL("kernel32")
    k.GetCurrentProcess.restype = C.c_void_p
    k.SetProcessWorkingSetSize.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t]
    k.SetProcessWorkingSetSize(k.GetCurrentProcess(), C.c_size_t(-1).value, C.c_size_t(-1).value)


def experts_in_ram(first: int, last: int) -> str:
    """The weights of these layers' experts, as llama.cpp names them: they stay in RAM, on the processor."""
    return rf"blk\.({'|'.join(str(i) for i in range(first, last + 1))})\.ffn_(up|down|gate|gate_up)_exps" if last >= first else ""


# The two halves in the roles of three's, so node's handler, server, the kept starts,
# reading ahead and the streaming work with them unchanged.
from llm.qwen4_split.three import HalfA3, ThreeChat, high_priority  # noqa: E402
from llm.qwen4_split.chat import PROMPT_CHUNK  # noqa: E402
from llm.qwen4_split.node import StateLost  # noqa: E402


class HalfA4(HalfA3):
    """The first layers, on the B580 PC."""

    def __init__(self, dll_dir: str, gguf: str, whole: int, last: int, device: str, threads: int = 8):
        t = time.time()
        self.half = Half(dll_dir, gguf, 1, device, experts_in_ram(whole, last), threads, n_ubatch=PROMPT_CHUNK)
        self.lock = threading.RLock()
        self.saved, self.saved_n = {}, {}
        self.warm = {"ticks": 0, "last_ms": 0.0, "slow": 0, "slowest_ms": 0.0}
        self.reset()
        self.used = time.time()
        print(f"half A (llama.cpp): layers 0-{whole - 1} on {device}, {whole}-{last} with experts in RAM, "
              f"{time.time() - t:.0f} s", flush=True)
        threading.Thread(target=self._keep_warm3, daemon=True).start()

    def reset(self) -> None:
        with self.lock:
            self.half.reset()
            self.n = 0

    def save(self, slot: int = 0) -> int:
        with self.lock:
            self.saved[slot], self.saved_n[slot] = self.half.save(), self.n
            return self.saved[slot].size

    def restore(self, slot: int = 0) -> bool:
        with self.lock:
            self.n = 0
            if slot not in self.saved or not self.half.restore(self.saved[slot]):
                return False
            self.n = self.saved_n[slot]
            return True

    def forward(self, ids: np.ndarray, past: int) -> np.ndarray:
        with self.lock:
            if past != self.n:
                raise StateLost(f"state holds {self.n} tokens, not {past}")
            self.used = time.time()
            self.n = -1                                 # until it has run: a failed step leaves nothing to go on from
            h = self.half.step(ids, past)
            self.n = past + ids.shape[1]
            # a piece of a prompt goes over the network in half precision: 8 MB instead of 16
            return h[None] if len(h) == 1 else h[None].astype(np.float16)


class LlamaChat(ThreeChat):
    """The conversation loop with the last layers on this PC's card."""

    def __init__(self, tokenizer_dir: str, dll_dir: str, gguf: str, remote: str, token: str, device: str = "Vulkan0"):
        from transformers import AutoTokenizer
        high_priority()
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        t = time.time()
        self.half = Half(dll_dir, gguf, 2, device, n_ubatch=PROMPT_CHUNK)
        print(f"half B (llama.cpp) on {device} in {time.time() - t:.0f} s", flush=True)
        self._connect(remote, token)

    @staticmethod
    def cuts(start: int, end: int) -> list:
        """Any length is as good as another here: llama.cpp prepares nothing for it."""
        return [(a, min(a + PROMPT_CHUNK, end)) for a in range(start, end, PROMPT_CHUNK)]

    def _get_ready(self) -> None:
        self._wait_for_a()
        for n, past in ((PROMPT_CHUNK, 0), (1, PROMPT_CHUNK)):      # the cards' programs are made on first use
            self._here(self.remote.forward(np.full((1, n), 100, np.int64), past), past)
        self._reset_here()
        self.remote.reset()
        # a half that loaded wrongly still answers /health, and writes "!!!!": one real word first
        ids = np.array([self.tok("The capital of France is").input_ids], np.int64)
        scores = self._here(self.remote.forward(ids, 0), 0)
        word = self.tok.decode([int(scores.argmax())])
        self._reset_here()
        self.remote.reset()
        if not np.isfinite(scores).all() or word.strip() != "Paris":
            raise SystemExit(f"the two halves do not work: the capital of France came out as {word!r}")
        let_go_of_ram()

    def _here(self, h: np.ndarray, past: int) -> np.ndarray:
        return self.half.step(np.full(h.shape[1], 100), past, h[0])     # which words: the first half's business

    def _save_here(self):
        return self.half.save()

    def _restore_here(self, saved) -> bool:
        return self.half.restore(saved)

    def _reset_here(self) -> None:
        self.half.reset()

    @staticmethod
    def _bytes_here(saved) -> int:
        return saved.size
