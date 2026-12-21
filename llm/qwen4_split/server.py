"""Qwen 4's split, or the 27B's, behind the OpenAI-style endpoint of :mod:`llm.ov_split_server`, so the app's LM Studio
backend uses it as it is. Runs on the PC with the last layers; docs/SPLIT-QWEN4.md has both PCs' commands.

    set VH_SPLIT_TOKEN=<the same as on the other PC>
    python -m llm.qwen4_split.server models\\Qwen4-35B-A3B-int4-ov --last 28 --remote http://<PC 1>:8766
    python -m llm.qwen4_split.server models\\Qwen3.8-27B-int4-ov --last 45 --remote http://<PC 1>:8766 --name qwen3.8-27b-split
    python -m llm.qwen4_split.server <same folder, only its tokenizer is read> --llama <folder of split.dll>
        --gguf <last layers.gguf> --remote http://<PC 1>:8766
"""
from __future__ import annotations

import argparse
import os

from llm.ov_split_chat import TextStream
from llm.ov_split_node import TOKEN_ENV
from llm.ov_split_server import KEY_ENV, make_handler, serve


class ForTheEndpoint:
    """:class:`llm.qwen4_split.chat.SplitChat` hands on token ids; the endpoint wants pieces of text and
    stop strings."""

    def __init__(self, chat):
        self.chat = chat

    def generate(self, messages: list, max_new: int = 512, temperature: float = 0.0, on_text=None, stop=(),
                 enable_thinking: bool = False) -> dict:
        """As :meth:`llm.ov_split_chat.SplitChat.generate`."""
        self.chat.think = enable_thinking
        # a thought keeps its tags, or nobody could tell it from the answer
        stream = TextStream(self.chat.words if enable_thinking
                            else lambda t: self.chat.tok.decode(t, skip_special_tokens=True), stop)
        failed: list = []

        def on_token(ids) -> bool:
            piece = stream.push(ids)
            if piece and on_text:
                try:
                    on_text(piece)
                except Exception as e:  # noqa: BLE001 - the caller left: end the word first, both halves stay level
                    failed.append(e)
                    return False
            return not stream.done

        r = self.chat.generate(messages, max_new, temperature, on_token)
        if failed:
            raise failed[0]
        rest = stream.flush()
        if rest and on_text:
            on_text(rest)
        right, guesses = r.get("guessed") or (0, 0)
        if guesses:
            print(f"[split] {right} of {guesses} guessed words were right", flush=True)
        return {**r, "text": stream.text.strip(), "finish": r["why"]}


def main():
    ap = argparse.ArgumentParser(description="OpenAI-style endpoint for Qwen 4 or Qwen3.8-27B split over two PCs.")
    ap.add_argument("model_dir", help="the OpenVINO model's folder (with --llama only its tokenizer is read)")
    ap.add_argument("--remote", required=True, help="the other PC's half, http://<PC 1>:8766")
    ap.add_argument("--last", type=int, help="OpenVINO: the last layer on the other PC; this PC runs the rest")
    ap.add_argument("--llama", help="llama.cpp: the folder of split.dll")
    ap.add_argument("--gguf", help="with --llama: the file with the last layers")
    ap.add_argument("--device", default="GPU", help='OpenVINO "GPU", "GPU.1"...; llama.cpp "Vulkan0", "Vulkan1"...')
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--name", default="qwen4-35b-split", help="model name it answers to")
    a = ap.parse_args()
    if bool(a.llama) != bool(a.gguf) or (a.last is None) == (a.llama is None):
        ap.error("either --last (OpenVINO), or --llama with --gguf (llama.cpp)")
    key = os.environ.get(KEY_ENV, "")
    if a.host not in ("127.0.0.1", "localhost") and not key:
        raise SystemExit(f"--host {a.host} answers the whole network: set {KEY_ENV} first")
    token = os.environ.get(TOKEN_ENV, "")
    if a.llama:
        from llm.qwen4_split.llama import LlamaChat
        chat = LlamaChat(a.model_dir, a.llama, a.gguf, a.remote, token, "Vulkan0" if a.device == "GPU" else a.device)
    else:
        from llm.qwen4_split.three import ThreeChat
        chat = ThreeChat(a.model_dir, a.last, a.remote, token, a.device)
    srv = serve(a.host, a.port, make_handler(ForTheEndpoint(chat), key, a.name))
    print(f"split model '{a.name}' on http://{a.host}:{a.port}/v1", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
