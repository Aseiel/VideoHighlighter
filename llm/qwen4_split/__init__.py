"""Qwen 4 35B-A3B over two PCs' graphics cards and one PC's RAM, two ways:

* OpenVINO: :mod:`.node_ov` on the PC with the bigger card, :mod:`.server` ``--last`` on the other;
* llama.cpp with a small patch (``llama_build/``): :mod:`.node_llama` and :mod:`.server` ``--llama``.

How to run them, and what was measured: docs/SPLIT-QWEN4.md. Qwen3.8-27B over two cards, without RAM, runs
on the OpenVINO one too (:mod:`.dense27`); docs/SPLIT-LLM.md has that and the simpler :mod:`llm.ov_split`.
"""
