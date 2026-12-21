# Qwen 4 35B over two PCs: two cards and one PC's RAM

Qwen 4 35B-A3B is a mixture of experts: 17 GB at 4 bits, plus a 19 GB word table
that stays on the disk. Neither an Arc B580 (12 GB) nor an Arc A750 (8 GB) holds
it, and the two together do not either once a desktop, the state and the work
buffers have their share. So it runs in three places:

| | |
|---|---|
| PC 1, Arc B580, 12 GB | layers 0-21 |
| PC 1, ordinary RAM | the experts of layers 22-28; the rest of those layers is on the B580 |
| PC 1, disk | the word table (a word reads 16 rows; what fits is kept in free RAM) |
| PC 2, Arc A750, 8 GB | layers 29-39 and the output |
| Link | 1 Gbit home network |

There are two ways to run the same division. Pick by what matters more:

| | OpenVINO | llama.cpp, with a small patch |
|---|---|---|
| Writes | **25.7** tokens a second (talk), 28.2 (code), 22.9 (Polish) | **36.8** |
| Reads new prompt text | **654** tokens a second | 546 |
| First word, 700-1,300 new tokens | 1.63 s | 2.02 s |
| Needs | OpenVINO 2027.0 (a nightly when measured) on both PCs | Visual Studio Build Tools once, to build two DLLs |

Medians, December 2026. Reading and first word: an assistant's everyday
questions, 58 prompts on OpenVINO and only 10 on llama.cpp, so take the second
column as a first picture. The whole model on one PC, llama.cpp on the B580 with
more experts in RAM, wrote 28-39 tokens a second and read about 300.

Qwen3.8-27B, a dense model that fits two cards without RAM, runs on the same OpenVINO
code: [SPLIT-LLM.md](SPLIT-LLM.md).

## Running it with OpenVINO

Both PCs need this repository, `openvino` 2027.0, `transformers`, `numpy` and
the model's OpenVINO int4 folder. The token has 16 or more characters and is the
same on both PCs. PC 1's firewall has to let that Python in on port 8766.

**PC 1** (the bigger card):

```powershell
$env:VH_SPLIT_TOKEN = "<the token>"
python -m llm.qwen4_split.node_ov models\Qwen4-35B-A3B-int4-ov --whole 22 --last 28 --device GPU
```

**PC 2**:

```powershell
$env:VH_SPLIT_TOKEN = "<the token>"
$env:VH_SPLIT_PROMPT_CHUNK = "470"
python -m llm.qwen4_split.server models\Qwen4-35B-A3B-int4-ov --last 28 --remote http://<PC 1>:8766
```

In the app choose LM Studio as the backend, with the address
`http://127.0.0.1:8081`. The model appears as `qwen4-35b-split`.

`--whole` is how many layers stay on PC 1's card with their experts, `--last` the
last layer of PC 1. `GPU.1` instead of `GPU` picks the second card of a PC. If
`openvino_mtp_model.xml` is in the model folder, its small draft head is used to
guess words (see below); `VH_SPLIT_GUESS=0` turns that off.

## Running it with llama.cpp

Build `split.dll` and the patched `llama.dll` once. The official b13077 Vulkan
release, unpacked, provides everything else:

```powershell
powershell -ExecutionPolicy Bypass -File llm\qwen4_split\llama_build\build.ps1 -Release C:\llama-b13077 -Out C:\qwen4-split
```

Copy that folder to the other PC, and cut the GGUF (b13077's `qwen4exp` files,
sharded or not) into two files:

```powershell
python llm\qwen4_split\llama_build\cut_gguf.py models\Qwen4-35B-A3B-GGUF Qwen4-0-28.gguf 0 28
python llm\qwen4_split\llama_build\cut_gguf.py models\Qwen4-35B-A3B-GGUF Qwen4-29-39.gguf 29 39
```

**PC 1**, then **PC 2** (with the token set as above on both, and
`VH_SPLIT_PROMPT_CHUNK` on PC 2):

```powershell
python -m llm.qwen4_split.node_llama C:\qwen4-split Qwen4-0-28.gguf --whole 22 --last 28
python -m llm.qwen4_split.server models\Qwen4-35B-A3B-int4-ov --llama C:\qwen4-split --gguf Qwen4-29-39.gguf --remote http://<PC 1>:8766
```

The folder in the last line is only read for its tokenizer. At start PC 2 asks for
the capital of France and stops if the answer is not Paris: a half that loaded
wrongly still answers, with nonsense.

## Choosing the layers

Too much on a card does not fail. It spills into shared memory and every word
becomes many times slower: with 12 instead of 11 layers the A750 beside a desktop
wrote 1 token a second. With the experts in RAM, more layers there cost little
when writing and more when reading:

| on the B580 / through RAM / on the A750 | reads | writes |
|---|---|---|
| 22 / 7 / 11 | 778 tokens a second | 17-21 |
| 23 / 7 / 10 | 714 | 21 |
| 22 / 9 / 9 | 640 | 19 |

These are OpenVINO without guessing, with a 948-token prompt.

## What made it fast

- **The cut goes through the experts.** OpenVINO places whole layers on a device.
  `moe.py` cuts inside them, so for layers 22-28 only the experts run on the
  processor and the attention stays on the card.
- **Both cards read at once.** A prompt goes through in pieces; PC 2 does one while
  PC 1 is at the next.
- **Both cards write at once** (OpenVINO). PC 1 starts on a guess of the next word
  while PC 2 finishes this one. The model's own draft head guesses, on PC 2's
  processor: 57% right for talk, 78% for code. A wrong guess is undone inside the
  model, and the model itself still picks every word. 19.0 -> 25.7 tokens a second.
- **One step rewritten for the A750.** OpenVINO 2027.0 merges Qwen 4's stream mixer
  into one operation that takes 1.74 ms there, twice a layer. `unfuse` writes it so
  that it does not merge: 9 layers went from 47 to 20 ms.
- **The same start is read once.** Both halves keep their state after the fixed start
  of a prompt and go on from it.
- **No slowing down by Windows.** It saves power on programs whose window is
  minimized: 24 -> 19 ms a word on PC 2 once that was switched off.
- **Small memory blocks for llama.cpp.** It asks for up to 2 GB at once, and Windows
  then put 1.9 GB into ordinary RAM with room left on the card: 29 ms a word. In
  blocks of 256 MB it is 9.4.

## What was checked

- Guessing against taking turns: 600 words with right, wrong and dropped guesses gave
  the same scores, difference 0.0.
- The two llama.cpp halves against one piece, on the processor with 8 layers: the same
  scores, difference 0.0. The full halves were not compared word for word with the
  whole model.
- A 48-question quiz: 48 right with OpenVINO, 47 with llama.cpp.

## Limits

- Windows, and Intel Arc is all it was measured on.
- One conversation at a time and text only. It thinks first only when a request asks for it
  (`chat_template_kwargs: {"enable_thinking": true}`).
- It knows Qwen 4 35B-A3B's 40 layers and Qwen3.8-27B's 64. Other models need changes.
- The patch fits llama.cpp b13077. It is MIT-licensed like llama.cpp itself
  (`llm/qwen4_split/llama_build/LICENSE-llama.cpp`).
