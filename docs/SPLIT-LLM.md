# One language model, two PCs

A 27-billion-parameter model on two mid-range graphics cards in two different
computers, joined over the home network, answering at reading speed. Neither
card can hold it alone.

| | |
|---|---|
| Model | [OpenVINO/Qwen3.8-27B-int4-ov](https://huggingface.co/OpenVINO/Qwen3.8-27B-int4-ov), 14.9 GB |
| PC 1 | Intel Arc B580, 12 GB - layers 0-48 |
| PC 2 | Intel Arc A750, 8 GB - layers 49-63 and the output |
| Link | ordinary home LAN |
| Speed | **14.6 tokens a second**, first word 0.17 s (warm), measured through the app's own LM Studio backend |

Measured 2026-12-04. The same model on the same hardware other ways:

| How | Tokens a second |
|---|---|
| This split (OpenVINO, B580 + A750 over the LAN) | **14.6** |
| llama.cpp's own RPC split of the GGUF, SYCL | 4.2 |
| llama.cpp RPC, Vulkan | 2.9 |
| OpenVINO GenAI on the B580 with the rest in RAM (`HETERO:GPU,CPU`) | 0.9 |
| llama.cpp on the B580 alone, spilling to RAM | 1.2-2.5 |

OpenVINO GenAI spreads a model over several GPUs only inside one computer.
This cuts the model at a layer boundary when it is read, runs the first half
on one PC and the rest on the other, and sends only the hidden state between
them - about 20 KB per word.

## Running it

Both PCs need Python with `openvino` 2026.5 or newer (Qwen3.5-family models
need it), `transformers` and `numpy`, this repository, and the model folder.

**PC 1** (the bigger card) serves the first half on the LAN:

```powershell
$env:VH_SPLIT_TOKEN = "<16+ characters, the same on both PCs>"
python -m llm.ov_split_node D:\models\Qwen3.8-27B-int4-ov --cut 48 --device GPU
```

Its firewall has to let that Python in on port 8766. Every request must carry
the token.

**PC 2** runs the rest and an OpenAI-style endpoint:

```powershell
$env:VH_SPLIT_TOKEN = "<the same>"
python -m llm.ov_split_server D:\models\Qwen3.8-27B-int4-ov --cut 48 --remote http://<PC 1>:8766 --device GPU
```

In the app, choose LM Studio as the backend and set its address to
`http://127.0.0.1:8081`. The model appears as `qwen3.8-27b-int4-ov` (or what
`--name` says). Anything else that speaks the OpenAI chat protocol can use it
too.

`python -m llm.ov_split_chat <model> --cut 48 --remote http://<PC 1>:8766`
prints the speed of two short runs without the endpoint.

## Choosing the cut

`--cut N` is the last layer on PC 1. Layers of this model weigh about 0.19 GB
each. Put as many on the bigger card as fit in its *free* memory - a monitor
plugged into it and programs such as Steam take 1.5 GB or more of a 12 GB card -
with about 1.1 GB to spare for the state, the compiled kernels and the
activations. `llm.ov_split.suggest_cut(layer_weight_bytes(model), free_gb)`
does the sum from the model's own weights.

When a card is too full, it does not fail - it spills into shared memory and
every word slows down tenfold. Seen while measuring: with cut 52 the B580
(also driving a monitor, with Steam open) reached 11.4 of 12 GB and the speed
fell to 2.4 tokens a second; cut 48 moved 0.8 GB to the A750 and it was back
to 14.6. The log line of every answer says where the time went:

```
[split] prompt 43 tok, first word 173 ms, 89 tok at 14.4 tok/s, 6.4 s (per word: other PC + network 39 ms, here 29 ms)
```

A number in the hundreds on either side means that side's card is full.

## What made it fast

- **Each half owns exactly the state it reads.** Qwen3.8 keeps 128 state
  variables (attention KV cache and Gated-DeltaNet state). Assigning them by
  name put 7 in the wrong half; following each output back to the states it
  reads does not.
- **Only the last position is scored.** The exported model scores every
  position of the prompt - 1.7 GB of float32 for a 1,700-token prompt, which
  stays allocated and pushed the 8 GB card into shared memory.
- **No Nagle delay.** One small request and reply per word: with Nagle's
  algorithm on, each reply waited ~200 ms for a delayed ACK (225 ms per word
  over the LAN against 36 ms on one PC). Both ends set `TCP_NODELAY`.
- **`localhost` answers at once.** On loopback the endpoint also listens on
  IPv6 `::1`; Windows tries that first, and an IPv4-only server cost every
  request about 2 s.

## Limits

- One conversation at a time: the halves keep their state between words.
- Text only: images in a request are dropped.
- Tested with Qwen3.5-family models exported by Optimum Intel. Other
  architectures need the same input names (`inputs_embeds`, `attention_mask`,
  `position_ids`, `beam_idx`) and layer names containing `layers.<n>`.
- `--cut` left out serves a model that fits one card, whole: Qwen3.5-9B on the
  B580 answered at 52 tokens a second this way, against 38 under llama.cpp.
