# Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 30B (Apache-2.0): a dense model that reads text and images, with Meta's DFlash 2 drafter. It runs on
one Radeon card with the same command as any model: `basalt serve PACK`. What it supports next to the others:
[models](index.md).

## Pack

Download a pack; Caldera has no converter for this model's checkpoint. What the files hold:
[model file](../model-file/museglimmer.md).

| Pack | File | Weights on the card | With `--spec 0` |
| --- | ---: | ---: | ---: |
| `Muse-Glimmer-1.5-30B-NVFP4.basalt` | 17.98 GiB | 15.6 GiB | 13.9 GiB |
| `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` | 15.32 GiB | 13.0 GiB | 11.2 GiB |
| `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` | 13.86 GiB | 11.5 GiB | 9.8 GiB |
| `Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt` | 12.39 GiB | 10.0 GiB | 8.3 GiB |
| `Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt` | 10.93 GiB | 8.6 GiB | 6.8 GiB |

The NVFP4 pack is on Hugging Face from [jesdga](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) and, as the same file, from
[yassinsolim](https://huggingface.co/yassinsolim/Muse-Glimmer-1.5-Caldera). The STQ packs are from
[florian862-art](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt). The weights on the card are counted from the
tensors' sizes: everything in the file but the token embedding and the vision tower, which stay in RAM. Caches, buffers and the
reserve come on top ([memory](#memory)).

- **Which pack:** the NVFP4 pack is for a 24 GB card, the 3.00bpw and smaller STQ packs for 16 GB. The 3.50bpw pack sits between them.
- **Not loaded:** the STQ files whose name ends in `-STQDrafter` (their drafter is trellis-coded too, and the engine reads only an
  NVFP4 drafter), and 8-bit (MXFP8) packs.

```sh
basalt serve Muse-Glimmer-1.5-30B-NVFP4.basalt --max-context 65536 --vision dynamic
basalt serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --kv int8 --max-context 131072
```

A start that does not fit is refused and says to lower `--max-context`.

## Architecture

The `museglimmer` architecture (code in `src/models/museglimmer`): 52 layers, 6,656 wide, dense.

- **Attention:** 32 query heads, 2 key/value heads of 128. Every fourth layer (3, 7, ..., 51; 13 in all) attends every position
  and has no rotary positions; the other 39 attend a window of 2,048 with rotary positions. Queries and keys pass a weightless RMS
  norm; a sigmoid gate per query channel scales the attention's output.
- **MLP:** SwiGLU, 19,968 wide.
- **Norms:** centered RMS norms (weight `1 + w`) before and after the attention and the MLP.
- **Head:** 202,048 tokens, softcapped (`20 tanh(x / 20)` after a fixed scale).

## Arithmetic

- **Decode:** the weights are read once per window of up to 16 rows, against 16-bit activations. A row's result does not depend on
  the rows beside it, so greedy output is the same with and without the drafter.
- **Prompt:** chunks of up to 1,024 positions, ending on a grid of 1,024. A piece that ends within its chunk's first 16 rows runs as
  a decode window.

What a prompt chunk's activations are rounded to depends on the pack and the card:

| Pack | RDNA 4 (`gfx12`) | RDNA 3 and 3.5 (`gfx11`) |
| --- | --- | --- |
| NVFP4 | NVFP4: the MLP's with the release's static input scales, the attention's with a scale per token | none, FP16 |
| STQ | MXFP8, a power-of-two scale per 32 values | the same MXFP8 values, multiplied in FP16 |

The quality of these packs has not been measured on Caldera, so there is no [precision](../precision/index.md) page for the model.

## Memory

- **In RAM:** the token embedding (about 0.7 GiB, page-locked; it goes to the card if the driver refuses to pin it) and, with
  `--vision dynamic`, the vision tower (1.6 GiB, page-locked).
- **Reserve:** 1 GiB of VRAM stays free by default (`--vram-reserve-mib`).
- **Caches:** each slot's 39 window layers keep rings of 3,072 positions, whatever the context. The 13 global layers keep a cell per
  position, up to `--max-context` (default 8,192, at most 1,048,576):

| `--kv` | Rings, per slot | Global layers, per position | At 131,072 | At 262,144 | At 1,048,576 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fp16` (default) | 117 MiB | 13 KiB | 1.62 GiB | 3.25 GiB | 13.0 GiB |
| `int8` | 62 MiB | 6.9 KiB | 0.86 GiB | 1.73 GiB | 6.91 GiB |
| `fp8` | 58.5 MiB | 6.5 KiB | 0.81 GiB | 1.62 GiB | 6.5 GiB |
| `nvfp4` | 117 MiB | 3.7 KiB | 0.46 GiB | 0.91 GiB | 3.66 GiB |

These are the cells' sizes, not measured VRAM use. `int8` stores signed codes with an FP16 scale per 64 channels, `fp8` unit-scale
E4M3, and `nvfp4` E2M1 codes with an E4M3 scale per 16 channels. `nvfp4` rounds the global layers alone; its rings stay FP16.

On Windows, and on Linux with a HIP runtime before 7.14, the caches are allocated in full when the engine starts, so a larger
`--max-context` costs VRAM even when no conversation uses it. With ROCm 10 on Linux they grow as a conversation does.

`--kv-resident`, which keeps part of the cache in RAM on other models, is not available on this one.

## Slots

One request runs at a time by default; [`--max-running N`](../running.md#concurrent-requests) allows up to 64. Two or three running
slots each draft a full window. With four or more each drafts a few tokens, and from 16 running slots each takes one row a round
and nothing is drafted. Slots after the first start only while the [KV pool](../architecture/continuous.md) still has room for one
conversation of `--max-context`.

## Drafter

Every pack above holds Meta's five-layer DFlash 2 drafter. It reads the outputs of layers 1, 13, 25, 37 and 49 and drafts 15 tokens in
one pass; the model checks each one. `--spec` takes 0 to 16 and defaults to 16. `--spec 0` turns drafting off and leaves the
drafter's 1.74 GiB off the card.

Prompt lookup fills a window from repeated text while the drafter is on. This model does not take `--suffix-draft`, so its length
stays at the default.

## Images

`--vision dynamic` is the only mode. The vision tower (a 50-layer ViT) stays in page-locked RAM and streams to the card two layers at a
time; it borrows the prompt's buffers and holds no VRAM between requests. If the driver refuses to pin its memory, the start fails.
A picture is resized to whole cells of 28 pixels and takes at most 4,096 tokens.

The model itself reads video, but Caldera's engine does not pass video to it yet: a request with a video is refused.

## Several cards

`--gpu 0,1 --gpu-mode split` (up to 8 cards) divides the layers in order. The main card also holds the head, sampling and the
drafter. `--gpu-mode peer` is refused: a dense model has no experts to lend.

On RDNA 3 and 3.5 the NVFP4 pack does not start on a split: its FP16 prompt path runs on one card, and the error names
`BASALT_GLIMMER_PROMPT=0`, which goes back to the release's NVFP4 activations. The STQ packs do not have this limit.

## Chat

The dialect (`serve/models/museglimmer.py`) follows the model's template. `to=self` holds the reasoning, `to=user` the answer,
`to=commentary` an update, and `to=NAME` a tool call, whose `<atem:function_calls>` block becomes JSON arguments. One turn can hold
several calls. A literal `<|`, `<image>` or `<video>` in a message reaches the model as written.

- **Reasoning effort:** `low`, `medium`, `high` and `max` (`xhigh` is the same) set the template's strength to 8, 32, 256 and 512. A
  number picks the nearest of these. Reasoning cannot be turned off: `none`, `minimal` and `enable_thinking: false` mean `low`.
- **JSON answers:** the schema of a `json_schema` response format is stated in the system message, as the template writes it.
- **Date:** the template's current date is the server's, taken again at each request. A conversation that crosses midnight is read again
  from that line on.

## Speed

The [benchmarks](../benchmarks/index.md) have no row for this model yet. `caldera-bench --community` writes one for your card
([community](../community.md)).
