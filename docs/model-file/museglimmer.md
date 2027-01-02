# Muse Glimmer 1.5 pack

What is in the Muse Glimmer 1.5 30B packs and which of them the engine reads. Where to download them and how to run them:
[guide](../models/museglimmer.md).

Caldera has no converter for this model: `tools/convert/convert.py` does not take its checkpoint, neither to build a pack nor for
`--verify`. The published packs were built with Basalt's tools, the NVFP4 pack from Meta's
[NVFP4 release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) and its
[drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) (both Apache-2.0).

## NVFP4 pack

| Part | Format |
| --- | --- |
| Each layer's attention (`attn_qgkv`, `attn_output`) and MLP (`ffn_gate`, `ffn_up`, `ffn_down`) | NVFP4 (type 45, `NVFP4_PLANES`): E2M1 codes, then the block scales (one UE4M3 byte per 16 values) in tiles; an FP32 tensor scale as `<name>.scale` |
| Token embedding, output head | NVFP4, padded with zero rows from 202,048 to 202,112 |
| The MLP's static activation scales (`<name>.input_scale`) | F32 |
| Norms | BF16; the engine applies `1 + w` |
| Drafter (`dflash.*`): feature projection `fc.0` to `fc.4`, attention, MLP | NVFP4, each with its `<name>.scale` |
| Drafter: convolutions, norms, selector | BF16 |
| Vision tower (`v.*`): `attn_qkv`, `attn_out`, `ffn_down` | MXFP8 (type 46): per 128 values four UE8M0 scale bytes, then 128 E4M3 codes |
| Vision tower: `ffn_up` | NVFP4 |
| Vision tower: patch embedding, position table, norms, biases, adapter, projection | BF16 |

`attn_qgkv` is a layer's `q_proj`, `gate_proj`, `k_proj` and `v_proj` stacked by rows into one matrix, which one product reads. The
vision tower's `attn_qkv` is stacked the same way.

The sections are `gguf` (the tensors), `tokenizer/*` (vocabulary, merges, token types, tokenizer file, chat template) and `meta`
(settings, tensor table, sources and license).

## STQ packs

A dense STQ-Trellis pack stores the layers' projections as `STQ_PAIR1` instead of NVFP4. The embedding, head, norms, drafter and vision
tower keep the formats above.

- **Types:** ids 192 to 212, for 1.50 to 4.00 bits per weight in steps of 0.125. Each projection has its own rate.
- **Sections:** the trellis tensors are in `stq`, under the same names, with their layout in `stq.layout`. `meta.stq` names the format,
  and the engine refuses a pack whose codebook is not the one it was built with.
- **Shapes:** rows and columns are multiples of 128.
- **Mixing:** any of the five projections may be STQ or NVFP4, but the three of one layer's MLP must share one of the two.

The published STQ packs replace all 260 projections (52 layers of five). Two of them, read from the files:

| Pack | Attention | MLP |
| --- | --- | --- |
| `3.50bpw-Attn4.00` | 4.00 bpw | 3.00 to 4.00 bpw |
| `3.00bpw-Attn3.50` | 3.25 to 3.75 bpw | 2.50 to 3.625 bpw |

## What the engine refuses

- A drafter stored as STQ (the published files ending in `-STQDrafter`): the error names the first drafter tensor that is not
  `NVFP4_PLANES`.
- Text projections in MXFP8 (8-bit packs).

## Verify an STQ pack

```sh
python3 tools/convert/verify_museglimmer_stq.py --pack PACK --require-full [--base NVFP4_PACK] [--checkpoint BF16_DIR]
```

reads the pack and writes nothing. It checks the section hashes, the tensor shapes and the STQ byte lengths; `--require-full` also asks for
all 260 projections. `--base` compares the unchanged tensors with the NVFP4 pack's. `--checkpoint` decodes the projections and
compares them with Meta's BF16 weights, and `--max-nmse` sets the largest error allowed. It needs NumPy.
