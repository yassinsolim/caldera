"""Convert NVIDIA Nemotron-H / Nemotron-3 (HF safetensors or GGUF `nemotron_h`) to a `.caldera` pack.

    python3 tools/convert/nemotron_h.py --checkpoint HF_DIR --out MODEL.caldera [--name NAME] [--force]
    python3 tools/convert/nemotron_h.py --gguf MODEL.gguf --out MODEL.caldera [--name NAME] [--force]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import model_sections as S  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "nemotron_h"
TYPE_ID = {"F32": 0, "F16": 1, "Q8_0": 8, "BF16": 30, "F8_E4M3": 44}


def build_kv_from_hf(cfg: dict, name: str | None = None) -> dict:
    pattern = cfg["hybrid_override_pattern"]
    n_layers = int(cfg["num_hidden_layers"])
    if len(pattern) != n_layers:
        raise S.ConvertError(f"hybrid_override_pattern length {len(pattern)} != num_hidden_layers {n_layers}")
    ssm_heads = int(cfg["mamba_num_heads"])
    ssm_head_dim = int(cfg.get("mamba_head_dim", 64))
    dt_limit = cfg.get("time_step_limit", [0.0, 1e30])
    kv = {
        "general.architecture": ARCH,
        "general.name": name or cfg.get("_name_or_path", "Nemotron-H"),
        f"{ARCH}.block_count": n_layers,
        f"{ARCH}.embedding_length": int(cfg["hidden_size"]),
        f"{ARCH}.hybrid_override_pattern": pattern,
        f"{ARCH}.context_length": int(cfg.get("max_position_embeddings", 131072)),
        f"{ARCH}.vocab_size": int(cfg["vocab_size"]),
        f"{ARCH}.attention.layer_norm_rms_epsilon": float(cfg.get("rms_norm_eps", cfg.get("layer_norm_epsilon", 1e-5))),
        f"{ARCH}.attention.head_count": int(cfg["num_attention_heads"]),
        f"{ARCH}.attention.head_count_kv": int(cfg["num_key_value_heads"]),
        f"{ARCH}.attention.key_length": int(cfg.get("head_dim", 128)),
        f"{ARCH}.ssm.state_size": int(cfg.get("ssm_state_size", 128)),
        f"{ARCH}.ssm.group_count": int(cfg.get("n_groups", 8)),
        f"{ARCH}.ssm.conv_kernel": int(cfg.get("conv_kernel", 4)),
        f"{ARCH}.ssm.inner_size": ssm_heads * ssm_head_dim,
        f"{ARCH}.ssm.time_step_rank": ssm_heads,
        f"{ARCH}.ssm.dt_min": float(dt_limit[0]) if len(dt_limit) >= 1 else 0.0,
        f"{ARCH}.ssm.dt_max": float(dt_limit[1]) if len(dt_limit) >= 2 else 1e30,
    }
    if "intermediate_size" in cfg and cfg["intermediate_size"]:
        kv[f"{ARCH}.feed_forward_length"] = int(cfg["intermediate_size"])
    if cfg.get("n_routed_experts", 0) > 0:
        kv[f"{ARCH}.expert_count"] = int(cfg["n_routed_experts"])
        kv[f"{ARCH}.expert_used_count"] = int(cfg["num_experts_per_tok"])
        kv[f"{ARCH}.expert_feed_forward_length"] = int(cfg["moe_intermediate_size"])
        kv[f"{ARCH}.expert_shared_feed_forward_length"] = int(cfg.get("moe_shared_expert_intermediate_size", 0))
        kv[f"{ARCH}.expert_weights_scale"] = float(cfg.get("routed_scaling_factor", 1.0))
        kv[f"{ARCH}.norm_topk_prob"] = bool(cfg.get("norm_topk_prob", False))
        if cfg.get("moe_latent_size"):
            kv[f"{ARCH}.moe_latent_size"] = int(cfg["moe_latent_size"])
    return kv


def map_hf_tensor_name(hf_name: str) -> str | None:
    """Map HuggingFace NemotronHForCausalLM tensor name to GGUF/Basalt tensor name."""
    if hf_name in ("backbone.embeddings.weight", "model.embed_tokens.weight"):
        return "token_embd.weight"
    if hf_name in ("backbone.norm_f.weight", "model.norm.weight"):
        return "output_norm.weight"
    if hf_name == "lm_head.weight":
        return "output.weight"
    m = re.match(r"^(?:backbone|model)\.layers\.(\d+)\.(.+)$", hf_name)
    if not m:
        return None
    il, rest = m.group(1), m.group(2)
    table = {
        "norm.weight": "attn_norm.weight",
        "mixer.in_proj.weight": "ssm_in.weight",
        "mixer.out_proj.weight": "ssm_out.weight",
        "mixer.conv1d.weight": "ssm_conv1d.weight",
        "mixer.conv1d.bias": "ssm_conv1d.bias",
        "mixer.dt_bias": "ssm_dt.bias",
        "mixer.A_log": "ssm_a",
        "mixer.D": "ssm_d",
        "mixer.norm.weight": "ssm_norm.weight",
        "mixer.q_proj.weight": "attn_q.weight",
        "mixer.k_proj.weight": "attn_k.weight",
        "mixer.v_proj.weight": "attn_v.weight",
        "mixer.o_proj.weight": "attn_output.weight",
        "mixer.up_proj.weight": "ffn_up.weight",
        "mixer.down_proj.weight": "ffn_down.weight",
        "mixer.gate.weight": "ffn_gate_inp.weight",
        "mixer.gate.e_score_correction_bias": "ffn_gate_inp.bias",
        "mixer.fc1_latent_proj.weight": "ffn_lat_down.weight",
        "mixer.fc2_latent_proj.weight": "ffn_lat_up.weight",
        "mixer.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
        "mixer.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
    }
    if rest in table:
        return f"blk.{il}.{table[rest]}"
    em = re.match(r"^mixer\.experts\.(\d+)\.(up_proj|down_proj)\.weight$", rest)
    if em:
        ex_idx, proj = em.group(1), em.group(2)
        return f"blk.{il}.ffn_{'up' if proj == 'up_proj' else 'down'}_exps.{ex_idx}.weight"
    return None


def _load_hf_tensors(ckpt_dir: pathlib.Path):
    shards = sorted(ckpt_dir.glob("*.safetensors"))
    if not shards:
        raise S.ConvertError(f"no .safetensors files in {ckpt_dir}")
    index = {}
    for p in shards:
        head, base = S.read_safetensors_header(p)
        for k, v in head.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            index[k] = (p, base + a, v["dtype"], list(v["shape"]), b - a)
    return index


def convert_checkpoint(ckpt_dir: pathlib.Path, out_path: pathlib.Path, name: str | None = None, force: bool = False):
    if out_path.exists() and not force:
        raise S.ConvertError(f"{out_path} exists; pass --force to overwrite")
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise S.ConvertError(f"{cfg_path} not found")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    kv = build_kv_from_hf(cfg, name=name)
    index = _load_hf_tensors(ckpt_dir)

    gw = GGUFWriter()
    for k, v in kv.items():
        gw.add_kv(k, v)

    tensors_meta = {}
    stream = Stream(out_path)
    gguf_offset = 0
    for hf_name, (p, off, dt, shape, nbytes) in index.items():
        gname = map_hf_tensor_name(hf_name)
        if gname is None:
            continue
        raw = np.fromfile(p, dtype=np.uint8, count=nbytes, offset=off)
        if dt == "F32":
            tid, payload = TYPE_ID["F32"], raw.tobytes()
        elif dt == "BF16":
            if gname.endswith(("norm.weight", "ssm_dt.bias", "ssm_a", "ssm_d", "ssm_conv1d.bias")):
                arr = S._bf16_to_f32(raw.view("<u2"))
                tid, payload = TYPE_ID["F32"], arr.astype("<f4").tobytes()
            else:
                tid, payload = TYPE_ID["BF16"], raw.tobytes()
        elif dt == "F16":
            arr = raw.view("<f2").astype(np.float32)
            tid, payload = TYPE_ID["F32"], arr.astype("<f4").tobytes()
        elif dt == "F8_E4M3":
            tid, payload = TYPE_ID["F8_E4M3"], raw.tobytes()
        else:
            raise S.ConvertError(f"unsupported dtype {dt} for {hf_name}")

        ne = list(reversed(shape))
        aligned = (gguf_offset + TENSOR_ALIGN - 1) & ~(TENSOR_ALIGN - 1)
        gguf_offset = aligned
        gw.add_tensor(gname, ne, tid, gguf_offset)
        tensors_meta[gname] = {"type": tid, "shape": ne, "offset": gguf_offset, "bytes": len(payload)}
        gguf_offset += len(payload)
        stream.write_tensor_bytes(gname, payload)

    meta = {"arch": ARCH, "gguf_kv": kv, "tensors": tensors_meta}
    stream.finish(meta, gw.build_header())


def convert_gguf(gguf_path: pathlib.Path, out_path: pathlib.Path, name: str | None = None, force: bool = False):
    if out_path.exists() and not force:
        raise S.ConvertError(f"{out_path} exists; pass --force to overwrite")
    if not gguf_path.is_file():
        raise S.ConvertError(f"{gguf_path} not found")
    # Pass-through pack builder for pre-converted nemotron_h GGUF files.
    raise S.ConvertError("GGUF pass-through requires tools/convert/convert.py --gguf; use --checkpoint for HF safetensors")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert Nemotron-H / Nemotron-3 checkpoint to .caldera pack")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=pathlib.Path, help="HF NemotronHForCausalLM checkpoint directory")
    src.add_argument("--gguf", type=pathlib.Path, help="GGUF nemotron_h file")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output .caldera pack path")
    ap.add_argument("--name", type=str, default=None, help="Override general.name")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output file")
    args = ap.parse_args(argv)
    if args.checkpoint:
        convert_checkpoint(args.checkpoint, args.out, name=args.name, force=args.force)
    else:
        convert_gguf(args.gguf, args.out, name=args.name, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
