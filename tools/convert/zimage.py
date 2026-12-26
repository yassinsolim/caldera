"""Convert a HuggingFace Z-Image-Turbo diffusion directory into a .caldera / .basalt pack.

Usage:
    python3 tools/convert/zimage.py --hf-dir HF_DIR --out zimage.caldera [--name NAME] [--f32] [--force]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import model_sections as S  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402


def _load_component_safetensors(comp_dir: pathlib.Path) -> tuple[dict[str, pathlib.Path], dict]:
    from safetensors import safe_open  # type: ignore

    idx = comp_dir / "diffusion_pytorch_model.safetensors.index.json"
    if not idx.is_file():
        idx = comp_dir / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text("utf-8"))["weight_map"]
        shards = sorted({comp_dir / f for f in wm.values()})
        return {k: comp_dir / v for k, v in wm.items()}, {s: safe_open(str(s), framework="numpy") for s in shards}

    for fname in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
        single = comp_dir / fname
        if single.is_file():
            f = safe_open(str(single), framework="numpy")
            return {k: single for k in f.keys()}, {single: f}
    raise SystemExit(f"zimage: no safetensors found in {comp_dir}")


def _map_dit_block(pfx: str, rest: str) -> str | None:
    table = {
        "attention_norm1.weight": f"{pfx}.attn_norm1",
        "attention_norm2.weight": f"{pfx}.attn_norm2",
        "ffn_norm1.weight": f"{pfx}.ffn_norm1",
        "ffn_norm2.weight": f"{pfx}.ffn_norm2",
        "attention.to_q.weight": f"{pfx}.w_q",
        "attention.to_k.weight": f"{pfx}.w_k",
        "attention.to_v.weight": f"{pfx}.w_v",
        "attention.to_out.0.weight": f"{pfx}.w_o",
        "attention.norm_q.weight": f"{pfx}.q_norm",
        "attention.norm_k.weight": f"{pfx}.k_norm",
        "feed_forward.w1.weight": f"{pfx}.w_gate",
        "feed_forward.w3.weight": f"{pfx}.w_up",
        "feed_forward.w2.weight": f"{pfx}.w_down",
        "adaLN_modulation.0.weight": f"{pfx}.adaln_w",
        "adaLN_modulation.0.bias": f"{pfx}.adaln_b",
    }
    return table.get(rest)


def _map_dit_name(hf_name: str) -> str | None:
    top = {
        "t_embedder.mlp.0.weight": "dit.t_mlp_w1",
        "t_embedder.mlp.0.bias": "dit.t_mlp_b1",
        "t_embedder.mlp.2.weight": "dit.t_mlp_w2",
        "t_embedder.mlp.2.bias": "dit.t_mlp_b2",
        "all_x_embedder.2-1.weight": "dit.x_emb_w",
        "all_x_embedder.2-1.bias": "dit.x_emb_b",
        "x_embedder.proj.weight": "dit.x_emb_w",
        "x_embedder.proj.bias": "dit.x_emb_b",
        "cap_embedder.0.weight": "dit.cap_norm_w",
        "cap_embedder.1.weight": "dit.cap_emb_w",
        "cap_embedder.1.bias": "dit.cap_emb_b",
        "all_final_layer.2-1.norm_final.weight": "dit.final_norm_w",
        "all_final_layer.2-1.adaLN_modulation.1.weight": "dit.final_adaln_w",
        "all_final_layer.2-1.adaLN_modulation.1.bias": "dit.final_adaln_b",
        "all_final_layer.2-1.linear.weight": "dit.final_proj_w",
        "all_final_layer.2-1.linear.bias": "dit.final_proj_b",
    }
    if hf_name in top:
        return top[hf_name]
    for group in ("noise_refiner", "context_refiner", "layers"):
        prefix = f"{group}."
        if hf_name.startswith(prefix):
            parts = hf_name[len(prefix):].split(".", 1)
            if len(parts) == 2:
                return _map_dit_block(f"dit.{group}.{parts[0]}", parts[1])
    return None


def _map_vae_res(pfx: str, rest: str) -> str | None:
    table = {
        "norm1.weight": f"{pfx}.norm1_w",
        "norm1.bias": f"{pfx}.norm1_b",
        "conv1.weight": f"{pfx}.conv1_w",
        "conv1.bias": f"{pfx}.conv1_b",
        "norm2.weight": f"{pfx}.norm2_w",
        "norm2.bias": f"{pfx}.norm2_b",
        "conv2.weight": f"{pfx}.conv2_w",
        "conv2.bias": f"{pfx}.conv2_b",
        "conv_shortcut.weight": f"{pfx}.skip_w",
        "conv_shortcut.bias": f"{pfx}.skip_b",
    }
    return table.get(rest)


def _map_vae_name(hf_name: str) -> str | None:
    top = {
        "post_quant_conv.weight": "vae.post_quant_w",
        "post_quant_conv.bias": "vae.post_quant_b",
        "decoder.conv_in.weight": "vae.conv_in_w",
        "decoder.conv_in.bias": "vae.conv_in_b",
        "decoder.conv_norm_out.weight": "vae.conv_norm_out_w",
        "decoder.conv_norm_out.bias": "vae.conv_norm_out_b",
        "decoder.conv_out.weight": "vae.conv_out_w",
        "decoder.conv_out.bias": "vae.conv_out_b",
    }
    if hf_name in top:
        return top[hf_name]
    if hf_name.startswith("decoder.mid_block.resnets."):
        parts = hf_name[len("decoder.mid_block.resnets."):].split(".", 1)
        if len(parts) == 2:
            idx = int(parts[0]) + 1
            return _map_vae_res(f"vae.mid.res{idx}", parts[1])
    if hf_name.startswith("decoder.mid_block.attentions.0."):
        rest = hf_name[len("decoder.mid_block.attentions.0."):]
        attn_map = {
            "group_norm.weight": "vae.mid.attn.norm_w",
            "group_norm.bias": "vae.mid.attn.norm_b",
            "to_q.weight": "vae.mid.attn.q_w",
            "to_q.bias": "vae.mid.attn.q_b",
            "to_k.weight": "vae.mid.attn.k_w",
            "to_k.bias": "vae.mid.attn.k_b",
            "to_v.weight": "vae.mid.attn.v_w",
            "to_v.bias": "vae.mid.attn.v_b",
            "to_out.0.weight": "vae.mid.attn.proj_w",
            "to_out.0.bias": "vae.mid.attn.proj_b",
        }
        return attn_map.get(rest)
    if hf_name.startswith("decoder.up_blocks."):
        parts = hf_name[len("decoder.up_blocks."):].split(".", 1)
        if len(parts) == 2:
            ub_idx, rest = parts
            if rest.startswith("resnets."):
                rparts = rest[len("resnets."):].split(".", 1)
                if len(rparts) == 2:
                    return _map_vae_res(f"vae.up.{ub_idx}.res.{rparts[0]}", rparts[1])
            if rest == "upsamplers.0.conv.weight":
                return f"vae.up.{ub_idx}.upsample_w"
            if rest == "upsamplers.0.conv.bias":
                return f"vae.up.{ub_idx}.upsample_b"
    return None


def _encode_array(arr: np.ndarray, force_f32: bool) -> tuple[bytes, str]:
    if force_f32 or arr.ndim <= 1:
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes(), "F32"
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr).tobytes(), "BF16"
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
    return bf16.tobytes(), "BF16"


def build_zimage_config(hf_dir: pathlib.Path) -> dict[str, Any]:
    t_cfg = json.loads((hf_dir / "transformer" / "config.json").read_text("utf-8"))
    v_cfg = json.loads((hf_dir / "vae" / "config.json").read_text("utf-8"))
    sched_path = hf_dir / "scheduler" / "scheduler_config.json"
    s_cfg = json.loads(sched_path.read_text("utf-8")) if sched_path.is_file() else {}

    dim = int(t_cfg.get("dim", 3840))
    n_heads = int(t_cfg.get("n_heads", 30))
    n_kv_heads = int(t_cfg.get("n_kv_heads", n_heads))
    head_dim = dim // n_heads
    patch_sizes = t_cfg.get("all_patch_size") or [2]
    ch_mult = list(v_cfg.get("block_out_channels", [128, 256, 512, 512]))
    base_ch = int(ch_mult[0]) if ch_mult else 128
    vae_mult = [int(c // base_ch) for c in ch_mult] if ch_mult else [1, 2, 4, 4]

    return {
        "in_channels": int(t_cfg.get("in_channels", 16)),
        "dim": dim,
        "n_layers": int(t_cfg.get("n_layers", 30)),
        "n_refiner_layers": int(t_cfg.get("n_refiner_layers", 2)),
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "ffn_dim": int(dim * 8 // 3),
        "patch_size": int(patch_sizes[0]),
        "cap_feat_dim": int(t_cfg.get("cap_feat_dim", 2560)),
        "t_scale": float(t_cfg.get("t_scale", 1000.0)),
        "rope_theta": float(t_cfg.get("rope_theta", 256.0)),
        "axes_dims": [int(x) for x in t_cfg.get("axes_dims", [32, 48, 48])],
        "norm_eps": float(t_cfg.get("norm_eps", 1e-5)),
        "default_steps": 8,
        "scheduler_shift": float(s_cfg.get("shift", 3.0)),
        "vae_latent_channels": int(v_cfg.get("latent_channels", 16)),
        "vae_scale_factor": 1 << max(len(vae_mult) - 1, 0),
        "vae_scaling_factor": float(v_cfg.get("scaling_factor", 0.3611)),
        "vae_shift_factor": float(v_cfg.get("shift_factor", 0.1159)),
        "vae_base_channels": base_ch,
        "vae_ch_mult": vae_mult,
        "vae_num_res_blocks": int(v_cfg.get("layers_per_block", 2)),
        "vae_num_groups": int(v_cfg.get("norm_num_groups", 32)),
    }


def convert_zimage(hf_dir: pathlib.Path, out: pathlib.Path, name: str | None, force_f32: bool, force: bool) -> None:
    model_index = hf_dir / "model_index.json"
    if not model_index.is_file():
        raise SystemExit(f"zimage: missing {model_index}")

    zcfg = build_zimage_config(hf_dir)
    model_name = name or hf_dir.name

    dit_map, dit_handles = _load_component_safetensors(hf_dir / "transformer")
    vae_map, vae_handles = _load_component_safetensors(hf_dir / "vae")

    partial, w = S.stage_pack(out)
    ok = False
    try:
        parts: list[bytes] = []
        tens_meta: dict[str, dict[str, Any]] = {}

        for hf_name, shard in dit_map.items():
            cname = _map_dit_name(hf_name)
            if cname is None:
                continue
            arr = dit_handles[shard].get_tensor(hf_name)
            raw, dtype = _encode_array(arr, force_f32)
            parts.append(raw)
            tens_meta[cname] = {"type": dtype, "shape": [int(d) for d in arr.shape], "bytes": len(raw)}

        for hf_name, shard in vae_map.items():
            cname = _map_vae_name(hf_name)
            if cname is None:
                continue
            arr = vae_handles[shard].get_tensor(hf_name)
            raw, dtype = _encode_array(arr, force_f32)
            parts.append(raw)
            tens_meta[cname] = {"type": dtype, "shape": [int(d) for d in arr.shape], "bytes": len(raw)}

        offs = w.add_parts("weights", parts, TENSOR_ALIGN)
        for tname, off in zip(tens_meta, offs):
            tens_meta[tname]["offset"] = off

        meta = {
            "format": "basalt",
            "version": 2,
            "name": model_name,
            "arch": "zimage",
            "converter": {"tool": "tools/convert/zimage.py"},
            "zimage_config": zcfg,
            "tensors": tens_meta,
        }
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.finish()
        S.publish_pack(partial, out, force)
        ok = True
    finally:
        if not ok:
            partial.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert HF Z-Image-Turbo to a .caldera / .basalt diffusion pack")
    ap.add_argument("--hf-dir", type=pathlib.Path, required=True, help="HF Z-Image-Turbo directory")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output pack path")
    ap.add_argument("--name", help="Override display name")
    ap.add_argument("--f32", action="store_true", help="Store all tensors as F32")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output pack")
    args = ap.parse_args()
    convert_zimage(args.hf_dir, args.out, args.name, args.f32, args.force)


if __name__ == "__main__":
    main()
