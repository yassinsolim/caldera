"""Convert a Qwen3-MoE / GPT-OSS / Mixtral GGUF or HuggingFace safetensors directory into a .caldera pack.

Usage:
    python3 tools/convert/qwen3_moe.py --gguf MODEL.gguf --out MODEL.caldera [--name NAME] [--force]
    python3 tools/convert/qwen3_moe.py --hf-dir HF_DIR --out MODEL.caldera [--q8-0] [--name NAME] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import ggufq  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402

TYPE_ID = {"F32": 0, "F16": 1, "Q8_0": 8, "BF16": 30, "F8_E4M3": 44}

HF_ARCH_MAP = {
    "Qwen3MoeForCausalLM": "qwen3_moe",
    "GptOssForCausalLM": "gpt_oss",
    "MixtralForCausalLM": "mixtral",
}


def _fingerprint(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    size = path.stat().st_size
    chunk = 64 * 1024 * 1024
    with path.open("rb") as f:
        h.update(f.read(min(chunk, size)))
        if size > chunk:
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    h.update(size.to_bytes(8, "little"))
    return h.hexdigest()


def _convert_gguf(gguf_paths: list[pathlib.Path], out: pathlib.Path, name: str | None, force: bool) -> None:
    shards = []
    for p in gguf_paths:
        shards.extend(S.expand_shards(p))
    g0 = GGUFFile(str(shards[0]))
    kv = dict(g0.kv)
    arch = kv.get("general.architecture", "qwen3_moe")
    model_name = name or kv.get("general.name") or shards[0].stem

    partial, w = S.stage_pack(out)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            tok_dir = pathlib.Path(tmp) / "tokenizer"
            if tok_dir.is_dir():
                for p in sorted(q for q in tok_dir.iterdir() if q.is_file()):
                    w.add_file(f"tokenizer/{p.name}", str(p))

            parts = []
            tens_meta = {}
            for sp in shards:
                gf = GGUFFile(str(sp))
                for t in gf.tensors:
                    parts.append((str(sp), t.data_offset, t.nbytes))
                    tens_meta[t.name] = {
                        "type": t.type_name,
                        "type_id": int(t.type_id),
                        "shape": [int(d) for d in t.ne],
                        "bytes": int(t.nbytes),
                    }
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            for tname, off in zip(tens_meta, offs):
                tens_meta[tname]["offset"] = off

            meta = {
                "format": "basalt",
                "version": 2,
                "name": model_name,
                "arch": arch,
                "converter": {"tool": "tools/convert/qwen3_moe.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": _fingerprint(p)} for p in shards],
                "gguf_kv": kv,
                "tensors": tens_meta,
            }
            w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.finish()
        S.publish_pack(partial, out, force)
        ok = True
    finally:
        if not ok:
            partial.unlink(missing_ok=True)


def _load_safetensors_index(hf_dir: pathlib.Path) -> tuple[dict[str, pathlib.Path], dict]:
    from safetensors import safe_open  # type: ignore

    idx = hf_dir / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text("utf-8"))["weight_map"]
        shards = sorted({hf_dir / f for f in wm.values()})
        return {k: hf_dir / v for k, v in wm.items()}, {s: safe_open(str(s), framework="numpy") for s in shards}
    single = hf_dir / "model.safetensors"
    if not single.is_file():
        raise SystemExit(f"convert: no model.safetensors or model.safetensors.index.json in {hf_dir}")
    f = safe_open(str(single), framework="numpy")
    return {k: single for k in f.keys()}, {single: f}


def _hf_map_name(hf_name: str) -> str | None:
    if hf_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf_name == "model.norm.weight":
        return "output_norm.weight"
    if hf_name == "lm_head.weight":
        return "output.weight"
    if not hf_name.startswith("model.layers."):
        return None
    parts = hf_name.split(".", 3)
    if len(parts) < 4:
        return None
    layer, rest = parts[2], parts[3]
    table = {
        "input_layernorm.weight": f"blk.{layer}.attn_norm.weight",
        "post_attention_layernorm.weight": f"blk.{layer}.ffn_norm.weight",
        "self_attn.q_proj.weight": f"blk.{layer}.attn_q.weight",
        "self_attn.q_proj.bias": f"blk.{layer}.attn_q.bias",
        "self_attn.k_proj.weight": f"blk.{layer}.attn_k.weight",
        "self_attn.k_proj.bias": f"blk.{layer}.attn_k.bias",
        "self_attn.v_proj.weight": f"blk.{layer}.attn_v.weight",
        "self_attn.v_proj.bias": f"blk.{layer}.attn_v.bias",
        "self_attn.o_proj.weight": f"blk.{layer}.attn_output.weight",
        "self_attn.o_proj.bias": f"blk.{layer}.attn_output.bias",
        "self_attn.q_norm.weight": f"blk.{layer}.attn_q_norm.weight",
        "self_attn.k_norm.weight": f"blk.{layer}.attn_k_norm.weight",
        "mlp.gate.weight": f"blk.{layer}.ffn_gate_inp.weight",
        "mlp.router.weight": f"blk.{layer}.ffn_gate_inp.weight",
        "mlp.router.bias": f"blk.{layer}.ffn_gate_inp.bias",
        "block_sparse_moe.gate.weight": f"blk.{layer}.ffn_gate_inp.weight",
        "mlp.shared_expert.gate_proj.weight": f"blk.{layer}.ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj.weight": f"blk.{layer}.ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj.weight": f"blk.{layer}.ffn_down_shexp.weight",
        "mlp.shared_expert_gate.weight": f"blk.{layer}.ffn_gate_inp_shexp.weight",
    }
    if rest in table:
        return table[rest]
    m = re.match(r"^(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w3|w2)\.(weight|bias)$", rest)
    if m:
        ex, proj, kind = m.group(1), m.group(2), m.group(3)
        proj_map = {"gate_proj": "gate", "w1": "gate", "up_proj": "up", "w3": "up", "down_proj": "down", "w2": "down"}
        return f"blk.{layer}.ffn_{proj_map[proj]}_exps.{ex}.{kind}"
    return None


def _convert_hf(hf_dir: pathlib.Path, out: pathlib.Path, q8_0: bool, name: str | None, force: bool) -> None:
    cfg = json.loads((hf_dir / "config.json").read_text("utf-8"))
    archs = cfg.get("architectures") or ["Qwen3MoeForCausalLM"]
    arch = HF_ARCH_MAP.get(archs[0], "qwen3_moe")
    model_name = name or hf_dir.name

    n_embd = int(cfg["hidden_size"])
    n_head = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_head))
    head_dim = int(cfg.get("head_dim", n_embd // n_head))
    n_expert = int(cfg.get("num_experts", cfg.get("num_local_experts", 0)))
    n_used = int(cfg.get("num_experts_per_tok", 0))
    n_ff_exp = int(cfg.get("moe_intermediate_size", cfg.get("intermediate_size", 0)))
    n_ff_shared = int(cfg.get("shared_expert_intermediate_size", 0))

    kv = {
        "general.architecture": arch,
        "general.name": model_name,
        f"{arch}.block_count": int(cfg["num_hidden_layers"]),
        f"{arch}.embedding_length": n_embd,
        f"{arch}.expert_count": n_expert,
        f"{arch}.expert_used_count": n_used,
        f"{arch}.expert_feed_forward_length": n_ff_exp,
        f"{arch}.attention.head_count": n_head,
        f"{arch}.attention.head_count_kv": n_kv,
        f"{arch}.attention.key_length": head_dim,
        f"{arch}.attention.value_length": head_dim,
        f"{arch}.attention.layer_norm_rms_epsilon": float(cfg.get("rms_norm_eps", 1e-6)),
        f"{arch}.context_length": int(cfg.get("max_position_embeddings", 32768)),
        f"{arch}.rope.dimension_count": head_dim,
        f"{arch}.rope.freq_base": float(cfg.get("rope_theta", 10000.0)),
    }
    if n_ff_shared > 0:
        kv[f"{arch}.expert_shared_feed_forward_length"] = n_ff_shared
    if cfg.get("sliding_window"):
        kv[f"{arch}.attention.sliding_window"] = int(cfg["sliding_window"])
    if cfg.get("norm_topk_prob") is not None:
        kv[f"{arch}.norm_topk_prob"] = bool(cfg["norm_topk_prob"])
    if cfg.get("tie_word_embeddings"):
        kv[f"{arch}.tie_word_embeddings"] = True

    weight_map, handles = _load_safetensors_index(hf_dir)
    partial, w = S.stage_pack(out)
    ok = False
    try:
        for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            src = hf_dir / fname
            if src.is_file():
                w.add_file(f"tokenizer/{fname}", str(src))

        parts = []
        tens_meta = {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp) / "tensors.bin"
            with tmp_path.open("wb") as tf:
                for hf_name, shard in weight_map.items():
                    gname = _hf_map_name(hf_name)
                    if gname is None:
                        continue
                    arr = handles[shard].get_tensor(hf_name)
                    if arr.ndim == 2 and q8_0 and gname.startswith("blk.") and gname.endswith(".weight") and "norm" not in gname:
                        f32 = arr.astype(np.float32)
                        raw = ggufq.quantize_q8_0(f32)
                        tname, tid = "Q8_0", TYPE_ID["Q8_0"]
                        shape = [int(arr.shape[1]), int(arr.shape[0])]
                    elif arr.ndim == 1 or "norm" in gname or gname.endswith(".bias"):
                        raw = arr.astype(np.float32).tobytes()
                        tname, tid = "F32", TYPE_ID["F32"]
                        shape = [int(d) for d in reversed(arr.shape)]
                    else:
                        if arr.dtype == np.float32:
                            u16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
                        elif arr.dtype == np.uint16:
                            u16 = arr
                        else:
                            u16 = (arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
                        raw = u16.tobytes()
                        tname, tid = "BF16", TYPE_ID["BF16"]
                        shape = [int(d) for d in reversed(arr.shape)]
                    off = tf.tell()
                    tf.write(raw)
                    parts.append((str(tmp_path), off, len(raw)))
                    tens_meta[gname] = {
                        "type": tname,
                        "type_id": tid,
                        "shape": shape,
                        "bytes": len(raw),
                    }
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            for tname, off in zip(tens_meta, offs):
                tens_meta[tname]["offset"] = off

        meta = {
            "format": "basalt",
            "version": 2,
            "name": model_name,
            "arch": arch,
            "converter": {"tool": "tools/convert/qwen3_moe.py"},
            "gguf_kv": kv,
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", type=pathlib.Path, nargs="+", help="Input GGUF file(s)")
    ap.add_argument("--hf-dir", type=pathlib.Path, help="Input HuggingFace safetensors directory")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output .caldera pack path")
    ap.add_argument("--name", default=None, help="Override model name")
    ap.add_argument("--q8-0", action="store_true", help="Quantize 2D linear weights to Q8_0 (HF conversion)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output pack")
    args = ap.parse_args()
    if bool(args.gguf) == bool(args.hf_dir):
        raise SystemExit("pass either --gguf or --hf-dir")
    if args.gguf:
        _convert_gguf(args.gguf, args.out, args.name, args.force)
    else:
        _convert_hf(args.hf_dir, args.out, args.q8_0, args.name, args.force)


if __name__ == "__main__":
    main()
