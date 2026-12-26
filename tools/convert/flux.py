"""Convert HuggingFace FLUX.1-schnell / FLUX.1-dev safetensors into a .caldera/.basalt pack.

    python3 tools/convert/flux.py --input MODEL_DIR_OR_SAFETENSORS --out flux1-schnell.caldera [--variant schnell|dev] [--name NAME] [--force]
    python3 tools/convert/flux.py --verify flux1-schnell.caldera
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import struct
import sys
from uuid import uuid4

HERE = pathlib.Path(__file__).resolve().parent
TOOLS_DIR = HERE.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from model_file import ModelFile, ModelWriter, Stream, TENSOR_ALIGN  # noqa: E402

COPY_CHUNK = 16 << 20
SAFETENSORS_HEADER_MAX = 64 << 20

FLUX_DEFAULTS = {
    "schnell": {
        "variant": "schnell",
        "num_layers": 19,
        "num_single_layers": 38,
        "hidden_size": 3072,
        "num_attention_heads": 24,
        "attention_head_dim": 128,
        "latent_channels": 16,
        "patch_size": 2,
        "in_channels": 64,
        "out_channels": 64,
        "vae_scale_factor": 8,
        "joint_attention_dim": 4096,
        "pooled_projection_dim": 768,
        "mlp_ratio": 4.0,
        "rope_theta": 10000.0,
        "axes_dims_rope": [16, 56, 56],
        "guidance_embeds": False,
        "default_num_steps": 4,
        "default_guidance_scale": 0.0,
    },
    "dev": {
        "variant": "dev",
        "num_layers": 19,
        "num_single_layers": 38,
        "hidden_size": 3072,
        "num_attention_heads": 24,
        "attention_head_dim": 128,
        "latent_channels": 16,
        "patch_size": 2,
        "in_channels": 64,
        "out_channels": 64,
        "vae_scale_factor": 8,
        "joint_attention_dim": 4096,
        "pooled_projection_dim": 768,
        "mlp_ratio": 4.0,
        "rope_theta": 10000.0,
        "axes_dims_rope": [16, 56, 56],
        "guidance_embeds": True,
        "default_num_steps": 50,
        "default_guidance_scale": 3.5,
    },
}


class FluxConvertError(Exception):
    """Raised when a FLUX checkpoint cannot be read or converted."""


def read_safetensors_header(path: pathlib.Path) -> tuple[dict, int]:
    """Return (header_dict, data_start_offset) from a .safetensors file."""
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise FluxConvertError(f"{path}: truncated safetensors header length")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > SAFETENSORS_HEADER_MAX:
            raise FluxConvertError(f"{path}: invalid safetensors header length {header_len}")
        raw_hdr = f.read(header_len)
        if len(raw_hdr) != header_len:
            raise FluxConvertError(f"{path}: truncated safetensors header")
    try:
        hdr = json.loads(raw_hdr.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FluxConvertError(f"{path}: invalid JSON header: {e}") from e
    if not isinstance(hdr, dict):
        raise FluxConvertError(f"{path}: safetensors header must be a JSON object")
    return hdr, 8 + header_len


def discover_safetensors_sources(input_path: pathlib.Path) -> tuple[list[pathlib.Path], pathlib.Path | None]:
    """Locate safetensors shard(s) and optional config.json from a file or HF directory."""
    if input_path.is_file():
        if input_path.suffix != ".safetensors":
            raise FluxConvertError(f"{input_path}: expected a .safetensors file or directory")
        cfg = input_path.parent / "config.json"
        return [input_path], (cfg if cfg.is_file() else None)

    if not input_path.is_dir():
        raise FluxConvertError(f"{input_path}: path does not exist")

    search_dirs = [input_path]
    if (input_path / "transformer").is_dir():
        search_dirs.insert(0, input_path / "transformer")

    for d in search_dirs:
        cfg = d / "config.json"
        cfg_path = cfg if cfg.is_file() else None

        index_file = d / "diffusion_pytorch_model.safetensors.index.json"
        if not index_file.is_file():
            index_file = d / "model.safetensors.index.json"
        if index_file.is_file():
            idx = json.loads(index_file.read_text(encoding="utf-8"))
            weight_map = idx.get("weight_map", {})
            if not weight_map:
                raise FluxConvertError(f"{index_file}: empty weight_map")
            shards = sorted({d / fname for fname in weight_map.values()})
            missing = [str(s) for s in shards if not s.is_file()]
            if missing:
                raise FluxConvertError("missing safetensors shards: " + ", ".join(missing))
            return shards, cfg_path

        single = d / "diffusion_pytorch_model.safetensors"
        if single.is_file():
            return [single], cfg_path

        any_st = sorted(d.glob("*.safetensors"))
        if any_st:
            return any_st, cfg_path

    raise FluxConvertError(f"{input_path}: no .safetensors files found")


def infer_variant(tensor_names: set[str], hf_config: dict | None, forced_variant: str | None) -> str:
    if forced_variant is not None:
        return forced_variant
    if hf_config is not None and "guidance_embeds" in hf_config:
        return "dev" if hf_config["guidance_embeds"] else "schnell"
    if any("guidance_in" in name or "time_text_embed.guidance_embedder" in name for name in tensor_names):
        return "dev"
    return "schnell"


def build_flux_config(variant: str, hf_config: dict | None) -> dict:
    cfg = dict(FLUX_DEFAULTS[variant])
    if hf_config:
        for k in (
            "num_layers",
            "num_single_layers",
            "num_attention_heads",
            "attention_head_dim",
            "in_channels",
            "out_channels",
            "joint_attention_dim",
            "pooled_projection_dim",
            "axes_dims_rope",
            "guidance_embeds",
        ):
            if k in hf_config:
                cfg[k] = hf_config[k]
        if "num_attention_heads" in cfg and "attention_head_dim" in cfg:
            cfg["hidden_size"] = int(cfg["num_attention_heads"]) * int(cfg["attention_head_dim"])
    return cfg


def _iter_file_slice(path: pathlib.Path, offset: int, size: int):
    with open(path, "rb") as f:
        f.seek(offset)
        left = size
        while left > 0:
            chunk = f.read(min(COPY_CHUNK, left))
            if not chunk:
                raise FluxConvertError(f"{path}: unexpected EOF while streaming tensor")
            left -= len(chunk)
            yield chunk


def convert_flux(
    input_path: pathlib.Path,
    out_path: pathlib.Path,
    *,
    variant: str | None = None,
    name: str | None = None,
    force: bool = False,
) -> pathlib.Path:
    shards, cfg_path = discover_safetensors_sources(input_path)
    hf_config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path else None

    tensor_entries: list[tuple[str, pathlib.Path, int, int, str, list[int]]] = []
    seen_names: set[str] = set()
    provenance: list[dict] = []

    for shard in shards:
        hdr, data_start = read_safetensors_header(shard)
        provenance.append({"file": shard.name, "size": shard.stat().st_size})
        for tname, info in hdr.items():
            if tname == "__metadata__":
                continue
            if tname in seen_names:
                raise FluxConvertError(f"duplicate tensor {tname!r} across shards")
            seen_names.add(tname)
            off0, off1 = info["data_offsets"]
            if off1 < off0:
                raise FluxConvertError(f"{shard}: invalid offsets for {tname}")
            size = off1 - off0
            tensor_entries.append((tname, shard, data_start + off0, size, info["dtype"], list(info["shape"])))

    if not tensor_entries:
        raise FluxConvertError(f"{input_path}: no tensors found in safetensors")

    resolved_variant = infer_variant(seen_names, hf_config, variant)
    flux_cfg = build_flux_config(resolved_variant, hf_config)
    model_name = name or f"FLUX.1-{resolved_variant}"

    tensor_entries.sort(key=lambda e: e[0])
    parts = [Stream(size, _iter_file_slice(shard, off, size)) for (_, shard, off, size, _, _) in tensor_entries]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(f".{out_path.name}.{uuid4().hex}.partial")
    writer = ModelWriter(str(partial), exclusive=True)
    try:
        offsets = writer.add_parts("flux.weights", parts, align=TENSOR_ALIGN)
        tensor_meta = {}
        for (tname, _shard, _off, size, dtype, shape), pack_off in zip(tensor_entries, offsets):
            tensor_meta[tname] = {
                "dtype": dtype,
                "shape": shape,
                "offset": pack_off,
                "bytes": size,
            }

        writer.add_bytes("flux.config", json.dumps(flux_cfg, indent=2).encode("utf-8"))
        meta = {
            "format": "basalt",
            "version": 2,
            "architecture": "flux1",
            "variant": resolved_variant,
            "name": model_name,
            "flux_config": flux_cfg,
            "tensor_count": len(tensor_entries),
            "tensors": tensor_meta,
            "provenance": provenance,
        }
        writer.add_bytes("meta", json.dumps(meta, indent=2).encode("utf-8"))
        writer.close()

        try:
            if force:
                os.replace(partial, out_path)
            elif os.name == "nt":
                os.rename(partial, out_path)
            else:
                os.link(partial, out_path)
        except FileExistsError:
            raise SystemExit(f"flux convert: {out_path} exists (use --force to overwrite)") from None
    finally:
        if not writer.f.closed:
            writer.f.close()
        partial.unlink(missing_ok=True)

    return out_path


def verify_flux_pack(pack_path: pathlib.Path) -> dict:
    mf = ModelFile(str(pack_path))
    names = mf.names()
    for req in ("meta", "flux.config", "flux.weights"):
        if req not in names:
            raise FluxConvertError(f"{pack_path}: missing required section {req!r}")
        if not mf.verify(req):
            raise FluxConvertError(f"{pack_path}: SHA-256 mismatch in section {req!r}")
    meta = json.loads(mf.read("meta").decode("utf-8"))
    if meta.get("architecture") != "flux1":
        raise FluxConvertError(f"{pack_path}: unexpected architecture {meta.get('architecture')!r}")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert HF FLUX.1-schnell / FLUX.1-dev safetensors to .caldera/.basalt")
    ap.add_argument("--input", type=pathlib.Path, help="Safetensors file or HuggingFace model directory")
    ap.add_argument("--out", type=pathlib.Path, help="Output .caldera or .basalt path")
    ap.add_argument("--variant", choices=["schnell", "dev"], default=None, help="Override FLUX.1 variant")
    ap.add_argument("--name", default=None, help="Model display name in meta")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output pack")
    ap.add_argument("--verify", type=pathlib.Path, default=None, help="Verify an existing FLUX pack")
    args = ap.parse_args(argv)

    if args.verify is not None:
        meta = verify_flux_pack(args.verify)
        print(f"verified {args.verify}: {meta['name']} ({meta['variant']}, {meta['tensor_count']} tensors)")
        return 0

    if args.input is None or args.out is None:
        ap.error("--input and --out are required unless --verify is used")

    out = convert_flux(args.input, args.out, variant=args.variant, name=args.name, force=args.force)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
