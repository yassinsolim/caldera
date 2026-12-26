"""Convert HuggingFace Qwen3-TTS safetensors + config.json into a .caldera pack.

    python3 tools/convert/qwen3_tts.py --input MODEL_DIR_OR_SAFETENSORS --out qwen3-tts.caldera [--name NAME] [--force]
    python3 tools/convert/qwen3_tts.py --verify qwen3-tts.caldera
"""
from __future__ import annotations

import argparse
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

QWEN3_TTS_DEFAULTS = {
    "architecture": "qwen3_tts",
    "frame_rate_hz": 12,
    "sample_rate": 24000,
    "samples_per_frame": 2000,
    "num_codebooks": 16,
    "codebook_size": 2048,
    "latent_dim": 1024,
    "text_vocab_size": 151936,
    "codec_vocab_size": 3072,
    "codec_pad_id": 2148,
    "codec_bos_id": 2149,
    "codec_eos_id": 2150,
    "codec_think_id": 2154,
    "codec_nothink_id": 2155,
    "upsample_rates": [8, 5, 5, 5, 2],
}


class Qwen3TtsConvertError(Exception):
    """Raised when a Qwen3-TTS checkpoint cannot be read or converted."""


def read_safetensors_header(path: pathlib.Path) -> tuple[dict, int]:
    """Return (header_dict, data_start_offset) from a .safetensors file."""
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise Qwen3TtsConvertError(f"{path}: truncated safetensors header length")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > SAFETENSORS_HEADER_MAX:
            raise Qwen3TtsConvertError(f"{path}: invalid safetensors header length {header_len}")
        raw_hdr = f.read(header_len)
        if len(raw_hdr) != header_len:
            raise Qwen3TtsConvertError(f"{path}: truncated safetensors header")
    try:
        hdr = json.loads(raw_hdr.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Qwen3TtsConvertError(f"{path}: invalid JSON header: {e}") from e
    if not isinstance(hdr, dict):
        raise Qwen3TtsConvertError(f"{path}: safetensors header must be a JSON object")
    return hdr, 8 + header_len


def discover_qwen3_tts_sources(input_path: pathlib.Path) -> tuple[list[pathlib.Path], pathlib.Path | None]:
    """Locate safetensors shard(s) and optional config.json from a file or HF directory."""
    if input_path.is_file():
        if input_path.suffix != ".safetensors":
            raise Qwen3TtsConvertError(f"{input_path}: expected a .safetensors file or directory")
        cfg = input_path.parent / "config.json"
        return [input_path], (cfg if cfg.is_file() else None)

    if not input_path.is_dir():
        raise Qwen3TtsConvertError(f"{input_path}: path does not exist")

    cfg = input_path / "config.json"
    cfg_path = cfg if cfg.is_file() else None

    index_file = input_path / "model.safetensors.index.json"
    if index_file.is_file():
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map", {})
        if not weight_map:
            raise Qwen3TtsConvertError(f"{index_file}: empty weight_map")
        seen: list[pathlib.Path] = []
        for fname in weight_map.values():
            p = input_path / fname
            if p not in seen:
                if not p.is_file():
                    raise Qwen3TtsConvertError(f"missing shard {p}")
                seen.append(p)
        return seen, cfg_path

    shards = sorted(input_path.glob("*.safetensors"))
    if not shards:
        raise Qwen3TtsConvertError(f"{input_path}: no .safetensors files found")
    return shards, cfg_path


def build_qwen3_tts_config(hf_config: dict | None) -> dict:
    cfg = dict(QWEN3_TTS_DEFAULTS)
    if hf_config:
        for k in (
            "frame_rate_hz",
            "sample_rate",
            "num_codebooks",
            "codebook_size",
            "latent_dim",
            "text_vocab_size",
            "codec_vocab_size",
            "codec_pad_id",
            "codec_bos_id",
            "codec_eos_id",
            "codec_think_id",
            "codec_nothink_id",
            "upsample_rates",
        ):
            if k in hf_config:
                cfg[k] = hf_config[k]
        talker_cfg = hf_config.get("talker_config", {})
        if isinstance(talker_cfg, dict):
            for k in (
                "num_code_groups",
                "vocab_size",
                "codec_pad_id",
                "codec_bos_id",
                "codec_eos_id",
                "codec_think_id",
                "codec_nothink_id",
            ):
                if k in talker_cfg:
                    dst = "num_codebooks" if k == "num_code_groups" else ("codec_vocab_size" if k == "vocab_size" else k)
                    cfg[dst] = talker_cfg[k]
        if int(cfg["frame_rate_hz"]) > 0:
            cfg["samples_per_frame"] = int(cfg["sample_rate"]) // int(cfg["frame_rate_hz"])
    return cfg


def _iter_file_slice(path: pathlib.Path, offset: int, size: int):
    with open(path, "rb") as f:
        f.seek(offset)
        left = size
        while left > 0:
            chunk = f.read(min(COPY_CHUNK, left))
            if not chunk:
                raise Qwen3TtsConvertError(f"{path}: unexpected EOF while streaming tensor")
            left -= len(chunk)
            yield chunk


def convert_qwen3_tts(
    input_path: pathlib.Path,
    out_path: pathlib.Path,
    *,
    name: str | None = None,
    force: bool = False,
) -> pathlib.Path:
    shards, cfg_path = discover_qwen3_tts_sources(input_path)
    hf_config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path else None
    tts_cfg = build_qwen3_tts_config(hf_config)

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
                raise Qwen3TtsConvertError(f"duplicate tensor {tname!r} across shards")
            seen_names.add(tname)
            off0, off1 = info["data_offsets"]
            if off1 < off0:
                raise Qwen3TtsConvertError(f"{shard}: invalid offsets for {tname}")
            size = off1 - off0
            tensor_entries.append((tname, shard, data_start + off0, size, info["dtype"], list(info["shape"])))

    if not tensor_entries:
        raise Qwen3TtsConvertError(f"{input_path}: no tensors found in safetensors")

    tensor_entries.sort(key=lambda e: e[0])
    parts = [Stream(size, _iter_file_slice(shard, off, size)) for (_, shard, off, size, _, _) in tensor_entries]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(f".{out_path.name}.{uuid4().hex}.partial")
    writer = ModelWriter(str(partial), exclusive=True)
    try:
        offsets = writer.add_parts("qwen3_tts.weights", parts, align=TENSOR_ALIGN)
        tensor_meta = {}
        for (tname, _shard, _off, size, dtype, shape), pack_off in zip(tensor_entries, offsets):
            tensor_meta[tname] = {
                "dtype": dtype,
                "shape": shape,
                "offset": pack_off,
                "bytes": size,
            }

        writer.add_bytes("qwen3_tts.config", json.dumps(tts_cfg, indent=2).encode("utf-8"))
        meta = {
            "format": "basalt",
            "version": 2,
            "architecture": "qwen3_tts",
            "name": name or "Qwen3-TTS-12Hz",
            "qwen3_tts_config": tts_cfg,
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
            raise SystemExit(f"qwen3_tts convert: {out_path} exists (use --force to overwrite)") from None
    finally:
        if not writer.f.closed:
            writer.f.close()
        partial.unlink(missing_ok=True)

    return out_path


def verify_qwen3_tts_pack(pack_path: pathlib.Path) -> dict:
    mf = ModelFile(str(pack_path))
    names = mf.names()
    for req in ("meta", "qwen3_tts.config", "qwen3_tts.weights"):
        if req not in names:
            raise Qwen3TtsConvertError(f"{pack_path}: missing required section {req!r}")
        if not mf.verify(req):
            raise Qwen3TtsConvertError(f"{pack_path}: SHA-256 mismatch in section {req!r}")
    meta = json.loads(mf.read("meta").decode("utf-8"))
    if meta.get("architecture") != "qwen3_tts":
        raise Qwen3TtsConvertError(f"{pack_path}: unexpected architecture {meta.get('architecture')!r}")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert HF Qwen3-TTS safetensors + config.json to .caldera/.basalt"
    )
    ap.add_argument("--input", type=pathlib.Path, help="Safetensors file or HuggingFace model directory")
    ap.add_argument("--out", type=pathlib.Path, help="Output .caldera or .basalt path")
    ap.add_argument("--name", default=None, help="Model display name in meta")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output pack")
    ap.add_argument("--verify", type=pathlib.Path, default=None, help="Verify an existing Qwen3-TTS pack")
    args = ap.parse_args(argv)

    if args.verify is not None:
        meta = verify_qwen3_tts_pack(args.verify)
        print(f"verified {args.verify}: {meta['name']} ({meta['tensor_count']} tensors)")
        return 0

    if args.input is None or args.out is None:
        ap.error("--input and --out are required unless --verify is used")

    out = convert_qwen3_tts(args.input, args.out, name=args.name, force=args.force)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
