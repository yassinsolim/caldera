"""Convert HuggingFace Kokoro-82M safetensors + voicepack (.bin/.safetensors) into a .caldera pack.

    python3 tools/convert/kokoro.py --input MODEL_DIR_OR_SAFETENSORS [--voice VOICE_FILE] --out kokoro-82m.caldera [--name NAME] [--force]
    python3 tools/convert/kokoro.py --verify kokoro-82m.caldera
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

KOKORO_DEFAULTS = {
    "architecture": "kokoro",
    "vocab_size": 178,
    "style_dim": 256,
    "hidden_dim": 512,
    "sample_rate": 24000,
    "istft_n_fft": 20,
    "istft_hop_size": 5,
    "upsample_rates": [10, 6],
    "max_style_index": 509,
    "bos_eos_token_id": 0,
}


class KokoroConvertError(Exception):
    """Raised when a Kokoro checkpoint or voicepack cannot be read or converted."""


def read_safetensors_header(path: pathlib.Path) -> tuple[dict, int]:
    """Return (header_dict, data_start_offset) from a .safetensors file."""
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise KokoroConvertError(f"{path}: truncated safetensors header length")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > SAFETENSORS_HEADER_MAX:
            raise KokoroConvertError(f"{path}: invalid safetensors header length {header_len}")
        raw_hdr = f.read(header_len)
        if len(raw_hdr) != header_len:
            raise KokoroConvertError(f"{path}: truncated safetensors header")
    try:
        hdr = json.loads(raw_hdr.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise KokoroConvertError(f"{path}: invalid JSON header: {e}") from e
    if not isinstance(hdr, dict):
        raise KokoroConvertError(f"{path}: safetensors header must be a JSON object")
    return hdr, 8 + header_len


def discover_kokoro_sources(input_path: pathlib.Path) -> tuple[list[pathlib.Path], pathlib.Path | None]:
    """Locate safetensors shard(s) and optional config.json from a file or HF directory."""
    if input_path.is_file():
        if input_path.suffix != ".safetensors":
            raise KokoroConvertError(f"{input_path}: expected a .safetensors file or directory")
        cfg = input_path.parent / "config.json"
        return [input_path], (cfg if cfg.is_file() else None)

    if not input_path.is_dir():
        raise KokoroConvertError(f"{input_path}: path does not exist")

    cfg = input_path / "config.json"
    cfg_path = cfg if cfg.is_file() else None

    index_file = input_path / "model.safetensors.index.json"
    if index_file.is_file():
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map", {})
        if not weight_map:
            raise KokoroConvertError(f"{index_file}: empty weight_map")
        seen: list[pathlib.Path] = []
        for fname in weight_map.values():
            p = input_path / fname
            if p not in seen:
                if not p.is_file():
                    raise KokoroConvertError(f"missing shard {p}")
                seen.append(p)
        return seen, cfg_path

    shards = sorted(input_path.glob("*.safetensors"))
    if not shards:
        raise KokoroConvertError(f"{input_path}: no .safetensors files found")
    return shards, cfg_path


def build_kokoro_config(hf_config: dict | None) -> dict:
    cfg = dict(KOKORO_DEFAULTS)
    if hf_config:
        for k in ("vocab_size", "style_dim", "hidden_dim", "sample_rate"):
            if k in hf_config:
                cfg[k] = hf_config[k]
        istft = hf_config.get("istftnet", {})
        if isinstance(istft, dict):
            if "gen_istft_n_fft" in istft:
                cfg["istft_n_fft"] = istft["gen_istft_n_fft"]
            if "gen_istft_hop_size" in istft:
                cfg["istft_hop_size"] = istft["gen_istft_hop_size"]
            if "upsample_rates" in istft:
                cfg["upsample_rates"] = list(istft["upsample_rates"])
        if "n_token" in hf_config:
            cfg["vocab_size"] = hf_config["n_token"]
        if "plbert" in hf_config and isinstance(hf_config["plbert"], dict):
            if "hidden_size" in hf_config["plbert"]:
                cfg["plbert_hidden_size"] = hf_config["plbert"]["hidden_size"]
    return cfg


def _iter_file_slice(path: pathlib.Path, offset: int, size: int):
    with open(path, "rb") as f:
        f.seek(offset)
        left = size
        while left > 0:
            chunk = f.read(min(COPY_CHUNK, left))
            if not chunk:
                raise KokoroConvertError(f"{path}: unexpected EOF while streaming tensor")
            left -= len(chunk)
            yield chunk


def _collect_safetensors_entries(
    shards: list[pathlib.Path],
) -> tuple[list[tuple[str, pathlib.Path, int, int, str, list[int]]], list[dict]]:
    entries: list[tuple[str, pathlib.Path, int, int, str, list[int]]] = []
    seen_names: set[str] = set()
    provenance: list[dict] = []
    for shard in shards:
        hdr, data_start = read_safetensors_header(shard)
        provenance.append({"file": shard.name, "size": shard.stat().st_size})
        for tname, info in hdr.items():
            if tname == "__metadata__":
                continue
            if tname in seen_names:
                raise KokoroConvertError(f"duplicate tensor {tname!r} across shards")
            seen_names.add(tname)
            off0, off1 = info["data_offsets"]
            if off1 < off0:
                raise KokoroConvertError(f"{shard}: invalid offsets for {tname}")
            size = off1 - off0
            entries.append((tname, shard, data_start + off0, size, info["dtype"], list(info["shape"])))
    entries.sort(key=lambda e: e[0])
    return entries, provenance


def convert_kokoro(
    input_path: pathlib.Path,
    out_path: pathlib.Path,
    *,
    voice_path: pathlib.Path | None = None,
    name: str | None = None,
    force: bool = False,
) -> pathlib.Path:
    shards, cfg_path = discover_kokoro_sources(input_path)
    hf_config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path else None
    kokoro_cfg = build_kokoro_config(hf_config)

    tensor_entries, provenance = _collect_safetensors_entries(shards)
    if not tensor_entries:
        raise KokoroConvertError(f"{input_path}: no tensors found in safetensors")

    parts = [Stream(size, _iter_file_slice(shard, off, size)) for (_, shard, off, size, _, _) in tensor_entries]

    voice_meta: dict | None = None
    voice_parts: list[Stream] = []
    voice_entries: list[tuple[str, pathlib.Path, int, int, str, list[int]]] = []
    if voice_path is not None:
        if not voice_path.is_file():
            raise KokoroConvertError(f"{voice_path}: voicepack file does not exist")
        if voice_path.suffix == ".safetensors":
            voice_entries, v_prov = _collect_safetensors_entries([voice_path])
            provenance.extend(v_prov)
            voice_parts = [
                Stream(size, _iter_file_slice(shard, off, size))
                for (_, shard, off, size, _, _) in voice_entries
            ]
        elif voice_path.suffix == ".bin":
            v_size = voice_path.stat().st_size
            style_dim = int(kokoro_cfg["style_dim"])
            row_bytes = style_dim * 4
            if v_size == 0 or (v_size % row_bytes) != 0:
                raise KokoroConvertError(
                    f"{voice_path}: .bin voicepack size {v_size} is not a multiple of {row_bytes} bytes"
                )
            num_entries = v_size // row_bytes
            provenance.append({"file": voice_path.name, "size": v_size})
            voice_entries = [
                (voice_path.stem, voice_path, 0, v_size, "F32", [num_entries, style_dim])
            ]
            voice_parts = [Stream(v_size, _iter_file_slice(voice_path, 0, v_size))]
        else:
            raise KokoroConvertError(
                f"{voice_path}: unsupported voicepack format {voice_path.suffix!r} (expected .bin or .safetensors)"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(f".{out_path.name}.{uuid4().hex}.partial")
    writer = ModelWriter(str(partial), exclusive=True)
    try:
        offsets = writer.add_parts("kokoro.weights", parts, align=TENSOR_ALIGN)
        tensor_meta = {}
        for (tname, _shard, _off, size, dtype, shape), pack_off in zip(tensor_entries, offsets):
            tensor_meta[tname] = {
                "dtype": dtype,
                "shape": shape,
                "offset": pack_off,
                "bytes": size,
            }

        if voice_parts:
            v_offsets = writer.add_parts("kokoro.voices", voice_parts, align=TENSOR_ALIGN)
            voice_meta = {}
            for (vname, _shard, _off, size, dtype, shape), pack_off in zip(voice_entries, v_offsets):
                voice_meta[vname] = {
                    "dtype": dtype,
                    "shape": shape,
                    "offset": pack_off,
                    "bytes": size,
                }

        writer.add_bytes("kokoro.config", json.dumps(kokoro_cfg, indent=2).encode("utf-8"))
        meta = {
            "format": "basalt",
            "version": 2,
            "architecture": "kokoro",
            "name": name or "Kokoro-82M",
            "kokoro_config": kokoro_cfg,
            "tensor_count": len(tensor_entries),
            "tensors": tensor_meta,
            "has_voices": bool(voice_meta),
            "voices": voice_meta or {},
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
            raise SystemExit(f"kokoro convert: {out_path} exists (use --force to overwrite)") from None
    finally:
        if not writer.f.closed:
            writer.f.close()
        partial.unlink(missing_ok=True)

    return out_path


def verify_kokoro_pack(pack_path: pathlib.Path) -> dict:
    mf = ModelFile(str(pack_path))
    names = mf.names()
    for req in ("meta", "kokoro.config", "kokoro.weights"):
        if req not in names:
            raise KokoroConvertError(f"{pack_path}: missing required section {req!r}")
        if not mf.verify(req):
            raise KokoroConvertError(f"{pack_path}: SHA-256 mismatch in section {req!r}")
    meta = json.loads(mf.read("meta").decode("utf-8"))
    if meta.get("architecture") != "kokoro":
        raise KokoroConvertError(f"{pack_path}: unexpected architecture {meta.get('architecture')!r}")
    if meta.get("has_voices"):
        if "kokoro.voices" not in names:
            raise KokoroConvertError(f"{pack_path}: meta indicates voices but kokoro.voices is missing")
        if not mf.verify("kokoro.voices"):
            raise KokoroConvertError(f"{pack_path}: SHA-256 mismatch in section 'kokoro.voices'")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert HF Kokoro-82M safetensors and optional voicepack to .caldera/.basalt"
    )
    ap.add_argument("--input", type=pathlib.Path, help="Safetensors file or HuggingFace model directory")
    ap.add_argument("--voice", type=pathlib.Path, default=None, help="Optional voicepack .bin or .safetensors")
    ap.add_argument("--out", type=pathlib.Path, help="Output .caldera or .basalt path")
    ap.add_argument("--name", default=None, help="Model display name in meta")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output pack")
    ap.add_argument("--verify", type=pathlib.Path, default=None, help="Verify an existing Kokoro pack")
    args = ap.parse_args(argv)

    if args.verify is not None:
        meta = verify_kokoro_pack(args.verify)
        print(f"verified {args.verify}: {meta['name']} ({meta['tensor_count']} tensors)")
        return 0

    if args.input is None or args.out is None:
        ap.error("--input and --out are required unless --verify is used")

    out = convert_kokoro(args.input, args.out, voice_path=args.voice, name=args.name, force=args.force)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
