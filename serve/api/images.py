"""OpenAI-compatible /v1/images/generations request validation and response formatting."""
from __future__ import annotations

import base64
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Any


MIN_IMAGE_DIM = 64
MAX_IMAGE_DIM = 2048
MAX_IMAGES_N = 4
MAX_STEPS = 100


@dataclass(frozen=True)
class ImageGenerationRequest:
    prompt: str
    model: str | None
    n: int
    width: int
    height: int
    response_format: str
    steps: int
    seed: int | None
    guidance_scale: float


def parse_image_size(size: Any) -> tuple[int, int]:
    """Parse an OpenAI `size` string such as '1024x1024' into (width, height)."""
    if size is None:
        return 1024, 1024
    if not isinstance(size, str) or "x" not in size:
        raise ValueError(f"size: expected 'WxH' string, not {size!r}")
    parts = size.lower().split("x")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"size: expected 'WxH' integers, not {size!r}")
    width, height = int(parts[0]), int(parts[1])
    if not (MIN_IMAGE_DIM <= width <= MAX_IMAGE_DIM and MIN_IMAGE_DIM <= height <= MAX_IMAGE_DIM):
        raise ValueError(
            f"size: dimensions must be between {MIN_IMAGE_DIM} and {MAX_IMAGE_DIM}, got {width}x{height}"
        )
    if width % 16 != 0 or height % 16 != 0:
        raise ValueError(f"size: dimensions must be multiples of 16, got {width}x{height}")
    return width, height


def validate_images_request(req: dict[str, Any]) -> ImageGenerationRequest:
    """Validate an OpenAI `/v1/images/generations` JSON body; raises ValueError (HTTP 400) on bad input."""
    if not isinstance(req, dict):
        raise ValueError("request body must be a JSON object")

    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt: expected a non-empty string")

    model = req.get("model")
    if model is not None and not isinstance(model, str):
        raise ValueError(f"model: expected a string, not {model!r}")

    n = req.get("n", 1)
    if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= MAX_IMAGES_N):
        raise ValueError(f"n: expected an integer between 1 and {MAX_IMAGES_N}, not {n!r}")

    width, height = parse_image_size(req.get("size"))

    response_format = req.get("response_format", "b64_json")
    if response_format != "b64_json":
        raise ValueError(f"response_format: only 'b64_json' is supported, not {response_format!r}")

    steps = req.get("steps", 8)
    if isinstance(steps, bool) or not isinstance(steps, int) or not (1 <= steps <= MAX_STEPS):
        raise ValueError(f"steps: expected an integer between 1 and {MAX_STEPS}, not {steps!r}")

    seed = req.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed: expected an integer or null, not {seed!r}")

    guidance_scale = req.get("guidance_scale", 0.0)
    if isinstance(guidance_scale, bool) or not isinstance(guidance_scale, (int, float)) or guidance_scale < 0.0:
        raise ValueError(f"guidance_scale: expected a non-negative number, not {guidance_scale!r}")

    return ImageGenerationRequest(
        prompt=prompt,
        model=model,
        n=n,
        width=width,
        height=height,
        response_format=response_format,
        steps=steps,
        seed=seed,
        guidance_scale=float(guidance_scale),
    )


def encode_png_rgb_bytes(rgb: bytes, width: int, height: int) -> bytes:
    """Encode raw interleaved RGB uint8 bytes [height, width, 3] into a PNG byte buffer."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image dimensions: {width}x{height}")
    expected = width * height * 3
    if len(rgb) != expected:
        raise ValueError(f"expected {expected} RGB bytes, got {len(rgb)}")

    stride = width * 3
    raw = bytearray(height * (1 + stride))
    for y in range(height):
        dst_off = y * (1 + stride)
        raw[dst_off] = 0
        src_off = y * stride
        raw[dst_off + 1 : dst_off + 1 + stride] = rgb[src_off : src_off + stride]

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def handle_images_generation(svc: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Execute `/v1/images/generations` against `svc` and return OpenAI-formatted JSON."""
    params = validate_images_request(req)
    generate_fn = getattr(svc, "generate_image", None)
    if generate_fn is None:
        raise ValueError("loaded model does not support image generation")

    images = generate_fn(
        prompt=params.prompt,
        n=params.n,
        width=params.width,
        height=params.height,
        steps=params.steps,
        seed=params.seed,
        guidance_scale=params.guidance_scale,
    )

    data: list[dict[str, str]] = []
    for item in images:
        if isinstance(item, dict) and "b64_json" in item:
            data.append({"b64_json": item["b64_json"]})
        elif isinstance(item, (bytes, bytearray)):
            raw = bytes(item)
            if raw.startswith(b"\x89PNG\r\n\x1a\n"):
                b64 = base64.b64encode(raw).decode("ascii")
            else:
                png = encode_png_rgb_bytes(raw, params.width, params.height)
                b64 = base64.b64encode(png).decode("ascii")
            data.append({"b64_json": b64})
        elif isinstance(item, str):
            data.append({"b64_json": item})
        else:
            raise TypeError(f"unsupported image output type from engine: {type(item).__name__}")

    return {"created": int(time.time()), "data": data}
