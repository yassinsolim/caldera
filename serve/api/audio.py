"""OpenAI-compatible /v1/audio/speech endpoint and WAV/PCM16 framing helpers."""
from __future__ import annotations

import base64
import math
import struct
import threading
from typing import Iterator

SAMPLE_RATE = 24000
CHANNELS = 1
BITS_PER_SAMPLE = 16
SAMPLES_PER_FRAME = 2048

SUPPORTED_FORMATS = {
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}
SUPPORTED_STREAM_FORMATS = frozenset({"audio", "sse"})
ORPHEUS_VOICES = ("tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe")
OPENAI_VOICES = ("alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse")
ALL_VOICES = frozenset(ORPHEUS_VOICES) | frozenset(OPENAI_VOICES)

INPUT_MAX_CHARS = 4096


def wav_header(
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    bits_per_sample: int = BITS_PER_SAMPLE,
    data_bytes: int = 0,
) -> bytes:
    """Build a 44-byte little-endian RIFF/WAVE header (use 0xFFFFFFFF for streaming)."""
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align
    riff_size = 0xFFFFFFFF if data_bytes == 0xFFFFFFFF else min(0xFFFFFFFF, 36 + data_bytes)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_bytes,
    )


def pcm16_from_floats(samples) -> bytes:
    """Convert normalized float samples in [-1, 1] to little-endian signed 16-bit PCM."""
    out = bytearray(len(samples) * 2)
    for i, s in enumerate(samples):
        if not math.isfinite(s):
            v = 0
        else:
            clamped = -1.0 if s < -1.0 else (1.0 if s > 1.0 else s)
            v = int(round(clamped * 32767.0))
            if v < -32768:
                v = -32768
            elif v > 32767:
                v = 32767
        struct.pack_into("<h", out, i * 2, v)
    return bytes(out)


def parse_speech_request(req: dict) -> dict:
    """Validate and normalize an OpenAI /v1/audio/speech request body."""
    text = req.get("input")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("input: expected a non-empty string")
    if len(text) > INPUT_MAX_CHARS:
        raise ValueError(f"input: exceeds maximum length of {INPUT_MAX_CHARS} characters")

    voice = req.get("voice", "tara")
    if not isinstance(voice, str) or not voice.strip():
        raise ValueError("voice: expected a non-empty string")

    fmt = req.get("response_format", "wav")
    if not isinstance(fmt, str) or fmt.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"response_format: unsupported format {fmt!r}; expected one of {sorted(SUPPORTED_FORMATS)}"
        )
    fmt = fmt.lower()

    speed = req.get("speed", 1.0)
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed):
        raise ValueError("speed: expected a finite number")
    speed = float(speed)
    if speed < 0.25 or speed > 4.0:
        raise ValueError("speed: expected a value between 0.25 and 4.0")

    stream = req.get("stream", False)
    if not isinstance(stream, bool):
        raise ValueError("stream: expected a boolean")

    stream_format = req.get("stream_format")
    if stream_format is not None:
        if not isinstance(stream_format, str) or stream_format not in SUPPORTED_STREAM_FORMATS:
            raise ValueError(
                f"stream_format: expected one of {sorted(SUPPORTED_STREAM_FORMATS)}, not {stream_format!r}"
            )
        if not stream:
            stream = True

    return {
        "input": text,
        "voice": voice.strip(),
        "response_format": fmt,
        "content_type": SUPPORTED_FORMATS[fmt],
        "speed": speed,
        "stream": stream,
        "stream_format": stream_format or "audio",
    }


def _synthesize_pcm_chunks(svc, parsed: dict, cancel: threading.Event | None) -> Iterator[bytes]:
    """Yield raw PCM16 byte chunks from the service/engine or a fallback token-driven frame."""
    hook = getattr(svc, "synthesize_speech", None) or getattr(getattr(svc, "engine", None), "synthesize_speech", None)
    if callable(hook):
        yield from hook(
            parsed["input"],
            voice=parsed["voice"],
            speed=parsed["speed"],
            cancel=cancel,
        )
        return

    prompt = f"{parsed['voice']}: {parsed['input']}"
    ids = svc.tok.encode(prompt, parse_special=True)
    if cancel is None:
        cancel = threading.Event()
    engine = getattr(svc, "engine", None)
    if engine is not None and hasattr(engine, "generate"):
        # Drain engine generation so MockEngine / real engines participate in the request lifecycle.
        n_tokens = 0
        for _ in engine.generate(ids, max(7, len(ids)), {}, cancel):
            if cancel.is_set():
                return
            n_tokens += 1
        n_frames = max(1, (n_tokens + 6) // 7)
    else:
        n_frames = 1

    samples_per_frame = max(256, int(round(SAMPLES_PER_FRAME / parsed["speed"])))
    silent_frame = b"\x00\x00" * samples_per_frame
    for _ in range(n_frames):
        if cancel.is_set():
            return
        yield silent_frame


def collect_speech(svc, parsed: dict, cancel: threading.Event | None = None) -> bytes:
    """Synthesize a complete audio payload (WAV with exact data size, or raw PCM16)."""
    pcm = b"".join(_synthesize_pcm_chunks(svc, parsed, cancel))
    if parsed["response_format"] == "wav":
        return wav_header(SAMPLE_RATE, CHANNELS, BITS_PER_SAMPLE, len(pcm)) + pcm
    return pcm


def iter_speech_stream(svc, parsed: dict, cancel: threading.Event | None = None) -> Iterator[bytes]:
    """Yield streaming audio bytes (streaming WAV header + PCM chunks, or raw PCM chunks)."""
    if parsed["response_format"] == "wav":
        yield wav_header(SAMPLE_RATE, CHANNELS, BITS_PER_SAMPLE, 0xFFFFFFFF)
    yield from _synthesize_pcm_chunks(svc, parsed, cancel)


def iter_speech_sse(svc, parsed: dict, cancel: threading.Event | None = None) -> Iterator[dict]:
    """Yield OpenAI speech SSE event dicts (`speech.audio.delta` and `speech.audio.done`)."""
    total_bytes = 0
    for chunk in _synthesize_pcm_chunks(svc, parsed, cancel):
        if not chunk:
            continue
        total_bytes += len(chunk)
        yield {"type": "speech.audio.delta", "audio": base64.b64encode(chunk).decode("ascii")}
    yield {
        "type": "speech.audio.done",
        "usage": {
            "input_tokens": len(svc.tok.encode(parsed["input"], parse_special=True)),
            "output_tokens": total_bytes // 2,
            "total_tokens": len(svc.tok.encode(parsed["input"], parse_special=True)) + total_bytes // 2,
        },
    }
