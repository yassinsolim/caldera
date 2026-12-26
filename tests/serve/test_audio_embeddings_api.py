"""Unit tests for OpenAI /v1/audio/speech and /v1/embeddings endpoints."""
from __future__ import annotations

import base64
import http.client
import json
import math
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.audio import SAMPLE_RATE, wav_header  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")


class AudioAndEmbeddingsApiTest(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "hello audio", max_context=4096)
        self.svc = Service(self.engine, self.tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path: str, body: dict):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def get(self, path: str):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def test_wav_header_helper(self):
        hdr = wav_header(24000, 1, 16, 4096)
        self.assertEqual(len(hdr), 44)
        self.assertEqual(hdr[:4], b"RIFF")
        self.assertEqual(hdr[8:16], b"WAVEfmt ")
        self.assertEqual(hdr[36:40], b"data")
        riff_sz, = struct.unpack_from("<I", hdr, 4)
        fmt_tag, ch, sr, br, ba, bps = struct.unpack_from("<HHIIHH", hdr, 20)
        data_sz, = struct.unpack_from("<I", hdr, 40)
        self.assertEqual(riff_sz, 36 + 4096)
        self.assertEqual((fmt_tag, ch, sr, br, ba, bps, data_sz), (1, 1, 24000, 48000, 2, 16, 4096))

    def test_audio_speech_wav_and_pcm(self):
        status, hdrs, body = self.post("/v1/audio/speech", {
            "model": "basalt",
            "input": "Hello world",
            "voice": "tara",
            "response_format": "wav",
        })
        self.assertEqual(status, 200, body)
        self.assertEqual(hdrs.get("Content-Type"), "audio/wav")
        self.assertGreater(len(body), 44)
        self.assertEqual(body[:4], b"RIFF")
        self.assertEqual(body[8:12], b"WAVE")
        sr, = struct.unpack_from("<I", body, 24)
        data_sz, = struct.unpack_from("<I", body, 40)
        self.assertEqual(sr, SAMPLE_RATE)
        self.assertEqual(data_sz, len(body) - 44)

        status, hdrs, pcm = self.post("/v1/audio/speech", {
            "model": "basalt",
            "input": "Hello world",
            "voice": "alloy",
            "response_format": "pcm",
        })
        self.assertEqual(status, 200, pcm)
        self.assertEqual(hdrs.get("Content-Type"), "audio/pcm")
        self.assertGreater(len(pcm), 0)
        self.assertEqual(len(pcm) % 2, 0)

    def test_audio_speech_streaming_and_sse(self):
        status, hdrs, body = self.post("/v1/audio/speech", {
            "model": "basalt",
            "input": "Stream test",
            "response_format": "wav",
            "stream": True,
        })
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("Content-Type"), "audio/wav")
        self.assertEqual(body[:4], b"RIFF")
        data_sz, = struct.unpack_from("<I", body, 40)
        self.assertEqual(data_sz, 0xFFFFFFFF)

        status, hdrs, sse_raw = self.post("/v1/audio/speech", {
            "model": "basalt",
            "input": "SSE test",
            "stream_format": "sse",
        })
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("Content-Type"), "text/event-stream")
        events = [json.loads(line[6:]) for line in sse_raw.decode().splitlines() if line.startswith("data: {")]
        self.assertTrue(any(e.get("type") == "speech.audio.delta" and e.get("audio") for e in events))
        self.assertEqual(events[-1]["type"], "speech.audio.done")

    def test_audio_speech_validation_and_method(self):
        status, _, _ = self.get("/v1/audio/speech")
        self.assertEqual(status, 405)

        bad_payloads = [
            {"model": "basalt", "input": ""},
            {"model": "basalt", "input": "hi", "response_format": "opus"},
            {"model": "basalt", "input": "hi", "speed": 0.1},
            {"model": "basalt", "input": "hi", "speed": True},
            {"model": "basalt", "input": "hi", "stream_format": "xml"},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                status, _, raw = self.post("/v1/audio/speech", payload)
                self.assertEqual(status, 400, raw)

    def test_embeddings_float_and_base64(self):
        status, _, raw = self.post("/v1/embeddings", {
            "model": "basalt",
            "input": ["first sentence", "second sentence"],
            "dimensions": 32,
        })
        self.assertEqual(status, 200, raw)
        res = json.loads(raw)
        self.assertEqual(res["object"], "list")
        self.assertEqual(len(res["data"]), 2)
        self.assertGreater(res["usage"]["prompt_tokens"], 0)
        for idx, item in enumerate(res["data"]):
            self.assertEqual(item["object"], "embedding")
            self.assertEqual(item["index"], idx)
            vec = item["embedding"]
            self.assertEqual(len(vec), 32)
            norm = math.sqrt(sum(x * x for x in vec))
            self.assertAlmostEqual(norm, 1.0, places=5)

        status, _, raw_b64 = self.post("/v1/embeddings", {
            "model": "basalt",
            "input": "single text",
            "encoding_format": "base64",
            "dimensions": 16,
        })
        self.assertEqual(status, 200, raw_b64)
        res_b64 = json.loads(raw_b64)
        b64_str = res_b64["data"][0]["embedding"]
        decoded = struct.unpack("<16f", base64.b64decode(b64_str))
        norm = math.sqrt(sum(x * x for x in decoded))
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_embeddings_engine_hook_and_validation(self):
        self.engine.embed = lambda tokenized, dimensions=None: [[3.0, 4.0] for _ in tokenized]
        status, _, raw = self.post("/v1/embeddings", {"model": "basalt", "input": "hook"})
        self.assertEqual(status, 200, raw)
        vec = json.loads(raw)["data"][0]["embedding"]
        self.assertAlmostEqual(vec[0], 0.6, places=5)
        self.assertAlmostEqual(vec[1], 0.8, places=5)

        status, _, _ = self.get("/v1/embeddings")
        self.assertEqual(status, 405)

        for payload in (
            {"model": "basalt", "input": ""},
            {"model": "basalt", "input": []},
            {"model": "basalt", "input": ["ok", ""]},
            {"model": "basalt", "input": "ok", "encoding_format": "int8"},
            {"model": "basalt", "input": "ok", "dimensions": 0},
            {"model": "basalt", "input": "ok", "dimensions": True},
        ):
            with self.subTest(payload=payload):
                status, _, err = self.post("/v1/embeddings", payload)
                self.assertEqual(status, 400, err)


if __name__ == "__main__":
    unittest.main()
