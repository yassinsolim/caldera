"""The OpenAI surface's own shapes: `n`, `stream_options.include_usage`, the model retrieve and refused routes."""
from __future__ import annotations

import base64
import http.client
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.openai import finish_reason  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
MSGS = [{"role": "user", "content": "hi"}]


class FinishReason(unittest.TestCase):
    def test_the_engines_reasons_become_openai_ones(self):
        self.assertEqual([finish_reason(x) for x in ("stop", "length", "cancel", "error", "disconnect")],
                         ["stop", "length", "stop", "stop", "stop"])


class Surface(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Thinking.</think>answer of basalt", max_context=4096), tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def get(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, json.loads(r.read().decode())
        finally:
            c.close()

    def stream(self, body):
        """The chunks of a streamed reply, without the heartbeats and [DONE]."""
        status, raw = self.post("/v1/chat/completions", {**body, "stream": True})
        self.assertEqual(status, 200, raw)
        return [json.loads(line[len("data: "):]) for line in raw.splitlines()
                if line.startswith("data: {")]

    # --- n
    def test_n_other_than_one_is_a_400(self):
        for n in (2, 0, -1, True, "2"):
            with self.subTest(n=n):
                status, raw = self.post("/v1/chat/completions", {"model": "basalt", "messages": MSGS, "n": n})
                self.assertEqual(status, 400, raw)
                self.assertIn("n: only 1 choice per request", json.loads(raw)["error"]["message"])

    def test_n_of_one_is_accepted(self):
        status, raw = self.post("/v1/chat/completions", {"model": "basalt", "messages": MSGS, "n": 1})
        self.assertEqual(status, 200, raw)
        self.assertEqual(len(json.loads(raw)["choices"]), 1)

    # --- stream_options
    def test_include_usage_ends_the_stream_with_the_counts(self):
        chunks = self.stream({"model": "basalt", "messages": MSGS, "stream_options": {"include_usage": True}})
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertGreater(chunks[-1]["usage"]["prompt_tokens"], 0)
        self.assertEqual(chunks[-1]["usage"]["total_tokens"],
                         chunks[-1]["usage"]["prompt_tokens"] + chunks[-1]["usage"]["completion_tokens"])
        finish = next(c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"])
        self.assertEqual(finish["choices"][0]["finish_reason"], "stop")
        self.assertIsNone(finish["usage"])                    # OpenAI's shape: counts in the last chunk alone

    def test_a_stream_without_the_flag_reports_usage_on_its_finish_chunk(self):
        chunks = self.stream({"model": "basalt", "messages": MSGS})
        self.assertTrue(all(c["choices"] for c in chunks))
        self.assertGreater(chunks[-1]["usage"]["total_tokens"], 0)

    def test_include_usage_does_not_change_a_non_streaming_reply(self):
        status, raw = self.post("/v1/chat/completions", {"model": "basalt", "messages": MSGS,
                                                         "stream_options": {"include_usage": True}})
        self.assertEqual(status, 200, raw)
        self.assertGreater(json.loads(raw)["usage"]["total_tokens"], 0)

    def test_bad_stream_options_is_a_400(self):
        for options in ([], {"include_usage": "yes"}, {"include_usage": 1}):
            with self.subTest(options=options):
                status, raw = self.post("/v1/chat/completions", {"model": "basalt", "messages": MSGS,
                                                                 "stream_options": options})
                self.assertEqual(status, 400, raw)

    # --- models
    def test_the_models_retrieve_answers_the_one_model(self):
        status, listing = self.get("/v1/models")
        self.assertEqual(status, 200)
        for row in listing["data"]:
            status, one = self.get(f"/v1/models/{row['id']}")
            self.assertEqual(status, 200)
            self.assertEqual(one["id"], row["id"])
            self.assertEqual(one["object"], "model")

    def test_an_unknown_model_retrieve_is_openais_not_found(self):
        status, body = self.get("/v1/models/not-a-model")
        self.assertEqual(status, 404)
        self.assertEqual(body["error"]["code"], "model_not_found")
        self.assertEqual(body["error"]["type"], "invalid_request_error")

    # --- the families this server has no route of
    def test_every_family_it_does_not_serve_is_a_five_oh_one(self):
        for family, path in (("/v1/assistants", "/v1/assistants"),
                             ("/v1/batches", "/v1/batches/batch_1"),
                             ("/v1/batches", "/v1/batches/batch_1/cancel"),
                             ("/v1/chatkit", "/v1/chatkit/sessions"),
                             ("/v1/containers", "/v1/containers"),
                             ("/v1/conversations", "/v1/conversations"),
                             ("/v1/evals", "/v1/evals/eval_1"),
                             ("/v1/files", "/v1/files"),
                             ("/v1/files", "/v1/files/file-1/content"),
                             ("/v1/fine_tuning", "/v1/fine_tuning/jobs"),
                             ("/v1/fine-tunes", "/v1/fine-tunes"),
                             ("/v1/moderations", "/v1/moderations"),
                             ("/v1/organization", "/v1/organization/users"),
                             ("/v1/realtime", "/v1/realtime/sessions"),
                             ("/v1/skills", "/v1/skills"),
                             ("/v1/threads", "/v1/threads/t1/runs"),
                             ("/v1/uploads", "/v1/uploads"),
                             ("/v1/vector_stores", "/v1/vector_stores"),
                             ("/v1/videos", "/v1/videos"),
                             ("/v1/webhooks", "/v1/webhooks")):
            with self.subTest(family=family, path=path):
                status, raw = self.post(path, {"model": "basalt", "input": "hi"})
                self.assertEqual(status, 501, raw)
                error = json.loads(raw)["error"]
                self.assertEqual((error["code"], error["type"]), ("unsupported_endpoint", "unsupported"))
                self.assertIn(f"{family} is not implemented", error["message"])

    def test_a_get_on_an_unserved_family_is_a_five_oh_one_too(self):
        for path in ("/v1/files", "/v1/files/file-1/content", "/v1/vector_stores/vs_1/files"):
            with self.subTest(path=path):
                status, body = self.get(path)
                self.assertEqual(status, 501, body)
                self.assertEqual(body["error"]["code"], "unsupported_endpoint")

    def test_a_url_in_no_openai_family_stays_an_unknown_url(self):
        # the last ones are subpaths of families this server partly serves, and names that only look like one
        for path in ("/v1/filestore", "/v1/fil", "/v1/no-such-route", "/v1/chat/completions/cs_1",
                     "/v1/audio/translations"):
            with self.subTest(path=path):
                status, raw = self.post(path, {"model": "basalt"})
                self.assertEqual(status, 404, raw)
                self.assertEqual(json.loads(raw)["error"]["code"], "unknown_url")

    def test_an_unknown_v1_url_is_openais_not_found(self):
        status, raw = self.post("/v1/no-such-route", {"model": "basalt"})
        self.assertEqual(status, 404, raw)
        error = json.loads(raw)["error"]
        self.assertEqual((error["code"], error["type"]), ("unknown_url", "invalid_request_error"))

    # --- /v1/audio/transcriptions
    def _post_multipart(self, path, fields, filename="clip.wav", file_bytes=b"RIFF\x24\x00\x00\x00WAVEfmt "):
        boundary = "----BasaltTestBoundary7d9a"
        parts = []
        for k, v in fields.items():
            parts.append((
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n"
            ).encode("utf-8"))
        if file_bytes is not None:
            parts.append((
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8") + file_bytes + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request(
                "POST",
                path,
                body=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            r = c.getresponse()
            return r.status, r.getheader("Content-Type"), r.read().decode("utf-8")
        finally:
            c.close()

    def test_audio_transcriptions_returns_501_when_no_asr_model_loaded(self):
        status, _ct, raw = self._post_multipart("/v1/audio/transcriptions", {"model": "basalt"})
        self.assertEqual(status, 501, raw)
        err = json.loads(raw)["error"]
        self.assertEqual(err["code"], "unsupported_endpoint")

    def test_audio_transcriptions_rejects_bad_inputs_with_400(self):
        status, raw = self.post("/v1/audio/transcriptions", {"model": "basalt"})
        self.assertEqual(status, 400, raw)

        b64 = base64.b64encode(b"RIFFdata").decode("ascii")
        status, raw = self.post(
            "/v1/audio/transcriptions",
            {"model": "basalt", "audio": b64, "response_format": "srt"},
        )
        self.assertEqual(status, 400, raw)
        self.assertIn("response_format", json.loads(raw)["error"]["message"])

    def test_audio_transcriptions_multipart_and_json_formats(self):
        calls = []

        def fake_transcribe(audio_bytes, *, filename, language, prompt, response_format, temperature):
            calls.append((audio_bytes, filename, language, prompt, response_format, temperature))
            return {
                "text": "hello basalt",
                "language": language or "en",
                "duration": 1.25,
                "segments": [{"id": 0, "start": 0.0, "end": 1.25, "text": "hello basalt"}],
            }

        self.svc.transcribe_audio = fake_transcribe
        try:
            status, ct, raw = self._post_multipart(
                "/v1/audio/transcriptions",
                {"model": "basalt", "language": "en", "response_format": "json"},
                filename="sample.wav",
                file_bytes=b"WAVBYTES",
            )
            self.assertEqual(status, 200, raw)
            self.assertIn("application/json", ct)
            self.assertEqual(json.loads(raw), {"text": "hello basalt"})

            status, ct, raw = self._post_multipart(
                "/v1/audio/transcriptions",
                {"model": "basalt", "response_format": "text"},
                file_bytes=b"WAVBYTES",
            )
            self.assertEqual(status, 200, raw)
            self.assertIn("text/plain", ct)
            self.assertEqual(raw, "hello basalt")

            b64 = base64.b64encode(b"WAVBYTES2").decode("ascii")
            status, raw = self.post(
                "/v1/audio/transcriptions",
                {"model": "basalt", "audio": b64, "language": "fr", "response_format": "verbose_json"},
            )
            self.assertEqual(status, 200, raw)
            body = json.loads(raw)
            self.assertEqual(body["task"], "transcribe")
            self.assertEqual(body["language"], "fr")
            self.assertEqual(body["text"], "hello basalt")
            self.assertEqual(len(body["segments"]), 1)
            self.assertEqual(calls[-1][0], b"WAVBYTES2")
        finally:
            delattr(self.svc, "transcribe_audio")


if __name__ == "__main__":
    unittest.main()
