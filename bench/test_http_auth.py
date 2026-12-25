"""Local tests: no GPU or external API required."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import api_checks
import dual_throughput
import fresh_decode
from http_auth import api_key, headers


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer test-token":
            self.send_error(401)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        if body.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for value in (
                {"choices": [{"delta": {"content": "a"}}]},
                {"choices": [{"delta": {"content": "b"}}]},
                {"usage": {"completion_tokens": 2}},
            ):
                self.wfile.write(("data: " + json.dumps(value) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"usage": {"completion_tokens": 2}}).encode())


class AuthTests(unittest.TestCase):
    def test_precedence_and_optional(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(api_key())
            self.assertEqual(headers({"X": "1"}), {"X": "1"})
            os.environ["OPENAI_API_KEY"] = "fallback"
            self.assertEqual(headers()["Authorization"], "Bearer fallback")
            os.environ["VLLM_API_KEY"] = "preferred"
            self.assertEqual(headers()["Authorization"], "Bearer preferred")
            self.assertEqual(headers({"authorization": "custom"}), {"authorization": "custom"})

    def test_authenticated_http_and_concurrency(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with patch.dict(os.environ, {"VLLM_API_KEY": "test-token"}):
                self.assertEqual(api_checks.post(base + "/v1/chat/completions", {})["usage"]["completion_tokens"], 2)
                self.assertEqual(fresh_decode.run(base, "model", "test", 2)[0], 2)
                group = dual_throughput.run_group(base + "/v1", "model", 2, 2, "test", 0)
                self.assertEqual(group["completion_tokens"], 4)
                self.assertGreater(group["aggregate_tok_s"], 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
