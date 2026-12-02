"""A localhost stand-in for an OpenAI-style model server, for tests only.

It answers GET /v1/models and POST /v1/chat/completions, records every body and
header it was sent, and can be told to sleep, to reject reasoning_effort or to fail
with a status. Tests read back what it saw; it never keeps the key between runs.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeModelServer:
    """One model server on localhost, with answers taken from a queue."""

    def __init__(self, model_id="fixture-model-1", sleep=0.0, key=None):
        self.model_id = model_id
        self.sleep = sleep
        self.key = key
        self.posts = []
        self.gets = []
        self.replies = deque()
        self.models_replies = deque()
        self.server = None
        self.thread = None
        self._handler = _make_handler(self)

    # -- control ----------------------------------------------------------

    def queue_reply(self, body, status=200):
        """The next POST answers with this JSON body and status."""
        self.replies.append((status, body))

    def queue_completion(self, text, usage=None):
        body = {"choices": [{"message": {"role": "assistant", "content": text}}]}
        if usage is not None:
            body["usage"] = usage
        self.queue_reply(body)

    def queue_models(self, body, status=200):
        self.models_replies.append((status, body))

    def start(self):
        self.server = ThreadingHTTPServer(("localhost", 0), self._handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        if self.thread is not None:
            self.thread.join(timeout=5)
            self.thread = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    @property
    def base_url(self):
        return f"http://localhost:{self.server.server_address[1]}"

    @property
    def last_post(self):
        return self.posts[-1] if self.posts else None


def _make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _json(self, status, payload):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            state.gets.append({"path": self.path, "headers": dict(self.headers)})
            if state.sleep:
                time.sleep(state.sleep)
            if not self.path.endswith("/models"):
                self._json(404, {"error": {"message": "no such path"}})
                return
            if state.models_replies:
                status, body = state.models_replies.popleft()
                self._json(status, body)
                return
            self._json(200, {"object": "list", "data": [{"id": state.model_id, "object": "model"}]})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except ValueError:
                body = {"unparsed": raw.decode("utf-8", errors="replace")}
            state.posts.append({"path": self.path, "headers": dict(self.headers), "body": body})
            if state.key is not None and self.headers.get("Authorization") != f"Bearer {state.key}":
                self._json(401, {"error": {"message": "bad key"}})
                return
            if state.sleep:
                time.sleep(state.sleep)
            if state.replies:
                status, payload = state.replies.popleft()
                self._json(status, payload)
                return
            self._json(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    return Handler
