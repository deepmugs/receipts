"""One chat-completions api for a local model server, set only from the environment.

The server address, the key and the model name come from MODEL_URL, MODEL_KEY and
MODEL_NAME and nowhere else. The key is never printed, never put in an error
message and never written to a file: only the request settings, the model name the
server reports at /v1/models and MODEL_NOTE reach the leg file.

Request settings are the ones the builders used: reasoning_effort "medium", no
temperature, and a 20-minute limit per request, after which the attempt fails. If
the server rejects reasoning_effort, that one request is retried once without it
and the api records it, so the leg can note it. MODEL_EXTRA, when given, is a
JSON object merged into every request body; anything else stops the run.

Nothing here quotes task content: every message this module raises is fixed words
plus a status code or a class name.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field

MODEL_URL_ENV = "MODEL_URL"
MODEL_KEY_ENV = "MODEL_KEY"
MODEL_NAME_ENV = "MODEL_NAME"
MODEL_EXTRA_ENV = "MODEL_EXTRA"
MODEL_NOTE_ENV = "MODEL_NOTE"

REASONING_EFFORT = "medium"
REQUEST_TIMEOUT_SECONDS = 20 * 60
REQUIRED_ENV = (MODEL_URL_ENV, MODEL_KEY_ENV, MODEL_NAME_ENV)
REJECTION_STATUS = (400, 404, 422)
REJECTION_MARK = "reasoning_effort"


class ModelConfigError(Exception):
    """The model is not set up in the environment. Names a variable, never a value."""


class RequestError(Exception):
    """A request did not come back with an answer."""


class _ReasoningRejected(Exception):
    """The server said it does not accept reasoning_effort; retry once without it."""


def _is_timeout(exc):
    """True for a timeout, however urllib reported it."""
    seen = 0
    while exc is not None and seen < 5:
        if isinstance(exc, TimeoutError):
            return True
        exc = getattr(exc, "reason", None) if isinstance(exc, urllib.error.URLError) else None
        seen += 1
    return isinstance(exc, TimeoutError)


def _read_error_body(exc):
    """The server's own error text, used only to spot a reasoning_effort rejection."""
    try:
        raw = exc.read()
    except (OSError, ValueError):
        return ""
    return (raw or b"").decode("utf-8", errors="replace")


@dataclass
class ApiSettings:
    """Where the model is and how to ask it. The key is carried, never shown."""

    base_url: str
    model: str
    api_key: str
    extra: dict = field(default_factory=dict)
    timeout: int = REQUEST_TIMEOUT_SECONDS
    reasoning_effort: str = REASONING_EFFORT

    def __repr__(self):
        return (
            f"ApiSettings(base_url={self.base_url!r}, model={self.model!r},"
            f" api_key='***', extra={sorted(self.extra)!r},"
            f" timeout={self.timeout!r}, reasoning_effort={self.reasoning_effort!r})"
        )

    @classmethod
    def from_env(cls, environ=None):
        """Build the settings from the environment only.

        Raises ModelConfigError naming the missing or bad variable, never its value.
        """
        environ = os.environ if environ is None else environ
        values = {}
        for name in REQUIRED_ENV:
            value = (environ.get(name) or "").strip()
            if not value:
                raise ModelConfigError(f"{name} is not set")
            values[name] = value
        extra = _extra_from_env(environ)
        return cls(
            base_url=values[MODEL_URL_ENV],
            model=values[MODEL_NAME_ENV],
            api_key=values[MODEL_KEY_ENV],
            extra=extra,
        )

    def summary(self):
        """What the leg file records about the requests. Never the key."""
        return {
            "reasoning_effort": self.reasoning_effort,
            "temperature": None,
            "request_timeout_seconds": self.timeout,
            "model_extra": json.loads(json.dumps(self.extra)),
        }

    def _root(self):
        root = self.base_url.rstrip("/")
        if not root.endswith("/v1"):
            root = f"{root}/v1"
        return root

    def chat_url(self):
        return f"{self._root()}/chat/completions"

    def models_url(self):
        return f"{self._root()}/models"


def _extra_from_env(environ):
    """MODEL_EXTRA as a JSON object, or a ModelConfigError that stops the run."""
    raw = environ.get(MODEL_EXTRA_ENV)
    if raw is None or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        raise ModelConfigError(f"{MODEL_EXTRA_ENV} is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise ModelConfigError(f"{MODEL_EXTRA_ENV} is not a JSON object")
    return parsed


class ModelApi:
    """Asks one model server for an answer, with the builders' request settings."""

    def __init__(self, settings, urlopen=None):
        self.settings = settings
        self._urlopen = urlopen or urllib.request.urlopen
        self.reasoning_effort_rejected = False
        self.request_count = 0

    def __repr__(self):
        return f"ModelApi({self.settings!r})"

    def _headers(self):
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.api_key}",
        }

    def body(self, prompt, with_reasoning=True):
        """The request body: reasoning_effort when allowed, no temperature, then MODEL_EXTRA."""
        body = {
            "model": self.settings.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if with_reasoning:
            body["reasoning_effort"] = self.settings.reasoning_effort
        body.update(self.settings.extra)
        return body

    def _open(self, url, data=None, method="POST"):
        request = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        self.request_count += 1
        return self._urlopen(request, timeout=self.settings.timeout)

    def ask(self, prompt, attempt_number=1):
        """Ask once and return (answer text, usage the server reported).

        When the server rejects reasoning_effort, this one request is retried once
        without it and reasoning_effort_rejected is left set.
        """
        try:
            return self._one(self.body(prompt, with_reasoning=True))
        except _ReasoningRejected:
            self.reasoning_effort_rejected = True
            print(
                "the server rejected reasoning_effort; retrying this request without it",
                file=sys.stderr,
            )
        try:
            return self._one(self.body(prompt, with_reasoning=False))
        except _ReasoningRejected:
            raise RequestError(
                "the server refused the request even without reasoning_effort"
            ) from None

    def served_model(self):
        """The model name the server reports at /v1/models."""
        try:
            with self._open(self.settings.models_url(), method="GET") as response:
                data = json.loads(response.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = _read_error_body(exc)
            print(f"model list failed: {exc.code} {detail[:200]}", file=sys.stderr)
            raise RequestError("the server did not report its model name") from None
        except urllib.error.URLError as exc:
            if _is_timeout(exc):
                raise RequestError(
                    f"the model list took longer than {self.settings.timeout} seconds"
                ) from None
            print(f"model list could not reach the server: {exc.reason}", file=sys.stderr)
            raise RequestError("the server did not report its model name") from None
        except (OSError, ValueError) as exc:
            print(f"model list is not usable: {exc.__class__.__name__}", file=sys.stderr)
            raise RequestError("the server did not report its model name") from None
        entries = data.get("data") if isinstance(data, dict) else None
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]:
                    return entry["id"]
        raise RequestError("the server did not report its model name")

    def _one(self, body):
        payload = json.dumps(body).encode("utf-8")
        try:
            with self._open(self.settings.chat_url(), data=payload) as response:
                data = json.loads(response.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = _read_error_body(exc)
            if exc.code in REJECTION_STATUS and REJECTION_MARK in detail:
                raise _ReasoningRejected() from None
            print(f"request failed: {exc.code} {detail[:200]}", file=sys.stderr)
            raise RequestError(f"the server refused the request (status {exc.code})") from None
        except urllib.error.URLError as exc:
            if _is_timeout(exc):
                raise RequestError(
                    f"the request took longer than {self.settings.timeout} seconds"
                ) from None
            print(f"request could not reach the server: {exc.reason}", file=sys.stderr)
            raise RequestError("the server could not be reached") from None
        except TimeoutError:
            raise RequestError(
                f"the request took longer than {self.settings.timeout} seconds"
            ) from None
        except (OSError, ValueError) as exc:
            print(f"request answer is not usable: {exc.__class__.__name__}", file=sys.stderr)
            raise RequestError("the server answer was not usable") from None
        text, usage = _answer_of(data)
        if text is None:
            raise RequestError("the server answer had no text")
        return text, usage


def _answer_of(data):
    """(text, usage) from an OpenAI-style chat completion, or (None, None)."""
    if not isinstance(data, dict):
        return None, None
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            usage = data.get("usage")
            return message["content"], usage if isinstance(usage, dict) else None
    return None, None
