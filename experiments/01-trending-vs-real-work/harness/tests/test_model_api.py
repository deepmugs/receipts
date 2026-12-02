"""The model api against a localhost fake server: settings, served name, retries.

Every request setting the builders used is asserted on the body the fake server
really received: reasoning_effort "medium", no temperature, the 20-minute limit, the
one retry without reasoning_effort, and MODEL_EXTRA merged in. The key is only ever
taken from the environment and never printed or stored.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.api import (  # noqa: E402
    MODEL_EXTRA_ENV,
    MODEL_KEY_ENV,
    MODEL_NAME_ENV,
    MODEL_URL_ENV,
    REQUEST_TIMEOUT_SECONDS,
    ApiSettings,
    ModelApi,
    ModelConfigError,
    RequestError,
)
from tests.fake_server import FakeModelServer  # noqa: E402

SERVER_KEY = "local-test-key-not-a-secret"


@pytest.fixture
def server():
    fake = FakeModelServer(model_id="fixture-model-1", sleep=0.0, key=SERVER_KEY)
    fake.start()
    yield fake
    fake.stop()


def settings_for(fake, extra=None, timeout=REQUEST_TIMEOUT_SECONDS):
    settings = ApiSettings(
        base_url=fake.base_url,
        model="asked-model",
        api_key=SERVER_KEY,
        extra=extra or {},
    )
    settings.timeout = timeout
    return settings


# -- where the settings come from -----------------------------------------


def test_settings_come_from_the_environment_only():
    settings = ApiSettings.from_env(
        {
            MODEL_URL_ENV: "http://localhost:9/v1",
            MODEL_KEY_ENV: "k",
            MODEL_NAME_ENV: "m",
        }
    )
    assert settings.base_url == "http://localhost:9/v1"
    assert settings.model == "m"
    assert settings.api_key == "k"
    assert settings.extra == {}


@pytest.mark.parametrize("missing", [MODEL_URL_ENV, MODEL_KEY_ENV, MODEL_NAME_ENV])
def test_a_missing_variable_names_it_and_stops(missing):
    environ = {MODEL_URL_ENV: "u", MODEL_KEY_ENV: "k", MODEL_NAME_ENV: "m"}
    del environ[missing]
    with pytest.raises(ModelConfigError) as caught:
        ApiSettings.from_env(environ)
    assert missing in str(caught.value)


def test_the_key_is_never_printed_or_repeated():
    secret = "very-private-key"
    settings = ApiSettings(
        base_url="http://localhost:9", model="m", api_key=secret
    )
    assert secret not in repr(settings)
    assert secret not in json.dumps(settings.summary())
    assert secret not in str(ModelApi(settings))


def test_summary_records_the_settings_the_leg_needs():
    settings = ApiSettings(
        base_url="http://localhost:9",
        model="m",
        api_key="k",
        extra={"chat_template_kwargs": {"enable_thinking": True}},
    )
    summary = settings.summary()
    assert summary["reasoning_effort"] == "medium"
    assert summary["temperature"] is None
    assert summary["request_timeout_seconds"] == REQUEST_TIMEOUT_SECONDS
    assert summary["model_extra"] == {"chat_template_kwargs": {"enable_thinking": True}}
    # the recorded copy is detached from the live one
    summary["model_extra"]["chat_template_kwargs"]["enable_thinking"] = False
    assert settings.extra["chat_template_kwargs"]["enable_thinking"] is True


# -- model_extra ----------------------------------------------------------


def test_model_extra_is_merged_into_every_body(server):
    api = ModelApi(
        settings_for(server, extra={"chat_template_kwargs": {"enable_thinking": True}})
    )
    server.queue_completion("one")
    server.queue_completion("two")
    api.ask("first", 1)
    api.ask("second", 2)
    for post in server.posts:
        assert post["body"]["chat_template_kwargs"] == {"enable_thinking": True}


def test_model_extra_must_be_a_json_object():
    base = {MODEL_URL_ENV: "u", MODEL_KEY_ENV: "k", MODEL_NAME_ENV: "m"}
    with pytest.raises(ModelConfigError):
        ApiSettings.from_env({**base, MODEL_EXTRA_ENV: "[1, 2]"})
    with pytest.raises(ModelConfigError):
        ApiSettings.from_env({**base, MODEL_EXTRA_ENV: "not json"})
    with pytest.raises(ModelConfigError):
        ApiSettings.from_env({**base, MODEL_EXTRA_ENV: '"a string"'})
    settings = ApiSettings.from_env({**base, MODEL_EXTRA_ENV: "{}"})
    assert settings.extra == {}


def test_model_extra_reaches_the_recorder():
    settings = ApiSettings.from_env(
        {
            MODEL_URL_ENV: "u",
            MODEL_KEY_ENV: "k",
            MODEL_NAME_ENV: "m",
            MODEL_EXTRA_ENV: '{"top_k": 5}',
        }
    )
    assert settings.summary()["model_extra"] == {"top_k": 5}


# -- the request body ----------------------------------------------------


def test_body_carries_reasoning_effort_medium_and_no_temperature(server):
    api = ModelApi(settings_for(server))
    server.queue_completion("answer text", usage={"completion_tokens": 7})
    text, usage = api.ask("the prompt", 1)
    assert text == "answer text"
    assert usage == {"completion_tokens": 7}
    body = server.last_post["body"]
    assert body["reasoning_effort"] == "medium"
    assert "temperature" not in body
    assert body["model"] == "asked-model"
    assert body["messages"] == [{"role": "user", "content": "the prompt"}]
    assert server.last_post["headers"]["Authorization"] == f"Bearer {SERVER_KEY}"


def test_request_limit_is_twenty_minutes(server):
    settings = settings_for(server)
    assert settings.timeout == 1200
    assert REQUEST_TIMEOUT_SECONDS == 20 * 60
    assert settings.summary()["request_timeout_seconds"] == 1200


def test_a_request_past_its_limit_fails_the_attempt(server):
    server.sleep = 1.0
    api = ModelApi(settings_for(server, timeout=0.2))
    server.queue_completion("too late")
    with pytest.raises(RequestError) as caught:
        api.ask("prompt", 1)
    assert "took longer than" in str(caught.value)


# -- reasoning_effort rejection -----------------------------------------


@pytest.mark.parametrize("status", [400, 404, 422])
def test_a_rejected_reasoning_effort_is_retried_once_without_it(server, status):
    api = ModelApi(settings_for(server))
    server.queue_reply({"error": {"message": "unknown parameter: reasoning_effort"}}, status=status)
    server.queue_completion("after retry")
    text, _usage = api.ask("prompt", 1)
    assert text == "after retry"
    assert api.reasoning_effort_rejected is True
    assert len(server.posts) == 2
    assert server.posts[0]["body"]["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in server.posts[1]["body"]


def test_only_the_rejected_request_is_retried(server):
    api = ModelApi(settings_for(server))
    server.queue_reply({"error": {"message": "unknown parameter: reasoning_effort"}}, status=400)
    server.queue_completion("first")
    server.queue_completion("second")
    api.ask("first prompt", 1)
    api.ask("second prompt", 2)
    # the retry belongs to the rejected request alone: the next request is sent
    # with the builders' settings again, so each request pays at most one retry
    assert len(server.posts) == 3
    assert server.posts[2]["body"]["reasoning_effort"] == "medium"


def test_a_second_rejection_reports_a_refused_request(server):
    api = ModelApi(settings_for(server))
    for _ in range(2):
        server.queue_reply({"error": {"message": "unknown parameter: reasoning_effort"}}, status=400)
    with pytest.raises(RequestError):
        api.ask("prompt", 1)


def test_an_other_400_is_not_treated_as_a_rejection(server):
    api = ModelApi(settings_for(server))
    server.queue_reply({"error": {"message": "the prompt is too long"}}, status=400)
    with pytest.raises(RequestError) as caught:
        api.ask("prompt", 1)
    assert "status 400" in str(caught.value)
    assert api.reasoning_effort_rejected is False
    assert len(server.posts) == 1


def test_a_500_is_reported_as_a_refused_request(server):
    api = ModelApi(settings_for(server))
    server.queue_reply({"error": {"message": "internal"}}, status=500)
    with pytest.raises(RequestError):
        api.ask("prompt", 1)
    assert len(server.posts) == 1


def test_an_answer_without_text_fails_the_attempt(server):
    api = ModelApi(settings_for(server))
    server.queue_reply({"choices": []})
    with pytest.raises(RequestError):
        api.ask("prompt", 1)


# -- the served model name ----------------------------------------------


def test_served_model_name_comes_from_models(server):
    api = ModelApi(settings_for(server))
    assert api.served_model() == "fixture-model-1"
    assert server.gets[-1]["path"].endswith("/models")


def test_served_model_name_of_a_different_build_is_recorded(server):
    server.model_id = "qwen3.8-27b-2025-11-20-awq"
    api = ModelApi(settings_for(server))
    assert api.served_model() == "qwen3.8-27b-2025-11-20-awq"


def test_a_model_list_without_a_name_is_an_error(server):
    api = ModelApi(settings_for(server))
    server.queue_models({"data": []})
    with pytest.raises(RequestError):
        api.served_model()


def test_a_model_list_failure_is_an_error(server):
    api = ModelApi(settings_for(server))
    server.queue_models({"error": {"message": "nope"}}, status=500)
    with pytest.raises(RequestError):
        api.served_model()


def test_urls_end_at_v1_once():
    settings = ApiSettings(base_url="http://localhost:1", model="m", api_key="k")
    assert settings.chat_url() == "http://localhost:1/v1/chat/completions"
    assert settings.models_url() == "http://localhost:1/v1/models"
    other = ApiSettings(base_url="http://localhost:1/v1/", model="m", api_key="k")
    assert other.chat_url() == "http://localhost:1/v1/chat/completions"
