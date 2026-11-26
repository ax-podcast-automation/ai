"""provider 배관.

여기서 확인하는 것은 모델 품질이 아니라 배선이다.

  - SDK 없이 import·build 가 되는가 (결정론 단계가 설치를 요구받지 않아야 한다)
  - cache_prefix 가 실제 캐싱 기구에 연결됐는가 (벤더마다 방식이 다르다)
  - 실패가 ProviderError 로 감싸이고 retryable 이 구분되는가
  - assert_distinct 가 생성자와 심판이 같을 때 **실제로 막는가**

마지막이 중요하다. 같은 모델로 재면 검출률이 "판정이 정확하다"가 아니라
"자기편을 들었다"를 재는 숫자가 되고, 그 숫자는 발표에 쓸 수 없다.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ax_podcast.providers import (
    LLMRequest,
    ProviderError,
    StageProviders,
    available,
    build,
)
from ax_podcast.providers.anthropic_api import AnthropicProvider
from ax_podcast.providers.bedrock import BedrockProvider, parse_json
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.providers.gemini import GeminiProvider
from ax_podcast.providers import openai_compat
from ax_podcast.providers.openai_compat import OpenAICompatProvider

# ── 등록 ──────────────────────────────────────────────────────────────


def test_registry_is_not_empty():
    """비어 있으면 build()가 항상 KeyError다."""
    expected = {"fake", "gemini", "anthropic", "bedrock", "friendli", "openai"}
    assert expected <= set(available())


def test_build_from_string_spec():
    p = build("fake:fake-p3")
    assert (p.name, p.model) == ("fake", "fake-p3")


def test_build_from_dict_spec_passes_options():
    p = build({"provider": "fake", "model": "fake-j1", "response": '{"verdict": "PASS"}'})
    assert json.loads(p.complete(LLMRequest(prompt="x")).text)["verdict"] == "PASS"


def test_unknown_provider_says_what_to_do():
    with pytest.raises(KeyError, match="등록되지 않은 provider"):
        build("gpt5:something")


@pytest.mark.parametrize("spec", ["gemini:g-1", "bedrock:b-1", "friendli:exaone"])
def test_build_does_not_need_the_sdk(spec: str):
    """SDK import는 호출 시점까지 미룬다.

    build 단계에서 import하면 gemini 하나 때문에 boto3까지 설치해야 한다.
    """
    assert build(spec).model


@pytest.mark.parametrize(
    "factory",
    [GeminiProvider, AnthropicProvider, BedrockProvider, OpenAICompatProvider],
)
def test_model_must_come_from_config(factory):
    """모델 이름을 코드에 박지 않으므로, 없으면 기본값으로 때우지 말고 실패해야 한다."""
    with pytest.raises(ValueError, match="model"):
        factory()


# ── fake — 네트워크 없는 배선 테스트 ─────────────────────────────────


def test_fake_returns_fixed_response_and_records_calls():
    p = FakeProvider(model="fake-p3", response="대본입니다")
    r = p.complete(LLMRequest(prompt="써라", cache_prefix="카드블록"))
    assert r.text == "대본입니다"
    assert r.model == "fake-p3"
    # 닫힌 세계 조건을 테스트가 직접 확인할 수 있어야 한다.
    assert p.calls[0].cache_prefix == "카드블록"


def test_fake_queue_lets_us_test_the_rewrite_loop():
    """1차 실패 → 2차 통과 같은 재시도 경로를 고정 응답으로 만들 수 있다."""
    p = FakeProvider(responses=["1차", "2차"])
    assert [p.complete(LLMRequest(prompt="x")).text for _ in range(3)] == [
        "1차",
        "2차",
        "{}",  # 큐가 비면 기본값
    ]


def test_fake_match_routes_by_prompt_content():
    p = FakeProvider(match={"팩트카드": "카드응답", "브릿지": "브릿지응답"})
    assert p.complete(LLMRequest(prompt="팩트카드를 만들어라")).text == "카드응답"
    assert p.complete(LLMRequest(cache_prefix="브릿지")).text == "브릿지응답"


def test_fake_can_fail_on_purpose():
    p = FakeProvider(fail_times=1)
    with pytest.raises(ProviderError) as e:
        p.complete(LLMRequest(prompt="x"))
    assert e.value.retryable
    assert p.complete(LLMRequest(prompt="x")).text == "{}"  # 다음 호출은 통과


def test_fake_reports_token_counts():
    """비용 집계 배선이 도는지 본다. 값 자체는 실제가 아니다."""
    r = FakeProvider().complete(LLMRequest(prompt="x" * 40, cache_prefix="y" * 80))
    assert r.input_tokens == 30
    assert r.cached_tokens == 20


# ── bedrock — 명시적 cachePoint · JSON 프리필 ─────────────────────────


class _FakeBedrockClient:
    """converse 호출을 받아 적고 고정 응답을 돌려준다."""

    def __init__(self, text: str = '"verdict": "PASS"}') -> None:
        self.text = text
        self.kwargs: dict = {}

    def converse(self, **kwargs):
        self.kwargs = kwargs
        return {
            "output": {"message": {"content": [{"text": self.text}]}},
            "usage": {
                "inputTokens": 1200,
                "outputTokens": 40,
                "cacheReadInputTokens": 980,
            },
        }


def bedrock_with_fake(**opts) -> tuple[BedrockProvider, _FakeBedrockClient]:
    p = BedrockProvider(model="claude-test", region="ap-northeast-2", **opts)
    client = _FakeBedrockClient()
    p._client = client  # SDK 자리에 가짜를 끼운다. 호출 모양을 확인하기 위한 seam이다.
    return p, client


def test_bedrock_puts_cache_point_after_the_prefix():
    """팩트카드 블록까지가 캐시된다. 턴마다 바뀌는 부분은 그 뒤에 와야 한다."""
    p, client = bedrock_with_fake()
    p.complete(LLMRequest(prompt="이 턴을 판정하라", cache_prefix="팩트카드 블록"))

    content = client.kwargs["messages"][0]["content"]
    assert content[0] == {"text": "팩트카드 블록"}
    assert content[1] == {"cachePoint": {"type": "default"}}
    assert content[2] == {"text": "이 턴을 판정하라"}


def test_bedrock_cache_can_be_turned_off():
    p, client = bedrock_with_fake(enable_cache=False)
    p.complete(LLMRequest(prompt="q", cache_prefix="prefix"))
    assert all("cachePoint" not in b for b in client.kwargs["messages"][0]["content"])


def test_bedrock_does_not_prefill_the_assistant_turn():
    """현행 Claude 모델은 assistant 프리필을 400으로 거부한다.

    `{` 프리필로 JSON을 강제하는 수법은 쓸 수 없다. 지시로 요구하고 계약으로 받는다.
    """
    p, client = bedrock_with_fake()
    p.complete(LLMRequest(prompt="판정", json_mode=True))

    roles = [m["role"] for m in client.kwargs["messages"]]
    assert roles == ["user"], "assistant 프리필이 들어가면 현행 모델에서 400이다"
    assert "JSON" in client.kwargs["system"][0]["text"]


def test_bedrock_omits_temperature_by_default():
    """샘플링 파라미터도 현행 모델에서 제거됐다. 보내면 400이다."""
    p, client = bedrock_with_fake()
    p.complete(LLMRequest(prompt="q", temperature=0.0))
    assert "temperature" not in client.kwargs["inferenceConfig"]

    p, client = bedrock_with_fake(send_temperature=True)
    p.complete(LLMRequest(prompt="q", temperature=0.3))
    assert client.kwargs["inferenceConfig"]["temperature"] == 0.3


def test_bedrock_reports_cache_hit():
    p, _ = bedrock_with_fake()
    r = p.complete(LLMRequest(prompt="q", cache_prefix="p"))
    assert (r.input_tokens, r.cached_tokens) == (1200, 980)


def test_bedrock_system_and_stop_are_passed():
    p, client = bedrock_with_fake()
    p.complete(LLMRequest(prompt="q", system="너는 심판이다", stop=["</끝>"]))
    assert client.kwargs["system"] == [{"text": "너는 심판이다"}]
    assert client.kwargs["inferenceConfig"]["stopSequences"] == ["</끝>"]


@pytest.mark.parametrize(
    "raw",
    [
        '{"verdict": "PASS"}',
        '설명을 덧붙였습니다.\n{"verdict": "PASS"}\n이상입니다.',
        '```json\n{"verdict": "PASS"}\n```',
    ],
)
def test_parse_json_salvages_a_chatty_judge(raw: str):
    """판정 하나를 버리는 것보다 건져보는 쪽이 낫다. 라벨링 표본이 줄어든다."""
    assert parse_json(raw) == {"verdict": "PASS"}


def test_parse_json_gives_up_loudly():
    with pytest.raises(ValueError, match="JSON"):
        parse_json("JSON이 없습니다")


# ── OpenAI 호환 (friendli) ───────────────────────────────────────────


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_urlopen(monkeypatch, payload: dict) -> dict:
    """urlopen을 가로채서 보낸 요청을 돌려준다."""
    sent: dict = {}

    def _urlopen(request, timeout=None):
        sent["url"] = request.full_url
        sent["headers"] = dict(request.headers)
        sent["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(payload)

    monkeypatch.setattr(openai_compat.urllib.request, "urlopen", _urlopen)
    return sent


OK_PAYLOAD = {
    "model": "exaone-3.5-32b",
    "choices": [{"message": {"content": "브릿지 문장입니다"}}],
    "usage": {
        "prompt_tokens": 800,
        "completion_tokens": 30,
        "prompt_tokens_details": {"cached_tokens": 700},
    },
}


def test_friendli_puts_prefix_first_for_cache_hits(monkeypatch):
    """앞부분이 같아야 캐시가 걸린다. 순서 조립을 호출부에 맡기지 않는다."""
    monkeypatch.setenv("FRIENDLI_TOKEN", "t")
    sent = fake_urlopen(monkeypatch, OK_PAYLOAD)

    p = build("friendli:exaone-3.5-32b")
    r = p.complete(
        LLMRequest(prompt="다음 꼭지로 넘겨라", cache_prefix="직전 답변", system="너는 앵커다")
    )

    roles = [m["role"] for m in sent["body"]["messages"]]
    assert roles == ["system", "user", "user"]
    assert sent["body"]["messages"][1]["content"] == "직전 답변"
    assert r.cached_tokens == 700
    assert r.text == "브릿지 문장입니다"


def test_friendli_json_mode_and_base_url_from_env(monkeypatch):
    monkeypatch.setenv("FRIENDLI_TOKEN", "t")
    monkeypatch.setenv("FRIENDLI_BASE_URL", "http://localhost:8000/v1")
    sent = fake_urlopen(monkeypatch, OK_PAYLOAD)

    build("friendli:exaone").complete(LLMRequest(prompt="x", json_mode=True))

    assert sent["url"] == "http://localhost:8000/v1/chat/completions"
    assert sent["body"]["response_format"] == {"type": "json_object"}


def test_missing_api_key_is_not_retryable(monkeypatch):
    """키가 없는 것은 다시 걸어도 똑같다. 재시도 루프를 돌리면 안 된다."""
    monkeypatch.delenv("FRIENDLI_TOKEN", raising=False)
    with pytest.raises(ProviderError) as e:
        build("friendli:exaone").complete(LLMRequest(prompt="x"))
    assert not e.value.retryable
    assert "FRIENDLI_TOKEN" in str(e.value)


def test_http_error_retryability_follows_status(monkeypatch):
    import urllib.error

    monkeypatch.setenv("FRIENDLI_TOKEN", "t")

    def raise_status(code):
        def _urlopen(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, code, "err", {}, io_bytes(b"{}")
            )

        return _urlopen

    def io_bytes(b):
        import io

        return io.BytesIO(b)

    p = build("friendli:exaone")

    monkeypatch.setattr(openai_compat.urllib.request, "urlopen", raise_status(429))
    with pytest.raises(ProviderError) as throttled:
        p.complete(LLMRequest(prompt="x"))
    assert throttled.value.retryable

    monkeypatch.setattr(openai_compat.urllib.request, "urlopen", raise_status(400))
    with pytest.raises(ProviderError) as bad_request:
        p.complete(LLMRequest(prompt="x"))
    assert not bad_request.value.retryable


def test_empty_response_is_retryable(monkeypatch):
    """안전 필터나 토큰 상한으로 비어 올 수 있다. 한 번 더 걸어볼 가치가 있다."""
    monkeypatch.setenv("FRIENDLI_TOKEN", "t")
    fake_urlopen(monkeypatch, {"choices": [{"message": {"content": "   "}}]})
    with pytest.raises(ProviderError) as e:
        build("friendli:exaone").complete(LLMRequest(prompt="x"))
    assert e.value.retryable


# ── anthropic — 심판 기본 경로 ───────────────────────────────────────


def anthropic_body(**opts) -> dict:
    """요청 본문만 만들어 본다. 네트워크도 SDK도 필요 없다."""
    from ax_podcast.providers.anthropic_api import AnthropicProvider

    req = opts.pop("req", LLMRequest(prompt="이 턴을 판정하라", cache_prefix="팩트카드 블록"))
    return AnthropicProvider(model="claude-test", **opts)._build_request(req)


def test_anthropic_marks_the_cache_at_the_end_of_the_prefix():
    """표시 앞의 모든 것이 캐시된다. 팩트카드 끝에 하나만 두면 system까지 덮는다."""
    blocks = anthropic_body()["messages"][0]["content"]
    assert blocks[0]["text"] == "팩트카드 블록"
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[1] == {"type": "text", "text": "이 턴을 판정하라"}
    assert "cache_control" not in blocks[1], "턴마다 바뀌는 부분을 캐시하면 매번 깨진다"


def test_anthropic_cache_can_be_turned_off():
    blocks = anthropic_body(enable_cache=False)["messages"][0]["content"]
    assert all("cache_control" not in b for b in blocks)


def test_anthropic_omits_temperature_by_default():
    """현행 Claude 모델은 샘플링 파라미터를 받으면 400이다."""
    assert "temperature" not in anthropic_body()
    assert anthropic_body(send_temperature=True, req=LLMRequest(prompt="q", temperature=0.2))[
        "temperature"
    ] == 0.2


def test_anthropic_does_not_prefill():
    """프리필이 거부되므로 메시지는 user 하나뿐이어야 한다."""
    body = anthropic_body(req=LLMRequest(prompt="판정", json_mode=True))
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert "JSON" in body["system"]


def test_anthropic_json_instruction_keeps_the_stage_system_prompt():
    """단계 프롬프트를 지우고 JSON 지시로 덮어쓰면 판정 기준이 사라진다."""
    body = anthropic_body(req=LLMRequest(prompt="x", system="너는 심판이다", json_mode=True))
    assert body["system"].startswith("너는 심판이다")
    assert "JSON" in body["system"]


def test_anthropic_judge_defaults_to_thinking_and_high_effort():
    """심판은 틀리면 안 되는 쪽이다. 비용은 캐싱으로 줄이고 깊이는 줄이지 않는다."""
    body = anthropic_body()
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}


def test_anthropic_cheap_stage_can_turn_thinking_off():
    """P5b는 구두점만 바꾸고 코드가 값 보존을 검증한다. 사고가 필요 없다."""
    body = anthropic_body(thinking=False, effort=None)
    assert "thinking" not in body
    assert "output_config" not in body


def test_anthropic_empty_prompt_is_not_retryable():
    with pytest.raises(ProviderError) as e:
        anthropic_body(req=LLMRequest())
    assert not e.value.retryable


def anthropic_with_response(**fields):
    from ax_podcast.providers.anthropic_api import AnthropicProvider

    provider = AnthropicProvider(model="claude-test")
    response = SimpleNamespace(content=[], model="claude-test", usage=None, stop_details=None, **fields)
    provider._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: response))
    return provider


def test_anthropic_truncated_output_names_the_token_ceiling():
    """잘린 판정 JSON 이 파싱 오류로만 보이면 원인을 못 찾는다. 사고 토큰도 한도에 든다."""
    provider = anthropic_with_response(stop_reason="max_tokens")
    with pytest.raises(ProviderError, match="max_tokens") as e:
        provider.complete(LLMRequest(prompt="판정", max_tokens=16000))
    assert not e.value.retryable


def test_j1_leaves_room_for_thinking():
    """Claude Opus 5.5 는 thinking 을 끌 수 없다. 판정 JSON 이 사고에 밀려 잘리면 안 된다."""
    from ax_podcast.judges.j1_factuality import J1_MAX_TOKENS

    assert J1_MAX_TOKENS >= 16000


# ── gemini — 사고 토큰 예산 ──────────────────────────────────────────


class _GeminiStub:
    """SDK 자리에 끼운다. 넘어간 config 를 붙잡고 정해둔 응답을 돌려준다."""

    def __init__(self, text: str = '{"ok": true}', finish_reason: object = "STOP") -> None:
        self.text = text
        self.finish_reason = finish_reason
        self.config = None
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.config = config
        candidate = SimpleNamespace(finish_reason=self.finish_reason)
        return SimpleNamespace(
            text=self.text,
            candidates=[candidate],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1, candidates_token_count=2, cached_content_token_count=0
            ),
        )


def _gemini(stub: _GeminiStub, **kwargs) -> GeminiProvider:
    provider = GeminiProvider("g-1", **kwargs)
    provider._client = stub
    return provider


def test_gemini_adds_headroom_so_thinking_does_not_eat_the_answer():
    """Gemini 3은 사고 토큰을 max_output_tokens 에서 깎는다.

    단계는 답변 예산만 말한다. 사고 몫을 얹지 않으면 답이 중간에 잘리고,
    잘린 JSON은 파서에서 "닫히지 않았습니다"로 터져 원인이 보이지 않는다.
    """
    stub = _GeminiStub()
    provider = _gemini(stub, thinking_headroom=4096)
    provider.complete(LLMRequest(prompt="써라", max_tokens=8192))
    assert stub.config.max_output_tokens == 8192 + 4096


def test_gemini_truncated_output_names_the_token_ceiling():
    """상한에 닿은 응답을 그대로 흘리면 JSON 파서가 엉뚱한 곳에서 터진다."""
    stub = _GeminiStub(text='{"cards": [', finish_reason=SimpleNamespace(name="MAX_TOKENS"))
    with pytest.raises(ProviderError) as e:
        _gemini(stub).complete(LLMRequest(prompt="써라", max_tokens=8192))
    assert "토큰 상한" in str(e.value)
    assert not e.value.retryable, "여유분을 늘려야 풀린다. 재시도로는 안 풀린다"


def test_gemini_plain_finish_reason_still_passes():
    """SDK가 enum을 쓰든 문자열을 쓰든 정상 종료는 통과해야 한다."""
    assert _gemini(_GeminiStub()).complete(LLMRequest(prompt="써라")).text == '{"ok": true}'


# ── assert_distinct — 생성자와 심판 분리 ─────────────────────────────


def test_assert_distinct_blocks_same_model_for_generator_and_judge():
    """J2 착수 전에 반드시 통과해야 하는 조건이다. 실제로 막는지 확인한다."""
    providers = StageProviders({"p3": "fake:same-model", "j1": "fake:same-model"})
    with pytest.raises(ValueError, match="self-enhancement"):
        providers.assert_distinct("p3", "j1")


def test_assert_distinct_passes_when_models_differ():
    providers = StageProviders({"p3": "fake:gen", "j1": "fake:judge"})
    providers.assert_distinct("p3", "j1")  # 예외가 없으면 통과


def test_assert_distinct_sees_through_different_providers():
    """provider가 달라도 모델이 같으면 같은 모델이다. 이름까지 같이 본다."""
    providers = StageProviders({"p3": "fake:x", "j1": {"provider": "fake", "model": "x"}})
    with pytest.raises(ValueError):
        providers.assert_distinct("p3", "j1")


def test_stage_providers_cache_instances():
    """단계마다 클라이언트를 새로 만들면 커넥션과 캐시 핸들이 낭비된다."""
    providers = StageProviders({"p3": "fake:gen"})
    assert providers.for_stage("p3") is providers.for_stage("p3")


def test_missing_stage_assignment_says_so():
    providers = StageProviders({"p3": "fake:gen"})
    with pytest.raises(KeyError, match="j1"):
        providers.for_stage("j1")
