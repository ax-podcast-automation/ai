"""provider 등록.

`import ax_podcast` 만으로 google-genai·boto3 가 필요해지면, 결정론 단계만 돌리는
테스트와 `estimate`·`schema` CLI 가 설치를 요구받는다. 그래서 등록은 여기서 하되
실제 import 는 팩토리 안으로 미룬다 — 쓰는 provider 의 SDK만 있으면 된다.

    fake       네트워크 없이 도는 고정 응답. 단계 하나의 배선 테스트용
    rehearsal  프롬프트에서 입력을 읽어 유효한 답을 만든다. 키 없이 **에피소드 하나가
               끝까지** 나오게 한다 — 음성 테스트용 대본을 뽑는 자리다. 품질 판단 금지
    gemini     생성 (P1·P2b·P3·P4b)
    anthropic  심판 (J1·J2) + P5b. 1st-party API — 캐싱·자격증명이 단순하다
    bedrock    심판 대안. AWS를 써야 할 때
    friendli   OpenAI 호환 규격 (EXAONE 등)
    openai     OpenAI 호환 아무 엔드포인트. 로컬 vLLM 포함

모델 이름은 코드 어디에도 없다. `presets/default.yaml` 에서만 온다.
"""

from __future__ import annotations

from .base import LLMProvider, LLMRequest, LLMResponse, ProviderError
from .registry import StageProviders, available, build, register


def _fake(**opts) -> LLMProvider:
    from .fake import FakeProvider

    return FakeProvider(**opts)


def _rehearsal(**opts) -> LLMProvider:
    from .rehearsal import RehearsalProvider

    return RehearsalProvider(**opts)


def _gemini(**opts) -> LLMProvider:
    from .gemini import GeminiProvider

    return GeminiProvider(**opts)


def _anthropic(**opts) -> LLMProvider:
    from .anthropic_api import AnthropicProvider

    return AnthropicProvider(**opts)


def _bedrock(**opts) -> LLMProvider:
    from .bedrock import BedrockProvider

    return BedrockProvider(**opts)


def _openai_compat(provider_name: str):
    def factory(**opts) -> LLMProvider:
        from .openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(provider_name=provider_name, **opts)

    return factory


register("fake", _fake)
register("rehearsal", _rehearsal)
register("gemini", _gemini)
register("anthropic", _anthropic)
register("bedrock", _bedrock)
register("friendli", _openai_compat("friendli"))
register("openai", _openai_compat("openai"))

__all__ = [
    "LLMProvider",
    "LLMRequest",
    "LLMResponse",
    "ProviderError",
    "StageProviders",
    "available",
    "build",
    "register",
]
