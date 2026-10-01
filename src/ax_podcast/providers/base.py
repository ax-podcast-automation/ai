"""LLM provider 추상.

왜 필요한가
-----------
생성자와 심판이 같은 모델이면 자기 문장에 관대해진다(self-enhancement bias).
그러면 J2 검출률이 "판정이 정확하다"가 아니라 "자기편을 들었다"를 재는 숫자가 된다.
캘리브레이션이 이 프로젝트의 차별점이므로 여기서 타협하지 않는다.

배치안:  P3 = Gemini / P4b = EXAONE(Friendli) / J1, J2 = Bedrock Claude
presets/default.yaml 에서 단계별로 갈아끼운다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class LLMRequest:
    system: str | None = None
    prompt: str = ""
    # 프리픽스 캐싱 대상. 한 기사의 모든 턴이 같은 팩트카드를 공유하므로
    # 카드 블록을 여기 넣고 턴만 prompt로 바꾼다.
    cache_prefix: str | None = None
    temperature: float = 0.0
    max_tokens: int = 4096
    json_mode: bool = False
    stop: list[str] = field(default_factory=list)


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    raw: object | None = None


@runtime_checkable
class LLMProvider(Protocol):
    """모든 provider가 만족해야 하는 최소 계약."""

    name: str
    model: str

    def complete(self, req: LLMRequest) -> LLMResponse: ...


class ProviderError(RuntimeError):
    """호출 실패. 재시도 정책은 호출부가 결정한다."""

    def __init__(self, provider: str, message: str, *, retryable: bool = True) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.retryable = retryable
