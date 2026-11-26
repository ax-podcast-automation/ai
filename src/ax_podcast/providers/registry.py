"""단계 이름 → provider 인스턴스.

단계별 모델 배치는 config에서 오고, 코드 어디에도 모델 이름이 박히지 않는다.
모델을 바꿀 때 프롬프트나 단계 로직을 건드리지 않기 위해서다.
"""

from __future__ import annotations

from typing import Callable

from .base import LLMProvider

# provider 이름 → 생성자.  실제 구현은 각 모듈이 등록한다.
_FACTORIES: dict[str, Callable[..., LLMProvider]] = {}


def register(name: str, factory: Callable[..., LLMProvider]) -> None:
    _FACTORIES[name] = factory


def available() -> list[str]:
    return sorted(_FACTORIES)


def build(spec: str | dict) -> LLMProvider:
    """`"gemini:gemini-2.5-pro"` 또는 {"provider": …, "model": …, …} 에서 만든다."""
    if isinstance(spec, str):
        provider, _, model = spec.partition(":")
        opts: dict = {"model": model} if model else {}
    else:
        opts = dict(spec)
        provider = opts.pop("provider")

    if provider not in _FACTORIES:
        raise KeyError(
            f"등록되지 않은 provider: {provider!r}. 사용 가능: {available()}. "
            "구현이 아직이면 providers/ 아래에 추가하고 register() 하십시오."
        )
    return _FACTORIES[provider](**opts)


class StageProviders:
    """파이프라인이 들고 다니는 단계별 provider 묶음."""

    def __init__(self, mapping: dict[str, str | dict | LLMProvider]) -> None:
        """값이 spec(문자열·dict)이면 처음 쓸 때 만든다. provider 인스턴스면 그대로 쓴다 —
        테스트가 단계별로 적대적 provider 를 꽂는 자리다 (불변식 테스트)."""
        self._specs = {k: v for k, v in mapping.items() if isinstance(v, (str, dict))}
        self._cache: dict[str, LLMProvider] = {
            k: v for k, v in mapping.items() if not isinstance(v, (str, dict))
        }

    def for_stage(self, stage: str) -> LLMProvider:
        if stage not in self._cache:
            if stage not in self._specs:  # 인스턴스로 받은 단계는 이미 캐시에 있다
                raise KeyError(f"config에 {stage} 모델 배치가 없습니다")
            self._cache[stage] = build(self._specs[stage])
        return self._cache[stage]

    def assert_distinct(self, *stages: str) -> None:
        """생성자와 심판이 같은 모델인지 확인한다.

        같으면 J1 판정 숫자를 발표에 쓸 수 없다.
        """
        seen: dict[str, str] = {}
        for s in stages:
            p = self.for_stage(s)
            key = f"{p.name}:{p.model}"
            if key in seen:
                raise ValueError(
                    f"{seen[key]}와 {s}가 같은 모델({key})입니다. "
                    "생성자와 심판이 같으면 self-enhancement bias로 검출률이 무의미해집니다."
                )
            seen[key] = s
