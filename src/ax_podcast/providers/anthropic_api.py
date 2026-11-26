"""Claude 1st-party API — 심판 쪽 provider.

왜 Bedrock이 아니라 이쪽을 기본으로 두는가
------------------------------------------
심판(J1·J2)이 이 프로젝트의 본체다. 캘리브레이션 숫자가 거기서 나오고,
수백 번 돌려야 숫자가 모인다. 그래서 심판 경로는 셋을 요구한다.

  1. 프리픽스 캐싱이 확실히 걸려야 한다. 한 기사의 턴 전부가 같은 팩트카드를 본다
  2. 자격증명이 단순해야 한다. AWS 체인 설정이 실험 속도를 깎는다
  3. 재현 가능한 비용 집계. usage 가 캐시 읽기를 따로 알려줘야 한다

Bedrock(`bedrock.py`)은 남겨둔다 — 방송국이 AWS를 써야 하는 경우가 있다.
다만 그쪽은 Converse API라 구조화 출력이 없고 기능 반영이 늦다.

이 파일이 Claude SDK를 쓰는 유일한 자리다
------------------------------------------
파이프라인은 provider 중립이다. 단계 코드는 `LLMProvider` 프로토콜만 알고,
모델 이름은 `presets/default.yaml` 에서만 온다. 여기를 지워도 나머지가 돈다.

현행 모델에서 바뀐 것 둘 — 둘 다 400을 낸다
-------------------------------------------
  temperature   Opus 5 / Sonnet 5 계열에서 샘플링 파라미터가 제거됐다.
                보내면 400이다. 그래서 기본적으로 보내지 않는다.
  assistant 프리필  같은 계열에서 거부된다. Bedrock에서 쓰던 `{` 프리필로
                JSON을 강제하는 수법을 여기서는 쓸 수 없다. 대신 지시로 요구하고,
                받은 뒤 pydantic 계약으로 검증한다 — 어차피 그게 최종 관문이다.
"""

from __future__ import annotations

import os

from .base import LLMRequest, LLMResponse, ProviderError

#: 캐시가 걸리는 최소 프리픽스 길이는 모델마다 512~4096 토큰이다. 그보다 짧으면
#: 조용히 캐시되지 않는다. 팩트카드 블록이 이 아래로 내려가면 J1 비용이 턴 수만큼
#: 곱해지므로, 걸렸는지를 cached_tokens 로 확인한다.
MIN_CACHEABLE_HINT = 1024

#: json_mode 일 때 덧붙이는 지시. 프리필을 쓸 수 없으니 이것이 최선이고,
#: 뒤에서 pydantic 이 받아내므로 형식이 어긋나면 그 자리에서 드러난다.
JSON_INSTRUCTION = "반드시 JSON 객체 하나만 출력하십시오. 설명·머리말·코드펜스를 붙이지 마십시오."

#: 재시도해도 되는 HTTP 상태.
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class AnthropicProvider:
    """model 이름은 config에서 온다. 여기에 박지 않는다."""

    name = "anthropic"

    def __init__(
        self,
        model: str = "",
        *,
        api_key_env: str = "ANTHROPIC_API_KEY",
        effort: str | None = "high",
        thinking: bool = True,
        send_temperature: bool = False,
        enable_cache: bool = True,
        timeout_seconds: float | None = None,
    ) -> None:
        if not model:
            raise ValueError(
                "anthropic provider에 model이 없습니다. "
                "presets/default.yaml 의 models 에 `anthropic:<모델id>` 로 적으십시오."
            )
        self.model = model
        self._api_key_env = api_key_env
        # 심판은 틀리면 안 되는 쪽이라 effort를 낮추지 않는다. 비용은 캐싱으로 줄인다.
        self._effort = effort
        self._thinking = thinking
        # 구형 모델로 내려갈 때만 켠다. 현행 모델은 이 값을 받으면 400이다.
        self._send_temperature = send_temperature
        self._enable_cache = enable_cache
        self._timeout_seconds = timeout_seconds
        self._client = None

    def _ensure_client(self):
        """SDK import를 호출 시점까지 늦춘다. 결정론 단계는 이것 없이 돌아야 한다."""
        if self._client is not None:
            return self._client

        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - 설치 환경 의존
            raise ProviderError(
                self.name,
                "anthropic 이 설치되지 않았습니다. `pip install 'ax-podcast[providers]'`",
                retryable=False,
            ) from e

        if not os.getenv(self._api_key_env):
            raise ProviderError(
                self.name,
                f"{self._api_key_env} 환경변수가 없습니다. 키를 레포에 넣지 마십시오.",
                retryable=False,
            )

        kwargs: dict = {}
        if self._timeout_seconds:
            kwargs["timeout"] = self._timeout_seconds
        self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def _build_request(self, req: LLMRequest) -> dict:
        """요청 본문. 테스트가 이 모양을 직접 확인한다."""
        blocks: list[dict] = []
        if req.cache_prefix:
            prefix: dict = {"type": "text", "text": req.cache_prefix}
            if self._enable_cache:
                # 캐시는 프리픽스 일치다. 이 표시 앞의 모든 것(system 포함)이 캐시된다.
                # 그래서 표시를 팩트카드 블록 끝에 하나만 둔다.
                prefix["cache_control"] = {"type": "ephemeral"}
            blocks.append(prefix)
        if req.prompt:
            blocks.append({"type": "text", "text": req.prompt})
        if not blocks:
            raise ProviderError(self.name, "빈 프롬프트", retryable=False)

        system = req.system
        if req.json_mode:
            system = f"{system}\n\n{JSON_INSTRUCTION}" if system else JSON_INSTRUCTION

        body: dict = {
            "model": self.model,
            "max_tokens": req.max_tokens,
            "messages": [{"role": "user", "content": blocks}],
        }
        if system:
            body["system"] = system
        if self._thinking:
            body["thinking"] = {"type": "adaptive"}
        if self._effort:
            body["output_config"] = {"effort": self._effort}
        if self._send_temperature:
            body["temperature"] = req.temperature
        if req.stop:
            body["stop_sequences"] = list(req.stop)
        return body

    def complete(self, req: LLMRequest) -> LLMResponse:
        client = self._ensure_client()
        body = self._build_request(req)

        try:
            response = client.messages.create(**body)
        except Exception as e:  # SDK 예외 계층에 의존하지 않는다
            raise ProviderError(self.name, str(e), retryable=_is_retryable(e)) from e

        # 안전 분류기가 거부한 경우. 다시 걸어도 같으므로 재시도하지 않는다.
        if getattr(response, "stop_reason", None) == "refusal":
            detail = getattr(getattr(response, "stop_details", None), "category", None)
            raise ProviderError(
                self.name, f"모델이 응답을 거부했습니다 ({detail})", retryable=False
            )

        # 출력 상한에서 잘린 경우. 잘린 JSON 은 파싱 오류로만 보여 원인을 숨긴다.
        if getattr(response, "stop_reason", None) == "max_tokens":
            raise ProviderError(
                self.name,
                f"출력이 max_tokens({req.max_tokens})에서 잘렸습니다 — 사고 토큰도 이 한도에 든다",
                retryable=False,
            )

        text = "".join(
            b.text for b in response.content if getattr(b, "type", None) == "text"
        ).strip()
        if not text:
            raise ProviderError(self.name, "응답이 비어 있습니다", retryable=True)

        usage = getattr(response, "usage", None)
        return LLMResponse(
            text=text,
            model=getattr(response, "model", None) or self.model,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            cached_tokens=getattr(usage, "cache_read_input_tokens", None),
            raw=response,
        )


def _is_retryable(exc: Exception) -> bool:
    """상태 코드를 알 수 있으면 그걸로, 모르면 재시도 쪽으로 기운다."""
    value = getattr(exc, "status_code", None)
    if isinstance(value, int):
        return value in RETRYABLE_STATUS
    return True
