"""Gemini — 생성 쪽 provider.

`legacy/podcast/generate.py`가 실제로 돌려본 호출 방식을 그대로 가져왔다.
google-genai SDK, `json_mode`는 `response_mime_type`, 온도는 호출부가 정한다.

프리픽스 캐싱
-------------
한 기사의 모든 턴이 같은 팩트카드 블록을 본다. P3 대본 생성과 J1 판정이
턴 수만큼 호출되므로, 카드 블록이 매번 새 입력으로 계산되면 토큰이 턴 수만큼 곱해진다.

Gemini는 **요청 앞부분이 글자 단위로 같으면** 자동으로 캐시가 걸린다(암묵적 캐싱).
그래서 이 provider는 `cache_prefix`를 항상 맨 앞 블록에 같은 순서로 넣는다.
순서를 섞거나 사이에 다른 것을 끼우면 캐시가 깨지므로, 그 조립을 호출부에 맡기지
않고 여기서 고정한다. 실제로 걸렸는지는 `LLMResponse.cached_tokens`로 확인한다.
"""

from __future__ import annotations

import os

from .base import LLMRequest, LLMResponse, ProviderError

#: 재시도해도 되는 HTTP 상태. 429는 쿼터, 5xx는 서버 쪽 문제다.
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class GeminiProvider:
    """model 이름은 config에서 온다. 여기에 박지 않는다."""

    name = "gemini"

    def __init__(
        self,
        model: str = "",
        *,
        api_key_env: str = "GEMINI_API_KEY",
        timeout_seconds: float | None = None,
    ) -> None:
        if not model:
            raise ValueError(
                "gemini provider에 model이 없습니다. "
                "presets/default.yaml 의 models 에 `gemini:<모델id>` 로 적으십시오."
            )
        self.model = model
        self._api_key_env = api_key_env
        self._timeout_seconds = timeout_seconds
        self._client = None

    def _ensure_client(self):
        """SDK import와 클라이언트 생성을 호출 시점까지 늦춘다.

        `ax_podcast` 를 import 하는 것만으로 google-genai 가 필요해지면,
        결정론 단계만 돌리는 테스트와 CLI `estimate`·`schema` 가 설치를 요구받는다.
        """
        if self._client is not None:
            return self._client

        try:
            from google import genai
        except ImportError as e:  # pragma: no cover - 설치 환경 의존
            raise ProviderError(
                self.name,
                "google-genai 가 설치되지 않았습니다. `pip install 'ax-podcast[providers]'`",
                retryable=False,
            ) from e

        api_key = os.getenv(self._api_key_env)
        if not api_key:
            raise ProviderError(
                self.name,
                f"{self._api_key_env} 환경변수가 없습니다. 키를 레포에 넣지 마십시오.",
                retryable=False,
            )

        kwargs = {"api_key": api_key}
        if self._timeout_seconds:
            # SDK는 밀리초를 받는다.
            kwargs["http_options"] = {"timeout": int(self._timeout_seconds * 1000)}
        self._client = genai.Client(**kwargs)
        return self._client

    def complete(self, req: LLMRequest) -> LLMResponse:
        client = self._ensure_client()
        from google.genai import types

        # 캐시가 걸리려면 앞부분이 글자 단위로 같아야 한다. 순서를 여기서 고정한다.
        contents = [c for c in (req.cache_prefix, req.prompt) if c]
        if not contents:
            raise ProviderError(self.name, "빈 프롬프트", retryable=False)

        config = types.GenerateContentConfig(
            system_instruction=req.system,
            temperature=req.temperature,
            max_output_tokens=req.max_tokens,
            response_mime_type="application/json" if req.json_mode else None,
            stop_sequences=list(req.stop) or None,
        )

        try:
            response = client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except Exception as e:  # SDK 예외 계층에 의존하지 않는다
            raise ProviderError(self.name, str(e), retryable=_is_retryable(e)) from e

        text = (response.text or "").strip()
        if not text:
            # 빈 응답은 보통 안전 필터나 토큰 상한이다. 재시도할 가치가 있다.
            raise ProviderError(self.name, "응답이 비어 있습니다", retryable=True)

        usage = getattr(response, "usage_metadata", None)
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
            cached_tokens=getattr(usage, "cached_content_token_count", None),
            raw=response,
        )


def _is_retryable(exc: Exception) -> bool:
    """상태 코드를 알 수 있으면 그걸로, 모르면 재시도 쪽으로 기운다.

    재시도 한도는 config(`retry.*`)가 정하므로 여기서 틀려도 무한히 돌지 않는다.
    """
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value in RETRYABLE_STATUS
    return True
