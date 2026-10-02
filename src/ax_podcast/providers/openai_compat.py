"""OpenAI 호환 엔드포인트 — P4b EXAONE(Friendli) 용.

Friendli·vLLM·그 밖의 서빙 스택이 대부분 OpenAI 호환 `chat/completions` 를 낸다.
벤더마다 클라이언트를 하나씩 붙이는 대신 호환 규격 하나로 받고, 주소는 config에서
온다. EXAONE을 다른 서빙으로 옮기거나 로컬 vLLM으로 바꿀 때 코드가 바뀌지 않는다.

의존성을 늘리지 않으려고 표준 라이브러리 `urllib` 로 호출한다.
요청 하나에 JSON 한 번 주고받는 것이 전부라 SDK가 할 일이 없다.

프리픽스 캐싱
-------------
호환 스택들은 보통 **요청 앞부분이 같으면** 알아서 캐시한다(automatic prefix
caching). 그래서 `cache_prefix` 를 항상 첫 메시지로, 같은 순서로 넣는다.
서버가 알려주면 `usage.prompt_tokens_details.cached_tokens` 를 받아 남긴다.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .base import LLMRequest, LLMResponse, ProviderError

#: 재시도해도 되는 HTTP 상태.
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

#: 벤더별 기본값. 주소를 코드에 박는 것이 아니라 "기본값"이고, config·환경변수가 이긴다.
PRESETS = {
    "friendli": {
        "base_url": "https://api.friendli.ai/serverless/v1",
        "api_key_env": "FRIENDLI_TOKEN",
        "base_url_env": "FRIENDLI_BASE_URL",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_BASE_URL",
    },
}


class OpenAICompatProvider:
    """model 이름과 주소는 config에서 온다."""

    def __init__(
        self,
        model: str = "",
        *,
        provider_name: str = "openai",
        base_url: str | None = None,
        api_key_env: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        if not model:
            raise ValueError(
                f"{provider_name} provider에 model이 없습니다. "
                f"presets/default.yaml 의 models 에 `{provider_name}:<모델id>` 로 적으십시오."
            )
        preset = PRESETS.get(provider_name, PRESETS["openai"])
        self.name = provider_name
        self.model = model
        self._api_key_env = api_key_env or preset["api_key_env"]
        self._base_url = (
            base_url or os.getenv(preset["base_url_env"]) or preset["base_url"]
        ).rstrip("/")
        self._timeout = timeout_seconds

    def complete(self, req: LLMRequest) -> LLMResponse:
        api_key = os.getenv(self._api_key_env)
        if not api_key:
            raise ProviderError(
                self.name,
                f"{self._api_key_env} 환경변수가 없습니다. 키를 레포에 넣지 마십시오.",
                retryable=False,
            )

        messages: list[dict] = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        # 캐시가 걸리려면 앞부분이 같아야 한다. 순서를 여기서 고정한다.
        if req.cache_prefix:
            messages.append({"role": "user", "content": req.cache_prefix})
        if req.prompt:
            messages.append({"role": "user", "content": req.prompt})
        if not any(m["role"] == "user" for m in messages):
            raise ProviderError(self.name, "빈 프롬프트", retryable=False)

        body: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }
        if req.json_mode:
            body["response_format"] = {"type": "json_object"}
        if req.stop:
            body["stop"] = list(req.stop)

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise ProviderError(
                self.name,
                f"HTTP {e.code}: {detail}",
                retryable=e.code in RETRYABLE_STATUS,
            ) from e
        except urllib.error.URLError as e:
            # 연결 자체가 안 됐다. 주소·네트워크 문제이므로 다시 걸어볼 가치가 있다.
            raise ProviderError(self.name, f"연결 실패: {e.reason}", retryable=True) from e

        return self._to_response(data)

    def _to_response(self, data: dict) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(self.name, "choices가 비어 있습니다", retryable=True)
        text = (choices[0].get("message") or {}).get("content") or ""
        if not text.strip():
            raise ProviderError(self.name, "응답이 비어 있습니다", retryable=True)

        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        return LLMResponse(
            text=text.strip(),
            model=data.get("model") or self.model,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            cached_tokens=cached,
            raw=data,
        )
