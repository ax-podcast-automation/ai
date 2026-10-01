"""Bedrock Claude — 심판 쪽 provider.

생성이 Gemini면 심판은 다른 모델이어야 한다. 같으면 self-enhancement bias로
검출률이 "판정이 정확하다"가 아니라 "자기편을 들었다"를 재는 숫자가 된다.
`StageProviders.assert_distinct()` 가 부팅 때 그걸 확인하고, 이 파일은 그 확인이
의미를 갖도록 심판 쪽 배관을 담당한다.

프리픽스 캐싱 — Bedrock은 명시적이다
------------------------------------
Gemini는 앞부분이 같으면 알아서 캐시하지만, Bedrock은 `cachePoint` 블록을
직접 넣어야 한다. 그 지점까지가 캐시된다.

    [ {text: 팩트카드 블록}, {cachePoint}, {text: 이 턴 판정 요청} ]

J1은 턴마다 호출되고 팩트카드 블록은 턴 전체가 공유하므로 여기서 가장 크게 절약된다.
실제로 읽혔는지는 `LLMResponse.cached_tokens`(= cacheReadInputTokens)로 확인한다.

JSON 출력 — 프리필은 쓸 수 없다
------------------------------
Converse API에는 `response_mime_type` 이 없고, assistant 턴을 `{` 로 미리 채우는
수법은 **현행 Claude 모델에서 400을 낸다** (프리필 제거). 그래서 지시로 요구하고,
받은 뒤 `parse_json()` 으로 건져 pydantic 계약으로 검증한다. 어차피 계약이 최종
관문이므로, 형식이 어긋나면 그 자리에서 드러난다.

이 경로는 **대안**이다. 1st-party API(`anthropic_api.py`)가 캐싱·기능 반영·자격증명
모두 단순하므로 심판 기본값은 그쪽이고, 여기는 AWS를 써야 할 때 쓴다.
"""

from __future__ import annotations

import json
import os

from .base import LLMRequest, LLMResponse, ProviderError

#: 다시 걸어볼 가치가 있는 예외. 쿼터·혼잡·일시적 서버 오류.
RETRYABLE_ERRORS = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "ServiceQuotaExceededException",
    "ModelTimeoutException",
    "ModelNotReadyException",
    "InternalServerException",
}

#: JSON 응답을 요구하는 지시. 프리필이 거부되므로 이것이 최선이다.
JSON_INSTRUCTION = "반드시 JSON 객체 하나만 출력하십시오. 설명·머리말·코드펜스를 붙이지 마십시오."


class BedrockProvider:
    """model 이름(modelId)은 config에서 온다. 여기에 박지 않는다."""

    name = "bedrock"

    def __init__(
        self,
        model: str = "",
        *,
        region: str | None = None,
        region_env: str = "AWS_REGION",
        enable_cache: bool = True,
        send_temperature: bool = False,
    ) -> None:
        if not model:
            raise ValueError(
                "bedrock provider에 model이 없습니다. "
                "presets/default.yaml 의 models 에 `bedrock:<modelId>` 로 적으십시오."
            )
        self.model = model
        self._region = region
        self._region_env = region_env
        self._enable_cache = enable_cache
        self._send_temperature = send_temperature
        self._client = None

    def _ensure_client(self):
        """boto3 import를 호출 시점까지 늦춘다. 결정론 단계는 이것 없이 돌아야 한다."""
        if self._client is not None:
            return self._client

        try:
            import boto3
        except ImportError as e:  # pragma: no cover - 설치 환경 의존
            raise ProviderError(
                self.name,
                "boto3 가 설치되지 않았습니다. `pip install 'ax-podcast[providers]'`",
                retryable=False,
            ) from e

        region = self._region or os.getenv(self._region_env) or os.getenv("AWS_DEFAULT_REGION")
        if not region:
            raise ProviderError(
                self.name,
                f"리전을 알 수 없습니다. {self._region_env} 를 설정하거나 "
                "config에 region 을 적으십시오.",
                retryable=False,
            )
        # 자격증명은 boto3 기본 체인(환경변수·프로필·인스턴스 역할)에서 온다.
        # 코드가 키를 읽지 않으므로 레포에 들어갈 경로가 없다.
        self._client = boto3.client("bedrock-runtime", region_name=region)
        return self._client

    def complete(self, req: LLMRequest) -> LLMResponse:
        client = self._ensure_client()

        content: list[dict] = []
        if req.cache_prefix:
            content.append({"text": req.cache_prefix})
            if self._enable_cache:
                # 여기까지가 캐시된다. 턴마다 바뀌는 부분은 이 뒤에 온다.
                content.append({"cachePoint": {"type": "default"}})
        if req.prompt:
            content.append({"text": req.prompt})
        if not content:
            raise ProviderError(self.name, "빈 프롬프트", retryable=False)

        messages: list[dict] = [{"role": "user", "content": content}]

        kwargs: dict = {
            "modelId": self.model,
            "messages": messages,
            "inferenceConfig": {"maxTokens": req.max_tokens},
        }
        # 현행 Claude 모델은 샘플링 파라미터를 받으면 400이다. 구형으로 내려갈 때만 켠다.
        if self._send_temperature:
            kwargs["inferenceConfig"]["temperature"] = req.temperature

        system = req.system
        if req.json_mode:
            system = f"{system}\n\n{JSON_INSTRUCTION}" if system else JSON_INSTRUCTION
        if system:
            kwargs["system"] = [{"text": system}]
        if req.stop:
            kwargs["inferenceConfig"]["stopSequences"] = list(req.stop)

        try:
            response = client.converse(**kwargs)
        except Exception as e:
            raise ProviderError(self.name, str(e), retryable=_is_retryable(e)) from e

        text = _extract_text(response)
        if not text.strip():
            raise ProviderError(self.name, "응답이 비어 있습니다", retryable=True)

        usage = response.get("usage") or {}
        return LLMResponse(
            text=text.strip(),
            model=self.model,
            input_tokens=usage.get("inputTokens"),
            output_tokens=usage.get("outputTokens"),
            cached_tokens=usage.get("cacheReadInputTokens"),
            raw=response,
        )


def _extract_text(response: dict) -> str:
    """Converse 응답에서 텍스트 블록만 모은다."""
    blocks = (response.get("output") or {}).get("message", {}).get("content") or []
    return "".join(b["text"] for b in blocks if "text" in b)


def _is_retryable(exc: Exception) -> bool:
    """botocore 예외의 에러 코드로 판단한다. 모르면 재시도 쪽으로 기운다."""
    code = (getattr(exc, "response", None) or {}).get("Error", {}).get("Code")
    if code:
        return code in RETRYABLE_ERRORS
    return True


def parse_json(text: str) -> dict:
    """심판 응답을 dict로. 설명이 섞여 와도 첫 JSON 객체만 떼어낸다.

    프리필로 `{` 를 강제해도 모델이 뒤에 말을 덧붙이는 경우가 있다.
    판정 결과를 버리기 전에 한 번 더 건져본다.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        raise ValueError(f"JSON을 찾을 수 없습니다: {text[:200]!r}")
    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError(f"JSON이 닫히지 않았습니다: {text[:200]!r}")
