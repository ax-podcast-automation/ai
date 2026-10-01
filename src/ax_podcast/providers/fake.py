"""네트워크 없이 도는 provider.

왜 필요한가
-----------
파이프라인 배선(단계 순서·아티팩트 경로·재시도 루프)과 모델 품질은 다른 문제다.
배선을 확인하려고 API 키와 과금이 필요하면 그 테스트는 CI에서 돌지 않고,
결국 아무도 돌리지 않는다.

그래서 고정 응답을 돌려주는 provider를 둔다. 캘리브레이션 숫자는 여기서 나오지
않지만 **배관이 끊긴 자리는 즉시 드러난다.**

    models:
      p1: {provider: fake, model: fake-p1, response: '{"cards": []}'}

`calls`에 요청이 쌓이므로 "P3에 원문을 주지 않았는가" 같은 닫힌 세계 조건을
테스트에서 직접 확인할 수 있다. 실제 provider로는 확인할 수 없는 것이다.
"""

from __future__ import annotations

from .base import LLMRequest, LLMResponse, ProviderError

#: 응답을 지정하지 않았을 때 돌려주는 값. JSON을 기대하는 단계가 많아 빈 객체로 둔다.
DEFAULT_RESPONSE = "{}"


class FakeProvider:
    """고정 응답. 호출 기록을 남긴다.

    응답을 주는 방법이 셋이고, 위에서부터 먼저 맞는 것을 쓴다.

        match      프롬프트에 포함된 문자열 → 응답.  단계별로 다른 답이 필요할 때
        responses  순서대로 하나씩. 재시도 루프 테스트에 쓴다 (1차 실패 → 2차 통과)
        response   언제나 같은 값
    """

    name = "fake"

    def __init__(
        self,
        model: str = "fake",
        *,
        response: str = DEFAULT_RESPONSE,
        responses: list[str] | None = None,
        match: dict[str, str] | None = None,
        fail_times: int = 0,
    ) -> None:
        self.model = model
        self._response = response
        self._queue = list(responses or [])
        self._match = dict(match or {})
        self._fail_times = fail_times
        #: 받은 요청 전부. 닫힌 세계 조건 검증용.
        self.calls: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> LLMResponse:
        self.calls.append(req)

        # 재시도 정책을 테스트하려면 실패를 만들 수 있어야 한다.
        if self._fail_times > 0:
            self._fail_times -= 1
            raise ProviderError(self.name, "의도된 실패", retryable=True)

        text = self._pick(req)
        prompt_len = len(req.prompt) + len(req.cache_prefix or "")
        return LLMResponse(
            text=text,
            model=self.model,
            # 토큰 수는 실제 값이 아니다. 비용 집계 배선이 도는지만 본다.
            input_tokens=prompt_len // 4,
            output_tokens=len(text) // 4,
            cached_tokens=len(req.cache_prefix or "") // 4 or None,
        )

    def _pick(self, req: LLMRequest) -> str:
        haystack = (req.cache_prefix or "") + req.prompt
        for needle, response in self._match.items():
            if needle in haystack:
                return response
        if self._queue:
            return self._queue.pop(0)
        return self._response
