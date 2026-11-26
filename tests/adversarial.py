"""테스트 전용 적대적 provider — 불변식 테스트가 사다리의 모든 칸을 밟게 한다.

고정 응답(FakeProvider)으로는 "항상 위반"을 만들 수 없다. J1 후처리가 span 을
발화와 대조해서, 발화에 없는 span 은 REJECTED 로 바꾸고 실패로 세지 않기 때문이다
(`j1_factuality.verify_span`). 그래서 여기 provider 들은 **프롬프트에서 발화를 읽어**
그 안의 글자를 span 으로 낸다.

패키지에 넣지 않는다 — 제품 코드가 이것을 import 할 이유가 없다.
"""

from __future__ import annotations

import json
import re

from ax_podcast.providers.base import LLMRequest, LLMResponse
from ax_podcast.providers.rehearsal import RehearsalProvider
from ax_podcast.stages.fallback import sentences

#: j1_turn.txt 의 `발화:` 블록과 turn_uid 줄.
UTTERANCE = re.compile(r"발화:\n(.*?)\n\n═", re.DOTALL)
TURN_UID = re.compile(r"^turn_uid:\s*(\S+)", re.MULTILINE)

#: 카드에 없는 문장. MarkerWriter 가 넣고 MarkerJudge 가 잡는다.
MARKER = "이 문장은 어느 카드에도 없습니다."


def _answers(*answers: dict) -> str:
    return json.dumps({"answers": list(answers)}, ensure_ascii=False)


def _pass(qid: str) -> dict:
    return {"question_id": qid, "verdict": "PASS", "explanation": "통과"}


class _Judge:
    name = "adversarial"

    def __init__(self, model: str) -> None:
        self.model = model
        self.calls: list[LLMRequest] = []
        #: 판정한 문단 id, 호출 순서대로. "바뀐 문단만 재판정"을 확인한다.
        self.judged: list[str] = []

    def complete(self, req: LLMRequest) -> LLMResponse:
        self.calls.append(req)
        uid = m.group(1) if (m := TURN_UID.search(req.prompt)) else ""
        self.judged.append(uid)
        text = m.group(1).strip() if (m := UTTERANCE.search(req.prompt)) else ""
        return LLMResponse(text=self.verdict(text), model=self.model)

    def verdict(self, text: str) -> str:  # pragma: no cover - 하위 클래스가 정한다
        raise NotImplementedError


class AlwaysObjectingJudge(_Judge):
    """모든 문단의 첫 문장을 Q1 위반으로 짚는다. span 이 발화 안에 있으므로 기각되지 않는다."""

    def __init__(self) -> None:
        super().__init__("always-objects")

    def verdict(self, text: str) -> str:
        span = (sentences(text) or [text])[0]
        return _answers(
            {"question_id": "Q1", "verdict": "VIOLATION", "span": span, "explanation": "근거 없음"},
            _pass("Q2"),
            _pass("Q3"),
        )


class AlwaysAbstainingJudge(_Judge):
    """세 문항 모두 판단 보류. 재샘플해도 보류 — 보수적으로 FAIL 이 된다."""

    def __init__(self) -> None:
        super().__init__("always-abstains")

    def verdict(self, text: str) -> str:
        _ = text
        return _answers(
            *({"question_id": q, "verdict": "ABSTAIN", "explanation": "모름"} for q in ("Q1", "Q2", "Q3"))
        )


class MarkerJudge(_Judge):
    """MARKER 문장이 있을 때만 그 문장을 짚는다. 사다리의 각 칸에서 정확히 멈추는지 본다."""

    def __init__(self) -> None:
        super().__init__("marker")

    def verdict(self, text: str) -> str:
        if MARKER not in text:
            return _answers(_pass("Q1"), _pass("Q2"), _pass("Q3"))
        return _answers(
            {"question_id": "Q1", "verdict": "VIOLATION", "span": MARKER, "explanation": "근거 없음"},
            _pass("Q2"),
            _pass("Q3"),
        )


class _Writer(RehearsalProvider):
    """리허설 응답의 문단을 고쳐 돌려준다."""

    name = "adversarial-writer"

    def complete(self, req: LLMRequest) -> LLMResponse:
        response = super().complete(req)
        if not response.model.endswith(("p3_mono", "p3_mono_fix")):
            return response
        payload = json.loads(response.text)
        fix = response.model.endswith("p3_mono_fix")
        for index, item in enumerate(payload.get("paragraphs", [])):
            item["text"] = self.alter(item["text"], index=index, fix=fix)
        return LLMResponse(text=json.dumps(payload, ensure_ascii=False), model=response.model)

    def alter(self, text: str, *, index: int, fix: bool) -> str:  # pragma: no cover
        raise NotImplementedError


class HanjaWriter(_Writer):
    """모든 문장에 한자를 심는다. 코드 게이트가 매번 잡고, L2 는 모든 문장을 지워야 한다."""

    def __init__(self) -> None:
        super().__init__("hanja")

    def alter(self, text: str, *, index: int, fix: bool) -> str:
        return " ".join(f"漢{s}" for s in sentences(text))


class MarkerWriter(_Writer):
    """첫 문단 끝에 MARKER 를 붙인다. `stubborn` 이면 고쳐 쓸 때도 붙인다."""

    def __init__(self, *, stubborn: bool) -> None:
        super().__init__("marker-stubborn" if stubborn else "marker-fixable")
        self.stubborn = stubborn

    def alter(self, text: str, *, index: int, fix: bool) -> str:
        if index == 0 and (not fix or self.stubborn):
            return f"{text} {MARKER}"
        return text
