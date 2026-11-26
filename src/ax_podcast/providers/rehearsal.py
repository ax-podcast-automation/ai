"""리허설 provider — 모델 없이 파이프라인을 끝까지 돌린다.

`fake` 와 다르다. `fake` 는 고정 응답을 돌려주므로 단계 하나의 배선을 테스트하는 데
쓰고, 여기는 **에피소드 하나가 끝까지 나오게** 한다. 그래서 프롬프트에서 입력을 읽어
구조상 유효한 답을 만든다.

왜 필요한가
-----------
키가 없는 상태에서도 확인해야 하는 것이 있다.

  - 단계 사이 계약이 실제로 맞물리는가 (배선)
  - P5a 가 숫자·단위를 맞게 읽는가 → **소리로 들어볼 대본이 나온다**
  - 아티팩트가 제대로 떨어지는가

마지막 둘은 고정 응답으로는 확인할 수 없다. 특히 음성 테스트는 읽을 문장이 있어야
가능하고, 그 문장이 실기사에서 나와야 숫자 읽기를 검증할 수 있다.

**품질을 판단하는 데 쓰지 말 것.** 여기서 나오는 대본은 카드 문장을 기계적으로
이어 붙인 것이고, 캘리브레이션 숫자는 실제 모델에서만 나온다.
"""

from __future__ import annotations

import json
import re

from .base import LLMRequest, LLMResponse

#: 프롬프트를 보고 어느 단계인지 알아낸다. 각 프롬프트의 첫 문장에 있는 표현이다.
MARKERS = (
    ("p1", "팩트카드를 만듭니다"),
    ("p2b", "진행 순서를 설계합니다"),
    ("p3_mono_fix", "지적된 문단을 고칩니다"),
    ("p3_mono", "낭독 원고를 씁니다"),
    ("j1", "검증 대상"),
    ("p5b", "소리 나는 대로"),
)

UNIT_LINE = re.compile(r"^\[([A-Z]\d{2,}\.U\d{3,})\]\s*(.+)$", re.MULTILINE)
CARD_HEAD = re.compile(r"^\[([A-Z]\d{2,}\.F\d{2,})\]\s*\((FACT|OPINION)\)(.*)$", re.MULTILINE)
PAIR_COUNT = re.compile(r"정확히\s*(\d+)개를 만드십시오")
#: P3 진행 계획의 한 문단: `A01.P01 (리드)` 다음 줄 `  전할 카드: …`
PLAN_PARAGRAPH = re.compile(r"^([A-Z]\d{2,}\.P\d{2,})[^\n]*\n\s+전할 카드:\s*(.+)$", re.MULTILINE)
#: 문단 재작성 프롬프트의 고칠 문단: `[고칠 문단 A01.P02] 카드: …`
FIX_TARGET = re.compile(r"^\[고칠 문단 ([A-Z]\d{2,}\.P\d{2,})\]\s*카드:\s*(.*)$", re.MULTILINE)
TITLE = re.compile(r"^제목:\s*(.+)$", re.MULTILINE)

#: 카드를 몇 장까지 만들 것인가. 실제 P1은 기사 길이에 따라 더 만든다.
MAX_CARDS = 8


class RehearsalProvider:
    """프롬프트에서 입력을 읽어 구조상 유효한 답을 만든다."""

    name = "rehearsal"

    def __init__(self, model: str = "rehearsal") -> None:
        self.model = model
        self.calls: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> LLMResponse:
        self.calls.append(req)
        whole = f"{req.cache_prefix or ''}\n{req.prompt}"
        stage = next((name for name, marker in MARKERS if marker in whole), "unknown")
        text = getattr(self, f"_{stage}", self._unknown)(whole)
        return LLMResponse(
            text=text,
            model=f"{self.model}-{stage}",
            input_tokens=len(whole) // 4,
            output_tokens=len(text) // 4,
            cached_tokens=len(req.cache_prefix or "") // 4 or None,
        )

    # ── 단계별 합성 ───────────────────────────────────────────────────

    def _p1(self, prompt: str) -> str:
        """문장 목록을 카드로. 실제 P1이 하는 일의 가장 단순한 형태다."""
        units = UNIT_LINE.findall(prompt)
        cards = [
            {
                "type": "FACT",
                "text": text.strip(),
                "speaker": None,
                "quote": None,
                "source_unit_ids": [unit_id],
                "absolute_dates": [],
            }
            for unit_id, text in units[:MAX_CARDS]
        ]
        return _json({"cards": cards})

    def _p2b(self, prompt: str) -> str:
        """카드를 순서대로 문단에 나눈다. 앞 문단부터 채운다 — 첫 문단이 리드다."""
        fact_ids = [m[0] for m in CARD_HEAD.findall(prompt)]
        count = int(match[1]) if (match := PAIR_COUNT.search(prompt)) else 2
        count = max(1, min(count, len(fact_ids) or 1))
        size, extra = divmod(len(fact_ids), count)
        paragraphs, start = [], 0
        for index in range(count):
            end = start + size + (1 if index < extra else 0)
            paragraphs.append(
                {"paragraph_id": f"P{index + 1:02d}", "fact_ids": fact_ids[start:end], "focus": ""}
            )
            start = end
        return _json({"topic_label": _label_from_title(prompt), "paragraphs": paragraphs})

    def _p3_mono(self, prompt: str) -> str:
        """계획의 카드 문장을 그대로 이어 붙여 문단을 만든다.

        방송체 변환을 하지 않는다 — 리허설이 할 수 있는 일이 아니고, 그걸 하는 척하면
        P3 품질을 평가했다고 착각하게 된다. 숫자·단위는 원문 그대로 남으므로
        P5a 검증에는 오히려 이쪽이 낫다.
        """
        texts = _card_texts(prompt)
        paragraphs = []
        for pid, ids_line in PLAN_PARAGRAPH.findall(prompt):
            ids = _ids_in(ids_line)
            body = " ".join(texts.get(fid, "") for fid in ids).strip()
            paragraphs.append({"id": pid, "text": body, "fact_ids": ids})
        return _json({"paragraphs": paragraphs})

    def _p3_mono_fix(self, prompt: str) -> str:
        """지적된 문단을 카드 문장으로 다시 만든다. 리허설에서는 초안과 같은 방식이다."""
        texts = _card_texts(prompt)
        paragraphs = []
        for pid, ids_line in FIX_TARGET.findall(prompt):
            ids = _ids_in(ids_line)
            body = " ".join(texts.get(fid, "") for fid in ids).strip()
            paragraphs.append({"id": pid, "text": body, "fact_ids": ids})
        return _json({"paragraphs": paragraphs})

    def _j1(self, prompt: str) -> str:
        _ = prompt
        return _json(
            {
                "answers": [
                    {"question_id": qid, "verdict": "PASS", "explanation": "리허설 — 판정 없음"}
                    for qid in ("Q1", "Q2", "Q3")
                ]
            }
        )

    def _p5b(self, prompt: str) -> str:
        """구두점을 건드리지 않는다. 바꾸지 않는 것이 기본값이다."""
        body = prompt.split("═══")
        return body[-2].strip() if len(body) >= 2 else prompt

    def _unknown(self, prompt: str) -> str:
        _ = prompt
        return "{}"


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _card_texts(prompt: str) -> dict[str, str]:
    """`[A01.F01] (FACT)` 다음 줄의 본문을 카드별로 모은다."""
    texts: dict[str, str] = {}
    current: str | None = None
    for line in prompt.splitlines():
        if match := CARD_HEAD.match(line):
            current = match.group(1)
            texts[current] = ""
        elif current and line.strip() and not line.startswith(("  인용", "  날짜", "[")):
            if not texts[current]:
                texts[current] = line.strip()
        elif not line.strip():
            current = None
    return {k: v for k, v in texts.items() if v}


def _ids_in(line: str) -> list[str]:
    return re.findall(r"[A-Z]\d{2,}\.F\d{2,}", line)


def _label_from_title(prompt: str) -> str:
    """제목 앞 두 어절. 제목 단어만 쓰므로 코드 검증을 통과한다."""
    match = TITLE.search(prompt)
    if not match:
        return ""
    words = re.sub(r"[\"'“”‘’·,]", "", match.group(1)).split()
    return " ".join(words[:2])
