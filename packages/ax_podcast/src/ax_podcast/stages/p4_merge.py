"""P4 — 병합 · 브릿지 · 조립.

  P4a [코드]  병합 · ID 네임스페이스 · origin 태그 · topic_label 확정
  P4b [LLM]   브릿지 x (N-1)   ← 이 단계에서 LLM은 여기 하나뿐
  P4c [코드]  고정 문구 삽입 · 순서 계산 · 구조 검사 · text 조합

P4a/P4c는 P3 텍스트를 한 글자도 건드리지 않으며, 그것을 코드로 증명한다.
바뀌면 J1 통과 사실이 무효가 된다.
"""

from __future__ import annotations

from datetime import date

from ..contracts import Article, BridgeParts, EpisodeScript, Segment, Turn
from ..text.dates import format_broadcast_date

# 샘플 대본 2건에서 날짜 외 전부 일치함을 확인한 고정 문구.
# LLM으로 생성할 이유가 없다.
OPEN_ANCHOR = "가장 빠르고 정확한 오늘의 소식, {program}. {date}입니다."
OPEN_REPORTER = "네, 오늘도 중요한 소식들이 기다리고 있습니다. 바로 시작하겠습니다."
LEAD_FIRST = "네, 그럼 첫 번째 소식입니다."
LEAD_LAST = "이제 오늘 준비한 마지막 소식이네요."
CLOSE_ANCHOR_1 = "오늘 준비한 소식은 여기까지입니다. 수고하셨습니다."
CLOSE_REPORTER = "네, 고생하셨습니다. 청취해 주신 여러분, 감사합니다."
CLOSE_ANCHOR_2 = "저희는 다음 시간에 다시 찾아뵙겠습니다. 지금까지 {program}이었습니다."


def opening_turns(program: str, broadcast: date) -> list[Turn]:
    """오프닝 2턴. 날짜는 코드가 만든다 (LLM 생성 금지)."""
    return [
        Turn(
            turn_uid="X.OPEN.1",
            speaker="ANCHOR",
            role="OPENING",
            origin="template",
            verified_by="code",
            text=OPEN_ANCHOR.format(
                program=program, date=format_broadcast_date(broadcast)
            ),
        ),
        Turn(
            turn_uid="X.OPEN.2",
            speaker="REPORTER",
            role="OPENING",
            origin="template",
            verified_by="code",
            text=OPEN_REPORTER,
        ),
    ]


def closing_turns(program: str) -> list[Turn]:
    specs = [
        ("X.CLOSE.1", "ANCHOR", CLOSE_ANCHOR_1),
        ("X.CLOSE.2", "REPORTER", CLOSE_REPORTER),
        ("X.CLOSE.3", "ANCHOR", CLOSE_ANCHOR_2.format(program=program)),
    ]
    return [
        Turn(
            turn_uid=uid,
            speaker=spk,  # type: ignore[arg-type]
            role="CLOSING",
            origin="template",
            verified_by="code",
            text=txt,
        )
        for uid, spk, txt in specs
    ]


def bridge_uid(from_ref: str, to_ref: str) -> str:
    """브릿지 ID는 기사쌍으로 키잉한다.

    기사 순서가 바뀌면 ID가 자동으로 달라지므로,
    잘못된 캐시 재사용이 구조적으로 발생하지 않는다.
    """
    return f"X.BR.{from_ref}-{to_ref}"


def compose_bridge_text(parts: BridgeParts) -> str:
    """parts를 코드가 이어 붙인다.

    LLM이 최종 문자열을 만들면 구조 검증과 실제 문장이 어긋날 수 있다.
    """
    chunks = [p.text.strip() for p in (parts.recap, parts.bridge) if p]
    chunks += [parts.headline.text.strip(), parts.question.text.strip()]
    return " ".join(c for c in chunks if c)


def merge(articles: list[Article], segments: list[Segment]) -> EpisodeScript:
    """P4a — 병합 · 태그 · 메타데이터."""
    raise NotImplementedError("P4a")


def make_bridge(prev_last_answer: str, next_topic_label: str) -> BridgeParts:
    """P4b — recap / bridge 파트만 만든다.

    다음 기사 본문을 주지 않는다. 보면 요약하려 들고, 요약하면 근거 없는 진술이
    나온다. 프롬프트로 타이르는 것보다 입력에서 자르는 편이 확실하다.

    headline / question은 P3가 만든 것을 P4c가 여기에 끼워 넣는다.
    """
    raise NotImplementedError("P4b")


def assemble(script: EpisodeScript, program: str, broadcast: date) -> EpisodeScript:
    """P4c — 고정 문구 삽입 · 순서 계산 · 구조 검사."""
    raise NotImplementedError("P4c")
