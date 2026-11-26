"""P3 / P4 — 대본. 아나운서 1인 낭독.

꼭지(Segment) = 기사 한 건 = NEWS 문단 1~3개. 첫 문단이 리드다.
기사 사이 전환 멘트와 오프닝·클로징은 P4 가 config 의 고정 문구로 넣는다.

검증 소관은 문단(Turn)마다 `origin` / `verified_by` 로 갈린다.

    origin   verified_by
    P3       J1      LLM 원고. J1 이 문단 단위로 판정했다 (L0~L2)
    P0       code    원문 발췌. 원문 부분문자열 대조를 코드가 통과시켰다 (L3)
    template code    고정 문구

2인 대담 계약(BridgeParts, 질문–답변 쌍)은 태그 `dialogue-v1` 에 있다.
설계: docs/pipeline/monologue_and_coverage.md §2-3.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .common import Level, Origin, Speaker, TurnRole, VerifiedBy


class Turn(BaseModel):
    """낭독 단위 하나 — 기사 문단, 전환 멘트, 오프닝, 클로징."""

    turn_uid: str = Field(
        description="A01.P01 (기사 문단) / X.TR.A01 (전환) / X.OPEN.1 / X.CLOSE.1 — 영구 불변. "
        "문단 재작성(L1)은 이 id 로 문단을 맞춘다. 위치로 맞추지 않는다"
    )
    article_ref: str | None = None
    speaker: Speaker = "ANNOUNCER"
    role: TurnRole
    origin: Origin
    verified_by: VerifiedBy = None

    text: str

    fact_ids: list[str] = Field(
        default_factory=list, description="이 문단이 근거로 삼은 팩트카드 (P3)"
    )
    source_unit_ids: list[str] = Field(
        default_factory=list,
        description="이 문단이 그대로 옮긴 원문 문장 (P0, L3 발췌). 원문 대조를 다시 돌릴 수 있다",
    )


class Segment(BaseModel):
    """꼭지 하나 = 기사 한 건에 대응하는 문단 묶음."""

    segment_id: str = Field(description="S01")
    article_ref: str
    order: int
    topic_label: str = Field(description="꼭지 이름. 기사 제목의 단어만 쓴다")
    topic_label_origin: str = "llm_shortened"
    level: Level = Field(
        default="L0",
        description="폴백 사다리의 어느 단계에서 나왔는가. L0 초안 · L1 문단 재작성 · "
        "L2 문장 삭제 · L3 원문 발췌",
    )
    turns: list[Turn] = Field(default_factory=list)

    @property
    def paragraphs(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "NEWS"]


class EpisodeScript(BaseModel):
    """P4 출력 = P5 입력."""

    episode_id: str
    run_id: str
    program_name: str = "둥실둥실"
    opening: list[Turn] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    closing: list[Turn] = Field(default_factory=list)

    def all_turns(self) -> list[Turn]:
        out = list(self.opening)
        for seg in self.segments:
            out.extend(seg.turns)
        out.extend(self.closing)
        return out

    def unverified(self) -> list[Turn]:
        """아무도 통과시키지 않은 턴. 조립이 끝난 대본에는 없어야 한다."""
        return [t for t in self.all_turns() if t.verified_by is None]
