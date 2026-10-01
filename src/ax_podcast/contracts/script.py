"""P3 / P4 — 대본.

핵심 설계 두 가지.

1. BRIDGE_Q는 턴 하나이되 parts가 넷이고, part마다 생성 주체가 다르다.
     recap / bridge     → P4b 가 만들고 J2 가 검증  (직전 턴 + 다음 기사 이름만 봄)
     headline / question → P3  가 만들고 J1 이 검증  (그 기사 팩트카드를 봄)
   레퍼런스의 턴 구조(청취자가 듣는 4파트 흐름)와
   p4_merge.md 3장의 검증 소관 분리를 동시에 지키기 위한 구조다.

2. `text`는 LLM이 아니라 코드가 parts를 이어 붙여 만든다.
   구조 검증과 최종 문장이 어긋날 여지를 없앤다.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from .common import BridgeRelation, Origin, Speaker, TurnRole, VerifiedBy


class Part(BaseModel):
    """턴을 구성하는 조각 하나. 생성 주체와 검증 주체를 각자 갖는다."""

    text: str
    origin: Origin
    verified_by: VerifiedBy = None
    fact_ids: list[str] = Field(default_factory=list)


class BridgeParts(BaseModel):
    """LEAD_Q / BRIDGE_Q 의 내부 구조.

    LEAD_Q(첫 꼭지)는 이전 꼭지가 없으므로 recap/bridge가 None이다.
    """

    recap: Part | None = Field(
        default=None,
        description="직전 꼭지 마무리 한 문장. 직전 기자 답변에 실제 나온 내용만 허용",
    )
    bridge: Part | None = Field(
        default=None, description="전환 문장. 두 꼭지 사이 인과관계를 주장하지 않는다"
    )
    relation: BridgeRelation | None = None
    headline: Part = Field(description="새 꼭지 헤드라인. fact_ids 필수")
    question: Part = Field(description="첫 질문")

    @model_validator(mode="after")
    def _check(self) -> BridgeParts:
        if not self.headline.fact_ids:
            raise ValueError("headline은 근거 fact_ids를 가져야 한다")
        return self


class Turn(BaseModel):
    turn_uid: str = Field(
        description="A01.T001 / X.BR.A01-A03 / X.OPEN.1 — 영구 불변. "
        "재생성해도 바뀌지 않아야 재시도 이력과 사람 라벨이 어긋나지 않는다"
    )
    article_ref: str | None = None
    speaker: Speaker
    role: TurnRole
    origin: Origin
    verified_by: VerifiedBy = None

    text: str = Field(description="parts가 있으면 코드가 조합한 결과")
    parts: BridgeParts | None = None

    fact_ids: list[str] = Field(
        default_factory=list, description="ANSWER가 근거로 삼은 카드"
    )
    premise_fact_ids: list[str] = Field(
        default_factory=list, description="질문 턴이 전제로 말해버린 사실"
    )
    asks_about: list[str] = Field(
        default_factory=list, description="이 질문이 실제로 묻는 사실"
    )

    render_group: str | None = Field(
        default=None,
        description="같은 화자가 연속하는 턴을 TTS에서 이어 붙이기 위한 묶음. "
        "턴 자체는 쪼개진 채로 둔다 (브릿지만 재생성할 수 있어야 하므로)",
    )

    def leaks_answer(self) -> bool:
        """ANSWER_LEAK — 질문이 자기가 묻는 바로 그 사실을 이미 말했는가.

        앵커가 사실을 말하는 것 자체는 위반이 아니다 (레퍼런스 질문의 26%가 숫자를 담는다).
        전제로 깐 사실과 묻는 사실이 겹칠 때만 위반이다. 코드로 판정된다.
        """
        return bool(set(self.premise_fact_ids) & set(self.asks_about))


class Segment(BaseModel):
    """꼭지 하나 = 기사 한 건에 대응하는 턴 묶음."""

    segment_id: str = Field(description="S01")
    article_ref: str
    order: int
    topic_label: str = Field(description="P4b가 다음 기사를 부를 이름. 제목 단어만 사용")
    topic_label_origin: str = "llm_shortened"
    turns: list[Turn] = Field(default_factory=list)

    @property
    def qa_pairs(self) -> int:
        return sum(1 for t in self.turns if t.role == "ANSWER")


class EpisodeScript(BaseModel):
    """P4c 출력 = J2 입력 = P5 입력."""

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
        """J2가 하드 게이트를 걸어야 하는 턴 — 아직 아무도 안 본 문장."""
        return [t for t in self.all_turns() if t.verified_by is None]
