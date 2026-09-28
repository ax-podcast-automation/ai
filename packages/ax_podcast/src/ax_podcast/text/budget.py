"""길이 예산 — 대본 길이를 팩트카드 밀도에서 유도한다.

설계 의도
---------
목표 길이를 위에서 주면, 팩트가 부족한 기사에서 LLM이 그 길이를 채우려고
없는 내용을 지어낸다. J1이 그걸 잡지만, 잡을수록 재작성 루프가 돌고
파이프라인이 멈춘다. 그래서 길이는 목표가 아니라 **결과값**으로 둔다.

두 제약이 걸린다. 방향이 비대칭이다.

    팩트 밀도  → 쌍 수의 **상한**.  넘으면 지어낸다 (FABRICATION, J1이 잡음)
    에피소드 예산 → 그 안에서 더 **축소**.  줄이면 누락일 뿐이다 (P2c가 recall로 잡음)

위로 늘리는 건 위험하고 아래로 줄이는 건 안전하다. 그래서 둘 중 작은 쪽을 쓴다.

"생성을 제약해서 검증 부담을 없앤다"의 길이 버전이다.
인용문 원문 복사 강제, P4b에 본문 미제공, topic_label 제목 단어 제한과 같은 계열.

상수의 출처
-----------
- CHARS_PER_SEC : 운영 대본 9/11판 실측 6,175자(공백 제외) / 1,043초 (j2_integration.md 6장)
- 턴 길이       : 마이 모닝 브리핑 5편 측정 P50 (requirements_from_reference.md 0장)
  이 값들은 레퍼런스 실측이지 우리 실측이 아니다. 에피소드 5편 나오면 재측정할 것.
"""

from __future__ import annotations

from dataclasses import dataclass

# 공백 제외 글자 수를 초로 환산하는 계수.
CHARS_PER_SEC = 5.92

# 공백 포함 → 공백 제외 환산 비율 (한국어 방송 대본 기준 근사).
NON_SPACE_RATIO = 0.85

# 레퍼런스 턴 길이 P50, 공백 포함.
TURN_CHARS = {
    "OPENING": 50,
    "LEAD_Q": 195,
    "BRIDGE_Q": 177,
    "FOLLOWUP_Q": 46,
    "ANSWER": 201,
    "CLOSING": 34,
}

# 오프닝 2턴 + 클로징 3턴.
TEMPLATE_CHARS = TURN_CHARS["OPENING"] * 2 + TURN_CHARS["CLOSING"] * 3

# 꼭지당 Q&A 쌍 수의 허용 범위.
MIN_PAIRS, MAX_PAIRS = 2, 4

# 팩트카드 몇 장이 Q&A 한 쌍을 지탱하는가.
# 레퍼런스 답변당 숫자 4.1개를 팩트 2장 정도로 보고 잡은 값. 실측 후 조정.
FACTS_PER_PAIR = 2.0

# 에피소드 목표 시간(초). 하드 게이트가 아니라 리포트 기준이다.
TARGET_SECONDS = (420, 600)  # 7 ~ 10분


def pairs_for_facts(n_facts: int) -> int:
    """팩트카드 수에서 그 꼭지의 Q&A 쌍 수를 정한다."""
    if n_facts <= 0:
        return MIN_PAIRS
    raw = round(n_facts / FACTS_PER_PAIR)
    return max(MIN_PAIRS, min(MAX_PAIRS, raw))


def segment_chars(pairs: int, *, is_lead: bool = False) -> int:
    """꼭지 하나의 예상 글자 수(공백 포함).

    구조: 도입질문 + 답변 + (후속질문 + 답변) x (쌍수 - 1)
    """
    pairs = max(1, pairs)
    intro = TURN_CHARS["LEAD_Q"] if is_lead else TURN_CHARS["BRIDGE_Q"]
    total = intro + TURN_CHARS["ANSWER"]
    total += (TURN_CHARS["FOLLOWUP_Q"] + TURN_CHARS["ANSWER"]) * (pairs - 1)
    return total


def seconds_for_chars(chars_with_space: int) -> float:
    return chars_with_space * NON_SPACE_RATIO / CHARS_PER_SEC


def chars_for_seconds(seconds: float) -> int:
    return round(seconds * CHARS_PER_SEC / NON_SPACE_RATIO)


def max_pairs_for_episode(n_articles: int) -> int:
    """에피소드 상한 시간이 허용하는 꼭지당 쌍 수.

    자료가 많을수록 기사당 분량이 줄어든다. 줄이는 건 누락이라 안전하다.

        3건 → 4쌍   4건 → 3쌍   5~6건 → 2쌍
    """
    if n_articles <= 0:
        return MAX_PAIRS
    per_segment = (chars_for_seconds(TARGET_SECONDS[1]) - TEMPLATE_CHARS) / n_articles
    for p in range(MAX_PAIRS, MIN_PAIRS, -1):
        if segment_chars(p) <= per_segment:
            return p
    return MIN_PAIRS


@dataclass(frozen=True)
class SegmentPlan:
    article_ref: str
    fact_count: int
    pairs: int
    is_lead: bool
    chars: int
    #: 팩트는 더 허용했는데 에피소드 예산이 줄인 경우. 내용 누락이 생긴다.
    capped_from: int | None = None

    @property
    def seconds(self) -> float:
        return seconds_for_chars(self.chars)


@dataclass(frozen=True)
class EpisodePlan:
    segments: list[SegmentPlan]

    @property
    def chars(self) -> int:
        return TEMPLATE_CHARS + sum(s.chars for s in self.segments)

    @property
    def seconds(self) -> float:
        return seconds_for_chars(self.chars)

    @property
    def in_target(self) -> bool:
        lo, hi = TARGET_SECONDS
        return lo <= self.seconds <= hi

    def human_duration(self) -> str:
        total = round(self.seconds)
        return f"{total // 60}분 {total % 60}초"

    @property
    def capped(self) -> list[SegmentPlan]:
        return [s for s in self.segments if s.capped_from]

    def advice(self) -> str | None:
        """사용자에게 보여줄 한 줄. 막지는 않는다."""
        lo, hi = TARGET_SECONDS
        if self.seconds < lo:
            return "자료가 담은 내용이 적어 예상보다 짧습니다. 자료를 더 추가하면 길어집니다."
        if self.seconds > hi:
            return "예상 길이가 깁니다. 자료 수를 줄이면 짧아집니다."
        if self.capped:
            n = len(self.capped)
            return f"자료가 많아 기사 {n}건은 내용을 줄여 다룹니다. 자료를 줄이면 각 기사를 더 자세히 다룹니다."
        return None


def plan_episode(fact_counts: list[tuple[str, int]]) -> EpisodePlan:
    """기사별 팩트카드 수에서 에피소드 전체 계획을 만든다.

    Args:
        fact_counts: [(article_ref, 팩트카드 수)] — 사용자가 정한 순서대로.
    """
    ceiling = max_pairs_for_episode(len(fact_counts))
    segments = []
    for i, (ref, n) in enumerate(fact_counts):
        wanted = pairs_for_facts(n)
        pairs = min(wanted, ceiling)
        is_lead = i == 0
        segments.append(
            SegmentPlan(
                article_ref=ref,
                fact_count=n,
                pairs=pairs,
                is_lead=is_lead,
                chars=segment_chars(pairs, is_lead=is_lead),
                capped_from=wanted if pairs < wanted else None,
            )
        )
    return EpisodePlan(segments=segments)


def estimate_before_p1(n_sources: int) -> tuple[float, float]:
    """P1 전에 UI가 보여줄 대략적인 길이 범위(초).

    팩트카드가 아직 없으므로 쌍 수 2~3을 가정한다.
    업로드 화면에서 "예상 6~9분" 같은 표시에 쓴다.
    """
    lo = TEMPLATE_CHARS + segment_chars(MIN_PAIRS, is_lead=True) + segment_chars(
        MIN_PAIRS
    ) * max(0, n_sources - 1)
    hi = TEMPLATE_CHARS + segment_chars(3, is_lead=True) + segment_chars(3) * max(
        0, n_sources - 1
    )
    return seconds_for_chars(lo), seconds_for_chars(hi)
