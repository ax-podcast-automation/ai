"""길이 예산 — 낭독 길이를 팩트카드 밀도에서 유도한다.

설계 의도
---------
목표 길이를 위에서 주면, 팩트가 부족한 기사에서 LLM이 그 길이를 채우려고
없는 내용을 지어낸다. J1이 그걸 잡지만, 잡을수록 폴백이 늘어난다.
그래서 길이는 목표가 아니라 **결과값**으로 둔다.

두 제약이 걸린다. 방향이 비대칭이다.

    팩트 밀도     → 문단 수의 **상한**.  넘으면 지어낸다 (FABRICATION, J1이 잡음)
    에피소드 예산 → 그 안에서 더 **축소**.  줄이면 누락일 뿐이다 (P2c가 recall로 잡음)

위로 늘리는 건 위험하고 아래로 줄이는 건 안전하다. 그래서 둘 중 작은 쪽을 쓴다.
기사를 버리지는 않는다 — 5건이면 기사당 1문단으로 줄 뿐이다 (설계안 §2-5).

상수의 출처
-----------
- 방송국 요구 2~3분, 기사 2~4건 → TARGET_SECONDS (150, 210)
- CHARS_PER_SEC : 운영 대본 실측 5.92 자/초(공백 제외). 참조 낭독 5.73, 데모 TTS
  5.65~6.44 자/초 안이라 유지한다
- 문단·오프닝·클로징 길이 : VOU 수기 데모 (2026-11-24) 실측. 문단 6개 중앙값 211자에서
  앞에 붙은 전환 멘트 10자를 뺀 값이 PARAGRAPH_CHARS 다. 오프닝·클로징은 config 의
  실제 문구 길이로 덮어쓴다 (`template_chars`)
"""

from __future__ import annotations

from dataclasses import dataclass

# 공백 제외 글자 수를 초로 환산하는 계수.
CHARS_PER_SEC = 5.92

# 공백 포함 → 공백 제외 환산 비율 (한국어 방송 대본 기준 근사).
NON_SPACE_RATIO = 0.85

# 낭독 단위 길이, 공백 포함.
PARAGRAPH_CHARS = 200
TRANSITION_CHARS = 10  # "다음 소식입니다."
OPENING_CHARS = 105
CLOSING_CHARS = 91
TEMPLATE_CHARS = OPENING_CHARS + CLOSING_CHARS

# 기사당 문단 수의 허용 범위.
MIN_PARAGRAPHS, MAX_PARAGRAPHS = 1, 3

# 팩트카드 몇 장이 문단 하나를 지탱하는가. 실측 후 조정.
FACTS_PER_PARAGRAPH = 2.0

# 에피소드 목표 시간(초). 하드 게이트가 아니라 리포트 기준이다.
TARGET_SECONDS = (150, 210)  # 2분 30초 ~ 3분 30초


def paragraphs_for_facts(n_facts: int) -> int:
    """팩트카드 수에서 그 기사의 문단 수를 정한다."""
    if n_facts <= 0:
        return MIN_PARAGRAPHS
    raw = round(n_facts / FACTS_PER_PARAGRAPH)
    return max(MIN_PARAGRAPHS, min(MAX_PARAGRAPHS, raw))


def segment_chars(paragraphs: int, *, with_transition: bool = True) -> int:
    """꼭지 하나의 예상 글자 수(공백 포함). 전환 멘트 + 문단."""
    return (TRANSITION_CHARS if with_transition else 0) + PARAGRAPH_CHARS * max(1, paragraphs)


def seconds_for_chars(chars_with_space: int) -> float:
    return chars_with_space * NON_SPACE_RATIO / CHARS_PER_SEC


def chars_for_seconds(seconds: float) -> int:
    return round(seconds * CHARS_PER_SEC / NON_SPACE_RATIO)


def max_paragraphs_for_episode(n_articles: int, *, template_chars: int = TEMPLATE_CHARS) -> int:
    """에피소드 상한 시간이 허용하는 기사당 문단 수.

    자료가 많을수록 기사당 분량이 줄어든다. 줄이는 건 누락이라 안전하다.

        1~2건 → 3문단   3건 → 2문단   4건 이상 → 1문단
    """
    if n_articles <= 0:
        return MAX_PARAGRAPHS
    per_segment = (chars_for_seconds(TARGET_SECONDS[1]) - template_chars) / n_articles
    for p in range(MAX_PARAGRAPHS, MIN_PARAGRAPHS, -1):
        if segment_chars(p, with_transition=n_articles > 1) <= per_segment:
            return p
    return MIN_PARAGRAPHS


def chars_for_segment(paragraphs: int) -> int:
    """L3 원문 발췌의 글자 예산. 전환 멘트는 P4 가 붙이므로 빼고 잰다."""
    return PARAGRAPH_CHARS * max(1, paragraphs)


@dataclass(frozen=True)
class SegmentPlan:
    article_ref: str
    fact_count: int
    paragraphs: int
    chars: int
    #: 팩트는 더 허용했는데 에피소드 예산이 줄인 경우. 내용 누락이 생긴다.
    capped_from: int | None = None

    @property
    def seconds(self) -> float:
        return seconds_for_chars(self.chars)


@dataclass(frozen=True)
class EpisodePlan:
    segments: list[SegmentPlan]
    template_chars: int = TEMPLATE_CHARS

    @property
    def chars(self) -> int:
        return self.template_chars + sum(s.chars for s in self.segments)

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


def plan_episode(
    fact_counts: list[tuple[str, int]], *, template_chars: int = TEMPLATE_CHARS
) -> EpisodePlan:
    """기사별 팩트카드 수에서 에피소드 전체 계획을 만든다.

    Args:
        fact_counts: [(article_ref, 팩트카드 수)] — 사용자가 정한 순서대로.
    """
    n = len(fact_counts)
    ceiling = max_paragraphs_for_episode(n, template_chars=template_chars)
    segments = []
    for ref, facts in fact_counts:
        wanted = paragraphs_for_facts(facts)
        paragraphs = min(wanted, ceiling)
        segments.append(
            SegmentPlan(
                article_ref=ref,
                fact_count=facts,
                paragraphs=paragraphs,
                chars=segment_chars(paragraphs, with_transition=n > 1),
                capped_from=wanted if paragraphs < wanted else None,
            )
        )
    return EpisodePlan(segments=segments, template_chars=template_chars)


def estimate_before_p1(n_sources: int, *, template_chars: int = TEMPLATE_CHARS) -> tuple[float, float]:
    """P1 전에 UI가 보여줄 대략적인 길이 범위(초).

    팩트카드가 아직 없으므로 기사당 1문단 ~ 예산 상한을 가정한다.
    """
    n = max(1, n_sources)
    ceiling = max_paragraphs_for_episode(n, template_chars=template_chars)
    with_transition = n > 1
    lo = template_chars + segment_chars(MIN_PARAGRAPHS, with_transition=with_transition) * n
    hi = template_chars + segment_chars(ceiling, with_transition=with_transition) * n
    return seconds_for_chars(lo), seconds_for_chars(hi)
