"""P1 — 사실 추출.

    Article(정제된 본문 + 문장)  →  FactCard[]

P1a [BERT]  문장별 salience 점수      기존 학습 모델. P2 선택의 입력이다
P1b [LLM]   팩트카드 추출             FACT/OPINION + quote + 날짜 절대화

P1a를 P1b 앞에 두어 문장을 걸러내지 않는다. 걸러낸 문장의 사실은 카드가 없어
대본에 쓸 수 없게 되고(닫힌 세계), P2c 커버리지 검증도 없어진 카드는 모른다.
salience는 P2 선택의 점수로만 쓴다.

────────────────────────────────────────────────────────────────
여기가 파이프라인에서 가장 위험한 자리다
────────────────────────────────────────────────────────────────
모든 사실성이 팩트카드를 기준으로 판정되는데, **팩트카드 자체를 검증하는
Judge가 없다.** P1이 원문을 잘못 읽으면 J1은 통과시킨다 — 대본이 카드와
일치하기 때문이다. 닫힌 세계 원칙의 구조적 대가다.

완전히 메울 수는 없지만 상당히 좁힐 수 있다. **P1 출력은 원문에서 뽑은 것이라
표현 자유도가 없으므로 문자열 대조가 작동한다.**

    숫자        카드의 숫자가 원문 숫자 집합의 부분집합인가       ← 강력하다
    인용        quote가 원문에 실제로 있는가 (따옴표 종류 무시)
    근거        source_unit_ids가 실재하는 문장인가
    발화자      speaker의 이름이 원문에 등장하는가
    날짜        absolute_dates가 발행일 기준으로 타당한가

J1이 대본 단계에서 숫자 코드 대조를 포기한 이유는 방송 표현 자유도 때문이었다
(`3,247억 원` → `약 3,200억 원`은 정상). P1에는 그 자유도가 없다.
같은 "코드 대조"인데 한쪽은 되고 한쪽은 안 되는 이유가 여기서도 같다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from ..config import SalienceConfig
from ..contracts import Article, FactCard, FactSet
from ..salience import SalienceReport, SalienceScorer, apply_salience
from ..text import names

#: 카드와 원문을 대조할 때 쓰는 숫자 토큰. `20.7` `3,247` `85` `2026`
NUMBER = re.compile(r"\d[\d,.]*\d|\d")

#: 따옴표 종류. 원문은 스마트/직선을 섞어 쓰므로 대조 전에 지운다.
QUOTE_MARKS = re.compile(r"[\"'“”‘’]")

#: 기사 마지막 전망 문단. 기자의 평가이므로 카드로 만들지 않는다.
#: `…이어질 수 있을지 주목됩니다` / `…관심이 모아진다`
OUTLOOK_TAIL = re.compile(
    r"(?:주목된다|주목됩니다|관심이\s*모아진다|기대된다|기대됩니다|"
    r"지켜볼\s*일이다|귀추가\s*주목)"
)


def normalize_for_match(text: str) -> str:
    """대조용 정규화. 따옴표 종류와 공백 차이를 지운다.

    따옴표가 스마트냐 직선이냐는 표기 문제이지 인용 변형이 아니다.
    """
    return re.sub(r"\s+", "", QUOTE_MARKS.sub("", text))


def numbers_in(text: str) -> set[str]:
    """숫자 토큰 집합. 자리구분 쉼표는 지우고 비교한다."""
    return {n.replace(",", "") for n in NUMBER.findall(text)}


@dataclass
class ExtractionReport:
    """P1 후처리 결과. 통과 여부가 아니라 무엇이 걸렸는지를 담는다.

    P1에는 Judge가 없으므로 이 리포트가 유일한 관측 지점이다.
    조용히 버리거나 고치지 않고 전부 남긴다.
    """

    article_ref: str
    #: 원문에 없는 숫자를 담은 카드. P1이 숫자를 지어냈거나 바꿨다.
    fabricated_numbers: list[tuple[str, set[str]]] = field(default_factory=list)
    #: 원문에 없는 인용문. 가장 위험한 유형이다.
    fabricated_quotes: list[str] = field(default_factory=list)
    #: 실재하지 않는 문장을 근거로 댄 카드.
    dangling_units: list[tuple[str, list[str]]] = field(default_factory=list)
    #: 원문에 이름이 없는 발화자.
    unknown_speakers: list[tuple[str, str]] = field(default_factory=list)
    #: 발행일보다 미래인 날짜 등 말이 안 되는 날짜.
    implausible_dates: list[tuple[str, date]] = field(default_factory=list)
    #: 기사가 풀어주지 않은 약어. 방송에서 청취자가 모른다.
    unresolved_abbreviations: list[str] = field(default_factory=list)
    #: 전망 문단이라 카드로 만들지 않은 문장.
    skipped_outlook: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not (
            self.fabricated_numbers
            or self.fabricated_quotes
            or self.dangling_units
            or self.unknown_speakers
            or self.implausible_dates
        )

    def summary(self) -> str:
        bits = []
        if self.fabricated_numbers:
            bits.append(f"원문에 없는 숫자 {len(self.fabricated_numbers)}건")
        if self.fabricated_quotes:
            bits.append(f"원문에 없는 인용 {len(self.fabricated_quotes)}건")
        if self.dangling_units:
            bits.append(f"근거 문장 없음 {len(self.dangling_units)}건")
        if self.unknown_speakers:
            bits.append(f"미상 발화자 {len(self.unknown_speakers)}건")
        if self.implausible_dates:
            bits.append(f"이상한 날짜 {len(self.implausible_dates)}건")
        return " · ".join(bits) or "이상 없음"


def verify(article: Article, facts: FactSet, broadcast_date: date) -> ExtractionReport:
    """LLM이 뽑은 카드를 원문과 결정론적으로 대조한다.

    막지 않고 기록한다. P1을 멈추면 파이프라인이 안 돌고, 통과시키면 구멍이
    남는다. 지금은 관측이 먼저다 — 실측 후에 게이트 승격을 결정한다.
    """
    report = ExtractionReport(article_ref=article.article_ref)

    body_norm = normalize_for_match(article.body)
    body_numbers = numbers_in(article.body)
    unit_ids = {u.unit_id for u in article.units}
    published = article.published_at or broadcast_date

    for card in facts.cards:
        # 숫자 — 카드는 원문에서 뽑은 것이라 표현 자유도가 없다
        extra = numbers_in(card.text) - body_numbers
        if extra:
            report.fabricated_numbers.append((card.fact_id, extra))

        # 인용 — 따옴표 종류 차이는 변형이 아니다
        if card.quote and normalize_for_match(card.quote) not in body_norm:
            report.fabricated_quotes.append(card.fact_id)

        # 근거 문장
        if missing := [u for u in card.source_unit_ids if u not in unit_ids]:
            report.dangling_units.append((card.fact_id, missing))

        # 발화자 — 이름 두 글자가 원문에 있는지만 본다
        if card.speaker:
            person = names.broadcast_name(card.speaker)
            if person and person.name not in article.body:
                report.unknown_speakers.append((card.fact_id, card.speaker))

        # 날짜 — 발행일보다 한참 미래면 잘못 읽은 것이다
        for d in card.absolute_dates:
            if d > published and (d - published).days > 365:
                report.implausible_dates.append((card.fact_id, d))

    abbrev = names.abbreviations(article.body)
    report.unresolved_abbreviations = names.unresolved_abbreviations(
        " ".join(c.speaker or "" for c in facts.cards), abbrev
    )
    return report


def is_outlook_sentence(text: str) -> bool:
    """기자의 전망·평가 문장인가.

    기사 마지막의 `…이어질 수 있을지 주목됩니다` 류다. 카드로 만들면
    J1 Q2(SCOPE_VIOLATION)와 계속 싸우게 된다. 방송 클로징은 이미 템플릿이라
    빼도 잃는 것이 없다.
    """
    return bool(OUTLOOK_TAIL.search(text))


def score_salience(
    article: Article,
    config: SalienceConfig | None = None,
    *,
    scorer: SalienceScorer | None = None,
) -> tuple[Article, SalienceReport]:
    """P1a — 문장별 중요도. 직접 학습한 모델(klue/bert-base + 문장간 transformer).

    점수를 매기기만 하고 문장을 버리지 않는다. 버리면 그 사실이 영원히 사라진다.

    체크포인트(477MB)·transformers·토크나이저 중 하나라도 없으면 **건너뛰고
    리포트에 남긴다.** 멈추면 사실성 검증까지 같이 멈추는데, 그게 이 파이프라인의
    본체다. 조용한 품질 저하를 막아야 하는 측정에서는 `salience.required: true`.

    Args:
        scorer: 미리 만들어 둔 채점기. 에피소드 안의 기사마다 체크포인트를
            다시 올리면 기사 수만큼 477MB를 읽는다.
    """
    config = config or SalienceConfig()
    report = SalienceReport(article_ref=article.article_ref)

    if not article.units:
        report.skipped_reason = "문장이 없습니다 (P0 split_units 확인)"
        return article, report

    if scorer is None:
        if not config.checkpoint:
            report.skipped_reason = (
                "체크포인트 경로가 없습니다 (salience.checkpoint 또는 AX_SALIENCE_CHECKPOINT)"
            )
        elif not config.checkpoint.exists():
            report.skipped_reason = f"체크포인트가 없습니다: {config.checkpoint}"
        if report.skipped_reason:
            return _skipped(article, report, config)
        scorer = SalienceScorer(
            config.checkpoint,  # type: ignore[arg-type]
            encoder=config.encoder,
            max_token_length=config.max_token_length,
            max_sentences=config.max_sentences,
            device=config.device,
        )

    try:
        scores = scorer.score([u.text for u in article.units])
    except ImportError as e:
        # transformers 미설치. 설치 환경 문제이고 기사 내용과 무관하다.
        report.skipped_reason = f"의존성이 없습니다: {e}"
        return _skipped(article, report, config)
    except (OSError, RuntimeError) as e:
        # 토크나이저 다운로드 실패, 체크포인트 불일치, 메모리 부족 등.
        report.skipped_reason = f"채점 실패: {e}"
        return _skipped(article, report, config)

    report.scored = len(scores)
    report.chunks = max(1, -(-len(scores) // scorer.max_sentences))
    report.device = scorer.device
    return apply_salience(article, scores), report


def _skipped(
    article: Article, report: SalienceReport, config: SalienceConfig
) -> tuple[Article, SalienceReport]:
    """건너뛴 경우. required면 여기서 멈춘다."""
    if config.required:
        raise RuntimeError(
            f"{article.article_ref}: P1a 가 필요한데 돌지 못했습니다 — {report.skipped_reason}"
        )
    return article, report


def extract(article: Article, broadcast_date: date) -> tuple[FactSet, ExtractionReport]:
    """P1b — 팩트카드 추출. 기사 전체를 한 번에 본다(맥락이 필요하다)."""
    raise NotImplementedError("P1b — provider 배관 후 착수")
