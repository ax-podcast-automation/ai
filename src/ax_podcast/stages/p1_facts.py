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

from pydantic import ValidationError

from .. import prompts
from ..config import SalienceConfig
from ..contracts import Article, FactCard, FactSet
from ..providers import LLMProvider, LLMRequest
from ..salience import SalienceReport, SalienceScorer, apply_salience
from ..text import names
from ..text.autofix import QUOTE_STYLE, normalize_quote_style  # noqa: F401
from ..text.dates import broadcast_form
from ..text.jsonish import parse_object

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
    #: 계약을 통과하지 못해 버린 카드. (본문 일부, 이유)
    #: 조용히 버리면 그 사실이 방송에서 사라진 것을 아무도 모른다.
    invalid_cards: list[tuple[str, str]] = field(default_factory=list)
    #: 날짜가 아니라서 absolute_dates 에서 뺀 값. (본문 일부, 값) — 카드는 살린다.
    dropped_dates: list[tuple[str, str]] = field(default_factory=list)
    #: 기사 시점의 예정·계획인데 방송일에는 이미 지난 카드. 뺐다. (본문 일부, 날짜)
    stale_future: list[tuple[str, str]] = field(default_factory=list)
    #: 어느 모델·어느 프롬프트 버전의 출력인가. 캘리브레이션 라벨이 여기 묶인다.
    model: str | None = None
    prompt_digest: str | None = None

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


def _date_numbers(dates: list[date]) -> set[str]:
    """절대 날짜가 카드 text에 정당하게 넣을 수 있는 숫자 토큰.

    좁게 잡는다 — 그 날짜의 연·월·일뿐이다. 넓히면 숫자 검사가 무력해진다.
    """
    out: set[str] = set()
    for d in dates:
        out.update({str(d.year), str(d.month), str(d.day), f"{d.month:02d}", f"{d.day:02d}"})
    return out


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
        # 숫자 — 카드는 원문에서 뽑은 것이라 표현 자유도가 없다.
        #
        # 단, 날짜 절대화가 넣은 숫자는 빼야 한다. `지난 8월 21일` → `2026년 8월 21일`
        # 에서 연도는 원문 본문에 없다(CMS 헤더에 있고 P0이 떼어낸다). 이걸 빼지 않으면
        # 절대화한 카드마다 오탐이 하나씩 붙어 이 검사가 쓸 수 없게 된다.
        # 날짜가 말이 되는지는 implausible_dates 가 따로 본다.
        extra = numbers_in(card.text) - body_numbers - _date_numbers(card.absolute_dates)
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


#: 기사 시점에 앞으로의 일을 말하는 서술. `열린 경기`(과거 관형형)는 걸리지 않는다.
FUTURE_TENSE = re.compile(
    r"예정|계획|방침|앞두|펼친다|펼칠|열린다|열릴|치른다|치를|진행한다|진행될|개최한다|개최될"
)


#: 카드 문장 속 정확한 날짜와 연도. P1 은 날짜를 `2026년 11월 7일` 로 쓴다.
_TEXT_FULL_DATE = re.compile(r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일")
_TEXT_YEAR = re.compile(r"(\d{4})년")


def drop_stale_future(facts: FactSet, broadcast: date) -> tuple[FactSet, list[tuple[str, str]]]:
    """기사 시점의 예정·계획인데 그 날짜가 방송일보다 앞서면 카드를 뺀다.

    실측(농구 플레이오프, 기사 11/4 · 방송 11/26): "다가오는 7일 성균관대를 상대로 펼칠
    결승 진출전" 이 대본에서 "지난 7일 … 펼칩니다" 가 됐다. 날짜는 방송일 기준으로 맞게
    바뀌었지만 일은 이미 일어났고, 결과를 우리는 모른다. 카드에 적힌 대로라 J1 도 못 잡는다.

    근거는 **카드 문장 속 날짜**다. 날짜 칸은 보조 정보라 발표일 같은 다른 날짜가 섞인다.
    문장에 정확한 날짜가 있고 전부 방송일 이전이며, 방송일 이후를 가리키는 연도가 없을
    때만 뺀다 ("10월 29일 발표 … 2027년 도입 예정" 은 남는다).
    """
    keep, dropped = [], []
    for card in facts.cards:
        if not FUTURE_TENSE.search(card.text):
            keep.append(card)
            continue
        days = []
        for m in _TEXT_FULL_DATE.finditer(card.text):
            try:
                days.append(date(int(m[1]), int(m[2]), int(m[3])))
            except ValueError:
                continue
        years = [int(y) for y in _TEXT_YEAR.findall(card.text)]
        if days and max(days) < broadcast and max(years) <= broadcast.year:
            dropped.append((card.text[:60], max(days).isoformat()))
            continue
        keep.append(card)
    return FactSet(article_ref=facts.article_ref, cards=keep), dropped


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


def numbered_sentences(article: Article) -> str:
    """프롬프트에 넣을 문장 목록. 모델이 쓸 수 있는 id를 여기서 정한다.

        [A01.U003] 1972년 도입 이후 …

    id를 보여주지 않으면 source_unit_ids 를 지어내고, 그러면 검토 화면이 근거를
    되짚어 올라갈 종점을 잃는다.
    """
    return "\n".join(f"[{u.unit_id}] {u.text}" for u in article.units)


def _normalize_unit_ids(raw: object, article_ref: str, known: set[str]) -> list[str]:
    """`U003` 처럼 접두를 뺀 id를 받아준다. 실재하지 않는 id는 그대로 둔다.

    고쳐서 맞추지 않는다 — verify()가 dangling_units 로 잡아 리포트에 남겨야 한다.
    """
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        uid = item.strip()
        if uid and not uid.startswith(f"{article_ref}.") and uid.upper().startswith("U"):
            uid = f"{article_ref}.{uid.upper()}"
        if uid and uid not in out:
            out.append(uid)
    _ = known
    return out


def _clean_speaker(raw: object) -> str | None:
    """괄호 안 학과·학번을 뗀다. TTS가 학번을 `이천이십`으로 읽으면 방송이 망가진다.

    프롬프트가 이미 요구하지만, 지켜졌는지를 코드가 다시 확인한다 —
    결정론으로 할 수 있는 일을 모델의 성실성에 맡기지 않는다.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    return names.strip_affiliation_paren(raw.strip()) or None


#: 방송 표기는 작은따옴표로 통일한다 (R-FACT-03). 카드 text 가 기사의 큰따옴표를
#: 그대로 들고 오면 하류의 결정론 검사가 카드 때문에 걸린다 — 공급자가 금지된 것을
#: 공급하는 셈이다. 여기서 한 번 치우면 그 계열이 전부 사라진다.
#: 표는 `text/autofix.py` 에 하나만 둔다 — P3 대본 자동 수정과 같은 기준이어야 한다.


def _clean_quote(raw: object) -> str | None:
    """감싼 따옴표를 뗀다. quote에는 알맹이만 넣는다 (docs/README.md 5번).

    따옴표 종류는 표기 문제이지 인용 변형이 아니므로, 대조는 알맹이끼리 한다.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw.strip().strip("\"'“”‘’").strip() or None


def _reason(exc: Exception) -> str:
    """사람이 읽을 탈락 이유. pydantic 기본 문자열은 문서 URL로 끝나 쓸모가 없다."""
    if isinstance(exc, ValidationError):
        errors = exc.errors()
        if errors:
            msg = str(errors[0].get("msg", "")).removeprefix("Value error, ")
            return msg or str(exc).splitlines()[0]
    return str(exc).splitlines()[0]


#: absolute_dates 가 받는 형태. 연도만(`2027`)·학기(`2027년 1학기`)는 날짜가 아니다.
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _clean_dates(raw: dict, report: ExtractionReport) -> list[date]:
    """날짜가 아닌 값은 날짜 칸에서만 뺀다. 카드는 살린다.

    실측(그로우쿠, 2026-11-26): 모델이 "2027년 1학기부터 도입" 카드의 absolute_dates 에
    연도·학기를 넣었고, 계약 검사가 **카드 전체**를 버려 기사의 핵심 사실이 대본에서
    사라졌다. 날짜 칸은 상대 날짜 계산용 보조 정보이고, 사실은 text 에 있다.
    """
    values = raw.get("absolute_dates") or []
    if not isinstance(values, list):
        values = [values]
    out: list[date] = []
    for value in values:
        text = str(value).strip()
        if isinstance(value, str) and ISO_DATE.match(text):
            try:
                out.append(date.fromisoformat(text))
                continue
            except ValueError:
                pass
        report.dropped_dates.append((str(raw.get("text", ""))[:60], text))
    return out


def build_cards(
    payload: dict, article: Article, report: ExtractionReport
) -> list[FactCard]:
    """모델 응답을 계약으로 바꾼다. 통과하지 못한 카드는 버리지 않고 적는다.

    **식별자는 코드가 만든다.** 모델이 fact_id를 중복으로 내거나 비워도 뒤 단계가
    깨지지 않아야 한다 — P2·P3·J1이 전부 이 id로 카드를 가리킨다.
    """
    raw_cards = payload.get("cards")
    if not isinstance(raw_cards, list):
        raise ValueError(f"응답에 cards 배열이 없습니다: {sorted(payload)}")

    known = {u.unit_id for u in article.units}
    cards: list[FactCard] = []
    for raw in raw_cards:
        if not isinstance(raw, dict):
            report.invalid_cards.append(("?", f"카드가 객체가 아닙니다: {raw!r:.80}"))
            continue
        fact_id = f"{article.article_ref}.F{len(cards) + 1:02d}"
        try:
            cards.append(
                FactCard(
                    fact_id=fact_id,
                    article_ref=article.article_ref,
                    type=raw.get("type", "FACT"),
                    text=normalize_quote_style(str(raw.get("text", "")).strip()),
                    speaker=_clean_speaker(raw.get("speaker")),
                    quote=_clean_quote(raw.get("quote")),
                    source_unit_ids=_normalize_unit_ids(
                        raw.get("source_unit_ids"), article.article_ref, known
                    ),
                    absolute_dates=_clean_dates(raw, report),
                )
            )
        except (ValidationError, ValueError) as e:
            # 계약을 통과하지 못한 카드. 조용히 버리면 그 사실이 방송에서 사라진 것을
            # 아무도 모른다. 원문 일부와 함께 적어둔다.
            snippet = str(raw.get("text", ""))[:60]
            report.invalid_cards.append((snippet, _reason(e)))
    return cards


def extract(
    article: Article,
    broadcast_date: date,
    provider: LLMProvider,
    *,
    prompt_name: str = "p1_extract",
) -> tuple[FactSet, ExtractionReport]:
    """P1b — 팩트카드 추출. 기사 전체를 한 번에 본다(맥락이 필요하다).

    프리픽스 캐싱을 쓰지 않는다. 기사마다 한 번 호출하므로 공유되는 앞부분이
    지시문뿐이고, 에피소드 4건이면 아껴지는 토큰이 미미하다. 캐싱이 값을 하는 곳은
    턴마다 호출되며 같은 팩트카드를 보는 J1이다.

    Returns:
        (FactSet, ExtractionReport). 리포트는 막지 않고 기록한다 — P1에는 Judge가
        없으므로 이것이 유일한 관측 지점이다.
    """
    published = article.published_at or broadcast_date
    prompt = prompts.render(
        prompt_name,
        title=article.title,
        published_at=published.isoformat(),
        year=published.year,
        article_ref=article.article_ref,
        numbered_sentences=numbered_sentences(article),
    )

    response = provider.complete(
        LLMRequest(prompt=prompt, json_mode=True, temperature=0.0, max_tokens=8192)
    )

    report = ExtractionReport(article_ref=article.article_ref)
    cards = build_cards(parse_object(response.text), article, report)
    facts = FactSet(article_ref=article.article_ref, cards=cards)

    # 기자의 전망 문장은 카드로 만들지 않는다. 무엇을 뺐는지 남긴다.
    report.skipped_outlook = [u.text for u in article.units if is_outlook_sentence(u.text)]

    # 결정론 후처리. 여기가 P1의 유일한 관측 지점이다.
    merged = verify(article, facts, broadcast_date)
    # 기사 시점의 예정인데 방송일에 이미 지난 것은 뺀다 — "지난 7일 … 펼칩니다".
    facts, merged.stale_future = drop_stale_future(facts, broadcast_date)

    # 검증은 기사 기준 절대 날짜로 끝냈다. 이제 방송에서 말할 형태로 바꾼다 — P3 와 J1 이
    # 같은 카드를 보므로 판정 근거가 어긋나지 않는다 (`지난 4일`, `내년 1학기`).
    facts = FactSet(
        article_ref=facts.article_ref,
        cards=[
            c.model_copy(update={"text": broadcast_form(c.text, broadcast_date)})
            for c in facts.cards
        ],
    )
    merged.invalid_cards = report.invalid_cards
    merged.dropped_dates = report.dropped_dates
    merged.skipped_outlook = report.skipped_outlook
    merged.model = response.model
    merged.prompt_digest = prompts.digest(prompt_name)
    return facts, merged
