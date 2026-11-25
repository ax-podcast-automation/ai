"""P1b — 팩트카드 추출.

**P1에는 Judge가 없다.** 여기서 원문을 잘못 읽으면 J1은 통과시킨다 — 대본이
카드와 일치하기 때문이다. 닫힌 세계 원칙의 구조적 대가다.

그래서 이 테스트의 주제는 "모델이 좋은 카드를 뽑았는가"가 아니라
**"모델이 틀렸을 때 그 사실이 리포트에 남는가"** 다. 실기사를 재료로 쓰고,
모델 응답은 fake provider 로 고정해 틀린 카드를 일부러 섞는다.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from ax_podcast.contracts import FactSet
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.stages.p0_ingest import ingest, parse
from ax_podcast.stages.p1_facts import (
    build_cards,
    extract,
    numbered_sentences,
    verify,
)

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
BROADCAST = date(2026, 9, 29)


def article_of(stem: str = "vou_01_교육교부금"):
    parsed = parse((FIXTURES / f"{stem}.txt").read_text(encoding="utf-8"))
    art, _ = ingest(
        parsed, article_ref="A01", source_id="S01", order=1, broadcast_date=BROADCAST
    )
    return art


def run_extract(cards: list[dict], stem: str = "vou_01_교육교부금"):
    article = article_of(stem)
    provider = FakeProvider(
        model="fake-p1", response=json.dumps({"cards": cards}, ensure_ascii=False)
    )
    facts, report = extract(article, BROADCAST, provider)
    return article, facts, report, provider


# ── 프롬프트 — 모델이 쓸 수 있는 id를 보여준다 ───────────────────────


def test_prompt_shows_unit_ids():
    """id를 보여주지 않으면 source_unit_ids 를 지어내고, 근거 종점이 사라진다."""
    article = article_of()
    listing = numbered_sentences(article)
    assert listing.startswith("[A01.U001] ")
    assert f"[{article.units[5].unit_id}] " in listing
    assert listing.count("\n") == len(article.units) - 1


def test_prompt_carries_article_and_publish_date():
    _, _, _, provider = run_extract([])
    prompt = provider.calls[0].prompt
    assert "[A01.U006]" in prompt
    assert "55년 만에 바뀌는 교육교부금" in prompt
    # 발행일이 없는 보도자료형이라 방송일이 기준점으로 들어가야 한다.
    assert BROADCAST.isoformat() in prompt
    assert provider.calls[0].json_mode


def test_prompt_has_no_unfilled_placeholders():
    """`{title}` 이 그대로 모델에게 가면 출력은 그럴듯하고 근거는 비어 있다."""
    _, _, _, provider = run_extract([])
    prompt = provider.calls[0].prompt
    for placeholder in ("{title}", "{published_at}", "{numbered_sentences}", "{article_ref}"):
        assert placeholder not in prompt


def test_no_cache_prefix_for_a_once_per_article_call():
    """기사마다 한 번 호출한다. 캐싱이 값을 하는 곳은 턴마다 호출되는 J1이다."""
    _, _, _, provider = run_extract([])
    assert provider.calls[0].cache_prefix is None


# ── 식별자는 코드가 만든다 ───────────────────────────────────────────


def test_fact_ids_are_assigned_by_code():
    """모델이 중복 id를 내거나 비워도 뒤 단계가 깨지지 않아야 한다.

    P2·P3·J1이 전부 이 id로 카드를 가리킨다.
    """
    _, facts, _, _ = run_extract(
        [
            {"type": "FACT", "text": "첫째입니다.", "fact_id": "A01.F99"},
            {"type": "FACT", "text": "둘째입니다.", "fact_id": "A01.F99"},
            {"type": "FACT", "text": "셋째입니다."},
        ]
    )
    assert [c.fact_id for c in facts.cards] == ["A01.F01", "A01.F02", "A01.F03"]
    assert facts.by_id("A01.F02").text == "둘째입니다."


def test_bare_unit_ids_are_accepted():
    """`U003` 처럼 접두를 뺀 id를 받아준다. 형식 차이로 근거를 버리지 않는다."""
    _, facts, report, _ = run_extract(
        [{"type": "FACT", "text": "폐지됩니다.", "source_unit_ids": ["U001", "A01.U002"]}]
    )
    assert facts.cards[0].source_unit_ids == ["A01.U001", "A01.U002"]
    assert report.dangling_units == []


def test_unknown_unit_ids_are_not_silently_fixed():
    """고쳐서 맞추면 근거가 없다는 사실이 사라진다. 리포트에 남아야 한다."""
    _, _, report, _ = run_extract(
        [{"type": "FACT", "text": "폐지됩니다.", "source_unit_ids": ["A01.U999"]}]
    )
    assert report.dangling_units == [("A01.F01", ["A01.U999"])]


# ── 결정론 정리 — 모델의 성실성에 맡기지 않는다 ──────────────────────


def test_speaker_paren_is_stripped():
    """TTS가 학번을 `이천이십`으로 읽으면 방송이 망가진다."""
    _, facts, _, _ = run_extract(
        [
            {
                "type": "OPINION",
                "text": "자부심을 느꼈다는 소감입니다.",
                "speaker": "김태욱(응용영어통번역학 2020) 고운위 위원장",
            }
        ]
    )
    assert facts.cards[0].speaker == "김태욱 고운위 위원장"


def test_quote_marks_are_stripped_to_the_kernel():
    """따옴표 종류는 표기 문제다. 대조는 알맹이끼리 한다 (docs/README.md 5번)."""
    _, facts, report, _ = run_extract(
        [
            {
                "type": "OPINION",
                "text": "재정 투자가 필요하다는 의견입니다.",
                "speaker": "황인성 한국사립대학총장협의회 사무총장",
                "quote": "“대학이 AI를 비롯한 첨단산업 인재를 양성하기 위해서는 "
                "정부의 직접적인 재정 투자가 필요하다”",
            }
        ]
    )
    assert facts.cards[0].quote.startswith("대학이 AI를")
    assert not facts.cards[0].quote.endswith("”")
    # 알맹이가 원문과 맞으므로 지어낸 인용으로 잡히지 않아야 한다.
    assert report.fabricated_quotes == []


# ── 틀렸을 때 — 막지 않고 기록한다 ───────────────────────────────────


def test_invalid_card_is_recorded_with_a_readable_reason():
    """조용히 버리면 그 사실이 방송에서 사라진 것을 아무도 모른다."""
    _, facts, report, _ = run_extract(
        [
            {"type": "FACT", "text": "정상 카드입니다."},
            {"type": "OPINION", "text": "발화자 없는 의견입니다."},
        ]
    )
    assert len(facts.cards) == 1
    snippet, reason = report.invalid_cards[0]
    assert snippet == "발화자 없는 의견입니다."
    assert "speaker가 필요하다" in reason
    assert "errors.pydantic.dev" not in reason, "문서 URL은 이유가 아니다"


def test_fabricated_number_is_caught():
    """LLM은 자릿수 비교에 구조적으로 약하다. 이 검사가 그 실패 모드를 정면으로 잡는다."""
    _, _, report, _ = run_extract(
        [{"type": "FACT", "text": "내국세의 30.5%를 재원으로 배분해 왔습니다."}]
    )
    assert report.fabricated_numbers == [("A01.F01", {"30.5"})]
    assert not report.is_clean


def test_absolutized_date_year_is_not_a_fabricated_number():
    """날짜 절대화는 P1이 하라고 지시받은 일이다.

    `지난 8월 21일` → `2026년 8월 21일` 의 연도는 본문에 없다 (CMS 헤더에 있고
    P0이 떼어낸다). 이걸 오탐으로 올리면 절대화한 카드마다 하나씩 붙어
    P1의 가장 강한 검사가 쓸 수 없게 된다.
    """
    _, _, report, _ = run_extract(
        [
            {
                "type": "FACT",
                "text": "정부는 2026년 8월 21일 미래대응기금을 신설했습니다.",
                "source_unit_ids": ["A01.U010"],
                "absolute_dates": ["2026-08-21"],
            }
        ]
    )
    assert report.fabricated_numbers == []


def test_date_allowance_stays_narrow():
    """날짜가 숫자 검사의 구멍이 되면 안 된다. 그 날짜의 연·월·일만 허용한다."""
    _, _, report, _ = run_extract(
        [
            {
                "type": "FACT",
                "text": "2026년 8월 21일에 7700억 원이 편성됐습니다.",
                "absolute_dates": ["2026-08-21"],
            }
        ]
    )
    assert report.fabricated_numbers == [("A01.F01", {"7700"})]


def test_fabricated_quote_is_caught():
    """원문에 없는 인용이 가장 위험한 유형이다."""
    _, _, report, _ = run_extract(
        [
            {
                "type": "FACT",
                "text": "그렇게 말했습니다.",
                "speaker": "황인성 한국사립대학총장협의회 사무총장",
                "quote": "원문에 없는 문장입니다",
            }
        ]
    )
    assert report.fabricated_quotes == ["A01.F01"]


def test_outlook_sentence_is_reported_as_skipped():
    """기사 마지막 전망 문장. 카드로 만들면 J1 Q2와 계속 싸운다."""
    _, _, report, _ = run_extract([])
    assert len(report.skipped_outlook) == 1
    assert "주목됩니다" in report.skipped_outlook[0]


def test_report_records_model_and_prompt_version():
    """이 라벨이 어느 실행·어느 프롬프트의 출력인가. 없으면 숫자를 나중에 못 쓴다."""
    _, _, report, _ = run_extract([])
    assert report.model == "fake-p1"
    assert report.prompt_digest and len(report.prompt_digest) == 12


def test_clean_extraction_reports_clean():
    _, facts, report, _ = run_extract(
        [
            {
                "type": "FACT",
                "text": "1972년 도입 이후 교부금은 내국세의 20.7%를 재원으로 배분해 왔습니다.",
                "source_unit_ids": ["A01.U006"],
            }
        ]
    )
    assert len(facts.cards) == 1
    assert report.is_clean
    assert report.summary() == "이상 없음"


# ── 응답이 깨졌을 때 ─────────────────────────────────────────────────


def test_missing_cards_array_fails_loudly():
    with pytest.raises(ValueError, match="cards"):
        extract(article_of(), BROADCAST, FakeProvider(response='{"facts": []}'))


def test_chatty_response_is_salvaged():
    """판정 하나를 버리면 표본이 줄어든다. 코드펜스가 붙어도 건진다."""
    article = article_of()
    provider = FakeProvider(
        response='```json\n{"cards": [{"type": "FACT", "text": "폐지됩니다."}]}\n```'
    )
    facts, _ = extract(article, BROADCAST, provider)
    assert len(facts.cards) == 1


def test_non_object_card_is_recorded():
    _, facts, report, _ = run_extract(["문자열이 왔습니다", {"type": "FACT", "text": "정상."}])
    assert len(facts.cards) == 1
    assert "객체가 아닙니다" in report.invalid_cards[0][1]


# ── verify 는 단독으로도 돈다 (사람이 고친 카드 재검사) ──────────────


@pytest.mark.parametrize("stem", ["vou_01_교육교부금", "vou_03_종말시계"])
def test_verify_on_empty_factset_is_clean(stem: str):
    """카드가 없으면 걸릴 것도 없다. 두 계열 모두에서 터지지 않아야 한다."""
    article = article_of(stem)
    report = verify(article, FactSet(article_ref=article.article_ref), BROADCAST)
    assert report.is_clean


def test_build_cards_requires_the_cards_key():
    article = article_of()
    report = verify(article, FactSet(article_ref="A01"), BROADCAST)
    with pytest.raises(ValueError, match="cards"):
        build_cards({}, article, report)


def test_a_bad_date_does_not_drop_the_card():
    """실측(그로우쿠): "2027년 1학기부터 도입" 카드의 날짜 칸에 연도·학기가 들어가
    카드 전체가 버려졌고, 기사의 핵심 사실이 대본에서 사라졌다. 날짜 칸만 비운다."""
    _, facts, report, _ = run_extract(
        [
            {
                "type": "FACT",
                "text": "플랫폼이 2027년 1학기부터 도입될 예정이다.",
                "absolute_dates": [2027, "2027-03", "2027년 1학기", "2026-08-21"],
            }
        ]
    )
    # 카드 문장은 방송일(2026-09-29) 기준 표현이 된다 — 아래 broadcast_form 테스트 참고.
    assert [c.text for c in facts.cards] == ["플랫폼이 내년 1학기부터 도입될 예정이다."]
    assert [d.isoformat() for d in facts.cards[0].absolute_dates] == ["2026-08-21"]
    assert [v for _, v in report.dropped_dates] == ["2027", "2027-03", "2027년 1학기"]
    assert report.invalid_cards == []


def test_a_plan_whose_date_has_passed_by_broadcast_is_dropped():
    """실측(농구): 기사 11/4 의 "다가오는 7일 … 펼칠 결승 진출전" 이 방송 11/26 대본에서
    "지난 7일 … 펼칩니다" 가 됐다. 이미 지난 예정은 빼고 기록한다."""
    from datetime import date

    from ax_podcast.contracts import FactCard, FactSet
    from ax_podcast.stages.p1_facts import drop_stale_future

    def card(n: int, text: str, when: date | None) -> FactCard:
        return FactCard(fact_id=f"A01.F0{n}", article_ref="A01", type="FACT", text=text,
                        absolute_dates=[when] if when else [])

    facts = FactSet(article_ref="A01", cards=[
        card(1, "경희대는 2026년 11월 7일 성균관대를 상대로 결승 진출전을 펼친다.", date(2026, 11, 7)),
        card(2, "경희대는 2026년 11월 4일 열린 경기에서 이겼다.", date(2026, 11, 4)),
        card(3, "플랫폼은 2027년 1학기부터 도입될 예정이다.", date(2027, 3, 1)),
        card(4, "도서관은 리모델링을 진행할 계획이다.", None),
        # 지난 발표일과 미래 도입 연도가 함께 있으면 남긴다 — 날짜 칸이 지난 날짜여도.
        card(5, "대학은 2026년 10월 29일 2027년 도입할 계획을 발표했다.", date(2026, 10, 29)),
    ])
    kept, dropped = drop_stale_future(facts, date(2026, 11, 26))
    assert [c.fact_id for c in kept.cards] == ["A01.F02", "A01.F03", "A01.F04", "A01.F05"]
    assert dropped == [("경희대는 2026년 11월 7일 성균관대를 상대로 결승 진출전을 펼친다.", "2026-11-07")]
