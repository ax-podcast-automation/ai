"""P1 후처리 검증 — 실제 기사 표현으로.

P1에는 Judge가 없다. 이 결정론적 대조가 유일한 관측 지점이다.
"""

from datetime import date
from pathlib import Path

import pytest

from ax_podcast.contracts import Article, FactCard, FactSet, SourceUnit
from ax_podcast.stages.p0_ingest import parse
from ax_podcast.stages.p1_facts import (
    is_outlook_sentence,
    normalize_for_match,
    numbers_in,
    verify,
)
from ax_podcast.text import names

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
BROADCAST = date(2026, 9, 29)


def build_article(stem: str) -> Article:
    p = parse((FIXTURES / f"{stem}.txt").read_text(encoding="utf-8"))
    sents = [s for s in p.body.replace("\n", " ").split(". ") if s.strip()]
    return Article(
        article_ref="A01",
        source_id="S01",
        order=1,
        title=p.title,
        body=p.body,
        published_at=p.published_at,
        units=[
            SourceUnit(unit_id=f"A01.U{i:03d}", text=s, order=i)
            for i, s in enumerate(sents, 1)
        ],
    )


# ── 인물 표기 ──────────────────────────────────────────────────


def test_student_reporter_notation_is_cleaned():
    """`김태욱(응용영어통번역학 2020) 고운위 위원장` — TTS가 학번을 읽으면 안 된다."""
    m = {"고운위": "고황대회운영위원회"}
    p = names.broadcast_name("김태욱(응용영어통번역학 2020) 고운위 위원장", m)
    assert p is not None
    assert "2020" not in p.full()
    assert p.full() == "고황대회운영위원회 김태욱 위원장"
    assert p.short() == "김 위원장"


def test_major_only_paren_is_dropped():
    p = names.broadcast_name("송재룡(사회학) 특임교수")
    assert p is not None
    assert p.name == "송재룡"
    assert p.title == "특임교수"


def test_abbreviation_map_comes_from_the_article():
    """약어는 기사가 풀어준 것만 쓴다. 멋대로 풀면 그게 FABRICATION이다."""
    body = build_article("vou_04_트로이카").body
    m = names.abbreviations(body)
    assert m["고운위"] == "고황대회운영위원회"

    # 정의가 없으면 풀지 않는다
    p = names.broadcast_name("김태욱(응용영어통번역학 2020) 고운위 위원장", {})
    assert p is not None and "고운위" in p.full()


def test_foreign_speaker_keeps_affiliation():
    p = names.broadcast_name("하버드대학교 아비 로브 석좌교수")
    assert p is not None
    assert p.title == "석좌교수"


# ── 대조 정규화 ────────────────────────────────────────────────


def test_quote_mark_style_is_not_a_quote_alteration():
    """스마트 따옴표와 직선 따옴표가 한 기사에 섞인다. 표기 문제이지 변형이 아니다."""
    a = normalize_for_match("“강대국이 우리를 구하러 올 때까지 기다릴 수 없다”")
    b = normalize_for_match('"강대국이 우리를 구하러 올 때까지 기다릴 수 없다"')
    assert a == b


def test_number_tokens_ignore_thousand_separators():
    assert numbers_in("3,247억 원") == numbers_in("3247억 원")
    assert "20.7" in numbers_in("내국세의 20.7%를 재원으로")


# ── 전망 문단 ──────────────────────────────────────────────────


def test_outlook_tail_is_detected():
    """기사 마지막 기자 전망은 카드로 만들지 않는다. J1 Q2와 계속 싸운다."""
    body = build_article("vou_01_교육교부금").body
    last = body.strip().split("\n")[-1]
    assert is_outlook_sentence(last)


def test_ordinary_sentence_is_not_outlook():
    assert not is_outlook_sentence("정부는 2027년부터 내국세 연동 방식을 폐지할 계획입니다.")


# ── 결정론 대조 ────────────────────────────────────────────────


@pytest.fixture
def article():
    return build_article("vou_01_교육교부금")


def test_clean_extraction_passes(article: Article):
    facts = FactSet(
        article_ref="A01",
        cards=[
            FactCard(
                fact_id="A01.F01",
                article_ref="A01",
                type="FACT",
                text="교부금은 1972년 도입 이후 내국세의 20.7%를 재원으로 배분돼 왔다",
                source_unit_ids=[article.units[0].unit_id],
            )
        ],
    )
    assert verify(article, facts, BROADCAST).is_clean


def test_fabricated_number_is_caught(article: Article):
    """P1이 숫자를 바꾸면 코드가 잡는다.

    카드는 원문에서 뽑은 것이라 표현 자유도가 없다. 그래서 문자열 대조가 작동한다.
    J1이 대본 단계에서 같은 대조를 포기한 이유(방송 표현 자유도)가 여기엔 없다.
    """
    facts = FactSet(
        article_ref="A01",
        cards=[
            FactCard(
                fact_id="A01.F01",
                article_ref="A01",
                type="FACT",
                text="교부금은 내국세의 27.0%를 재원으로 배분돼 왔다",  # 원문은 20.7%
                source_unit_ids=[article.units[0].unit_id],
            )
        ],
    )
    report = verify(article, facts, BROADCAST)
    assert not report.is_clean
    assert report.fabricated_numbers[0][0] == "A01.F01"
    assert "27.0" in report.fabricated_numbers[0][1]


def test_fabricated_quote_is_caught(article: Article):
    facts = FactSet(
        article_ref="A01",
        cards=[
            FactCard(
                fact_id="A01.F09",
                article_ref="A01",
                type="OPINION",
                text="재정 투자가 필요하다는 지적",
                speaker="황인성 한국사립대학총장협의회 사무총장",
                quote="정부가 지금 당장 예산을 두 배로 늘려야 한다",  # 원문에 없다
                source_unit_ids=[article.units[0].unit_id],
            )
        ],
    )
    report = verify(article, facts, BROADCAST)
    assert report.fabricated_quotes == ["A01.F09"]


def test_real_quote_passes_despite_quote_mark_difference(article: Article):
    """원문은 스마트 따옴표, 카드는 알맹이만 — 통과해야 한다."""
    facts = FactSet(
        article_ref="A01",
        cards=[
            FactCard(
                fact_id="A01.F09",
                article_ref="A01",
                type="OPINION",
                text="첨단산업 인재 양성에 정부의 직접 재정 투자가 필요하다는 지적",
                speaker="황인성 한국사립대학총장협의회 사무총장",
                quote="대학이 AI를 비롯한 첨단산업 인재를 양성하기 위해서는 정부의 직접적인 재정 투자가 필요하다",
                source_unit_ids=[article.units[0].unit_id],
            )
        ],
    )
    assert verify(article, facts, BROADCAST).fabricated_quotes == []


def test_dangling_source_unit_is_caught(article: Article):
    facts = FactSet(
        article_ref="A01",
        cards=[
            FactCard(
                fact_id="A01.F01",
                article_ref="A01",
                type="FACT",
                text="정부는 미래대응기금을 신설했다",
                source_unit_ids=["A01.U999"],
            )
        ],
    )
    assert verify(article, facts, BROADCAST).dangling_units == [("A01.F01", ["A01.U999"])]


def test_unknown_speaker_is_caught(article: Article):
    facts = FactSet(
        article_ref="A01",
        cards=[
            FactCard(
                fact_id="A01.F09",
                article_ref="A01",
                type="OPINION",
                text="지원이 필요하다는 지적",
                speaker="박지훈 교육부 차관",  # 기사에 없는 사람
                source_unit_ids=[article.units[0].unit_id],
            )
        ],
    )
    report = verify(article, facts, BROADCAST)
    assert report.unknown_speakers and report.unknown_speakers[0][0] == "A01.F09"


def test_report_summarises_findings(article: Article):
    facts = FactSet(
        article_ref="A01",
        cards=[
            FactCard(
                fact_id="A01.F01",
                article_ref="A01",
                type="FACT",
                text="교부금은 내국세의 99.9%였다",
                source_unit_ids=["A01.U999"],
            )
        ],
    )
    s = verify(article, facts, BROADCAST).summary()
    assert "숫자" in s and "근거 문장" in s
