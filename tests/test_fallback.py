"""폴백 사다리의 아래 두 칸 — L2 문장 삭제, L3 원문 발췌 (설계안 §3-2, §3-3).

L3 의 사실성 보장은 "원문 부분문자열 대조"를 코드가 한다는 것 하나다. 그래서 테스트의
축은 **원문에 없는 글자가 한 글자도 나가지 않는다**이다. 실기사 4건으로 확인한다.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ax_podcast.contracts import Article, Segment, SourceUnit, Turn
from ax_podcast.stages.fallback import (
    CONNECTIVES,
    cut,
    excerpt,
    is_verbatim,
    sentences,
    strip_connective,
)
from ax_podcast.stages.p0_ingest import ingest, parse
from ax_podcast.text import budget
from ax_podcast.text.dates import find_forbidden_relative, stale_relative

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
STEMS = sorted(p.stem for p in FIXTURES.glob("*.txt"))
BROADCAST = date(2026, 9, 29)


def article_of(stem: str, ref: str = "A01") -> Article:
    raw = (FIXTURES / f"{stem}.txt").read_text(encoding="utf-8")
    article, _ = ingest(parse(raw), article_ref=ref, source_id="S01", order=1, broadcast_date=BROADCAST)
    return article


def run_excerpt(article: Article, paragraphs: int = 2, *, broadcast: date = BROADCAST):
    return excerpt(
        article,
        paragraphs=paragraphs,
        chars_budget=budget.chars_for_segment(paragraphs),
        broadcast=broadcast,
        order=1,
        topic_label="라벨",
    )


def synthetic(*texts: str, published: date | None = BROADCAST, salience=None) -> Article:
    """규칙 하나를 겨냥한 짧은 기사. 실기사 테스트와 짝을 이룬다."""
    units = [
        SourceUnit(
            unit_id=f"A01.U{i:03d}",
            text=t,
            order=i,
            salience=None if salience is None else salience[i - 1],
        )
        for i, t in enumerate(texts, start=1)
    ]
    return Article(
        article_ref="A01", source_id="S01", order=1, title="제목", body=" ".join(texts),
        published_at=published, units=units,
    )


# ── L3 — 실기사 성질 ───────────────────────────────────────────────────


@pytest.mark.parametrize("stem", STEMS)
def test_excerpt_is_verbatim(stem: str):
    article = article_of(stem)
    segment, _ = run_excerpt(article)
    units = {u.unit_id: u.text for u in article.units}
    for turn in segment.paragraphs:
        parts = sentences(turn.text)
        assert len(parts) == len(turn.source_unit_ids)
        for sentence, uid in zip(parts, turn.source_unit_ids):
            assert is_verbatim(sentence, units[uid]), (uid, sentence)


@pytest.mark.parametrize("stem", STEMS)
def test_excerpt_never_adds_text(stem: str):
    """출력 글자는 원문 글자(따옴표 교체 포함)의 부분집합이다."""
    article = article_of(stem)
    segment, _ = run_excerpt(article)
    allowed = set(article.body) | {"'", " "}
    for turn in segment.paragraphs:
        assert set(turn.text) <= allowed, set(turn.text) - allowed


@pytest.mark.parametrize("stem", STEMS)
def test_excerpt_starts_with_the_lead_sentence(stem: str):
    article = article_of(stem)
    segment, report = run_excerpt(article)
    first_usable = next(
        u.unit_id for u in article.units if not any(u.unit_id in v for v in report.excluded.values())
    )
    assert segment.paragraphs[0].source_unit_ids[0] == first_usable


@pytest.mark.parametrize("stem", STEMS)
def test_excerpt_keeps_original_order(stem: str):
    article = article_of(stem)
    segment, _ = run_excerpt(article)
    order = {u.unit_id: u.order for u in article.units}
    picked = [uid for t in segment.paragraphs for uid in t.source_unit_ids]
    assert picked == sorted(picked, key=order.get)


@pytest.mark.parametrize("stem", STEMS)
def test_excerpt_respects_the_budget(stem: str):
    """예산 + 리드 한 문장 이내. 리드는 예산을 넘어도 넣는다 — 리드 없는 꼭지는 없다."""
    article = article_of(stem)
    segment, _ = run_excerpt(article, paragraphs=2)
    text = " ".join(t.text for t in segment.paragraphs)
    lead = sentences(segment.paragraphs[0].text)[0]
    assert len(text) <= max(budget.chars_for_segment(2), len(lead))


@pytest.mark.parametrize("stem", STEMS)
def test_excerpt_has_no_forbidden_relative_dates(stem: str):
    segment, _ = run_excerpt(article_of(stem))
    for turn in segment.paragraphs:
        assert find_forbidden_relative(turn.text) == []


@pytest.mark.parametrize("stem", STEMS)
def test_excerpt_is_marked_l3_and_verified_by_code(stem: str):
    segment, _ = run_excerpt(article_of(stem))
    assert segment.level == "L3"
    assert {(t.origin, t.verified_by, t.role) for t in segment.turns} == {("P0", "code", "NEWS")}


def test_excerpt_with_a_late_broadcast_drops_stale_days():
    """기사 9월 23일 · 방송 11월 7일이면 "지난 21일"은 11월 21일로 들린다 — 뺀다."""
    article = article_of("vou_03_종말시계")
    assert article.published_at is not None
    late = date(2026, 11, 7)
    segment, report = run_excerpt(article, broadcast=late)
    for turn in segment.paragraphs:
        assert not stale_relative(turn.text, article.published_at, late)
    assert report.excluded.get("방송일 기준 날짜가 달라짐")


# ── L3 — 규칙 하나씩 ──────────────────────────────────────────────────


def test_salience_picks_but_order_is_original():
    article = synthetic(
        "리드 문장입니다.", "덜 중요한 문장입니다.", "가장 중요한 문장입니다.",
        salience=[0.9, 0.1, 0.8],
    )
    segment, _ = excerpt(article, paragraphs=1, chars_budget=24, broadcast=BROADCAST, order=1)
    assert segment.paragraphs[0].text == "리드 문장입니다. 가장 중요한 문장입니다."


def test_excerpt_without_salience_uses_document_order():
    article = synthetic("첫 문장입니다.", "둘째 문장입니다.", "셋째 문장입니다.")
    segment, report = excerpt(article, paragraphs=1, chars_budget=18, broadcast=BROADCAST, order=1)
    assert report.salience_fallback
    assert segment.paragraphs[0].text == "첫 문장입니다. 둘째 문장입니다."


def test_connective_is_dropped_only_when_the_previous_sentence_is_missing():
    article = synthetic(
        "리드 문장입니다.", "빠질 문장입니다.", "또한 남을 문장입니다.", salience=[1.0, 0.0, 0.9]
    )
    segment, report = excerpt(article, paragraphs=1, chars_budget=30, broadcast=BROADCAST, order=1)
    assert segment.paragraphs[0].text == "리드 문장입니다. 남을 문장입니다."
    assert report.connective_dropped == ["A01.U003"]


def test_connective_is_kept_when_the_previous_sentence_is_kept():
    article = synthetic("리드 문장입니다.", "이에 정부는 계획을 세웠습니다.")
    segment, report = excerpt(article, paragraphs=1, chars_budget=100, broadcast=BROADCAST, order=1)
    assert segment.paragraphs[0].text == "리드 문장입니다. 이에 정부는 계획을 세웠습니다."
    assert report.connective_dropped == []


def test_demonstrative_opening_without_its_antecedent_is_excluded():
    article = synthetic(
        "리드 문장입니다.", "빠질 문장입니다.", "이러한 조치는 처음입니다.", "마지막 문장입니다.",
        salience=[1.0, 0.0, 0.9, 0.8],
    )
    segment, report = excerpt(article, paragraphs=1, chars_budget=40, broadcast=BROADCAST, order=1)
    assert "이러한" not in segment.paragraphs[0].text
    assert report.excluded["지시어 — 앞 문장 없음"] == ["A01.U003"]


def test_double_quotes_become_single_in_excerpt():
    article = synthetic('그는 "필요하다"고 말했습니다.')
    segment, _ = excerpt(article, paragraphs=1, chars_budget=100, broadcast=BROADCAST, order=1)
    assert segment.paragraphs[0].text == "그는 '필요하다'고 말했습니다."


def test_unintroduced_short_name_is_excluded():
    """`김 교수` 가 풀네임 소개 없이 나오면 청취자가 누구인지 모른다."""
    article = synthetic(
        "김철수 교수가 발표했습니다.", "중간 문장입니다.", "김 교수는 덧붙였습니다.",
        salience=[1.0, 0.9, 0.5],
    )
    segment, _ = excerpt(article, paragraphs=1, chars_budget=100, broadcast=BROADCAST, order=1)
    assert "김 교수는" in segment.paragraphs[0].text

    alone = synthetic("리드 문장입니다.", "김 교수는 덧붙였습니다.")
    segment, report = excerpt(alone, paragraphs=1, chars_budget=100, broadcast=BROADCAST, order=1)
    assert report.excluded["이름 소개 없음"] == ["A01.U002"]


def test_hanja_and_outlet_sentences_are_excluded():
    article = synthetic("리드 문장입니다.", "當局이 밝혔습니다.", "본지 취재 결과입니다.")
    segment, report = excerpt(article, paragraphs=1, chars_budget=100, broadcast=BROADCAST, order=1)
    assert segment.paragraphs[0].text == "리드 문장입니다."
    assert set(report.excluded) == {"한자", "방송 주체 혼동"}


def test_inal_is_dropped_in_excerpt():
    article = synthetic("총장은 이날 행사에서 설명했습니다.")
    segment, _ = excerpt(article, paragraphs=1, chars_budget=100, broadcast=BROADCAST, order=1)
    assert segment.paragraphs[0].text == "총장은 행사에서 설명했습니다."


def test_paragraphs_split_contiguously_with_the_lead_first():
    article = synthetic(*(f"{i}번째 문장입니다." for i in range(1, 7)))
    segment, _ = excerpt(article, paragraphs=3, chars_budget=500, broadcast=BROADCAST, order=1)
    ids = [t.source_unit_ids for t in segment.paragraphs]
    assert len(ids) == 3
    assert [uid for group in ids for uid in group] == [f"A01.U{i:03d}" for i in range(1, 7)]
    assert [t.turn_uid for t in segment.paragraphs] == ["A01.P01", "A01.P02", "A01.P03"]


def test_excerpt_of_an_empty_article_is_none():
    segment, _ = excerpt(
        synthetic(), paragraphs=1, chars_budget=100, broadcast=BROADCAST, order=1
    )
    assert segment is None


def test_excerpt_of_an_article_with_only_unusable_sentences_is_none():
    segment, report = excerpt(
        synthetic("어제 발표했습니다.", "當局입니다."),
        paragraphs=1,
        chars_budget=100,
        broadcast=BROADCAST,
        order=1,
    )
    assert segment is None
    assert set(report.excluded) == {"금지 상대날짜", "한자"}


def test_verbatim_check_rejects_any_rewording():
    assert is_verbatim("또한 남을 문장입니다.", "또한 남을 문장입니다.")
    assert is_verbatim("남을 문장입니다.", "또한 남을 문장입니다.")
    assert not is_verbatim("남는 문장입니다.", "또한 남을 문장입니다.")
    assert not is_verbatim("남을 문장입니다", "남을 문장입니다.")


def test_connective_list_matches_the_design():
    """설계안 §3-3 의 허용 목록 그대로다. 늘리려면 설계안부터 바꾼다."""
    assert set(CONNECTIVES) == {"또", "또한", "이에", "그러나", "하지만", "따라서", "아울러", "한편"}
    assert strip_connective("또한, 정부는") == "정부는"
    assert strip_connective("또다시 정부는") == "또다시 정부는"


# ── L2 — 문장 삭제 ────────────────────────────────────────────────────


def segment_of(*texts: str) -> Segment:
    return Segment(
        segment_id="S01",
        article_ref="A01",
        order=1,
        topic_label="라벨",
        turns=[
            Turn(turn_uid=f"A01.P{i:02d}", article_ref="A01", role="NEWS", origin="P3",
                 verified_by="J1", text=t)
            for i, t in enumerate(texts, start=1)
        ],
    )


def test_cut_removes_the_whole_sentence_containing_the_span():
    seg = segment_of("첫 문장입니다. 근거 없는 전망입니다. 셋째 문장입니다.", "둘째 문단입니다.")
    out = cut(seg, [("A01.P01", "근거 없는 전망")])
    assert out.turns[0].text == "첫 문장입니다. 셋째 문장입니다."
    assert out.level == "L2"


def test_cut_clears_verification_only_on_changed_paragraphs():
    """지운 문단은 J1 이 다시 본다 (계획 P3). 안 지운 문단은 표시가 남는다."""
    seg = segment_of("첫 문장입니다. 지울 문장입니다.", "둘째 문단입니다.")
    out = cut(seg, [("A01.P01", "지울 문장")])
    assert [t.verified_by for t in out.turns] == [None, "J1"]


def test_cut_keeps_quotes_intact():
    """인용 안의 마침표에서 끊으면 인용이 반쪽만 남는다. P0 분리기를 쓴다."""
    seg = segment_of("그는 '좋다. 정말 좋다'고 말했습니다. 근거 없는 말입니다.")
    out = cut(seg, [("A01.P01", "근거 없는")])
    assert out.turns[0].text == "그는 '좋다. 정말 좋다'고 말했습니다."


def test_cut_fails_when_the_lead_paragraph_empties():
    """리드에 한 문장도 안 남으면 꼭지가 성립하지 않는다 (계획 P4) — L3 로 간다."""
    seg = segment_of("지울 문장입니다.", "둘째 문단입니다.")
    assert cut(seg, [("A01.P01", "지울")]) is None


def test_cut_drops_empty_paragraphs():
    seg = segment_of("리드 문장입니다.", "지울 문장입니다.")
    out = cut(seg, [("A01.P02", "지울")])
    assert [t.turn_uid for t in out.turns] == ["A01.P01"]


def test_single_paragraph_segment_survives_a_cut():
    """5건 에피소드는 기사당 1문단이다. 리드에 한 문장만 남아도 통과한다 (계획 P4)."""
    seg = segment_of("리드 문장입니다. 지울 문장입니다.")
    out = cut(seg, [("A01.P01", "지울")])
    assert out.turns[0].text == "리드 문장입니다."


def test_cut_refuses_unlocatable_findings():
    """귀속 누락·빈 문단처럼 문장으로 짚을 수 없는 위반은 지울 수 없다."""
    seg = segment_of("첫 문장입니다. 둘째 문장입니다.")
    assert cut(seg, [("A01.P01", None)]) is None


def test_cut_refuses_a_span_that_is_not_there():
    seg = segment_of("첫 문장입니다. 둘째 문장입니다.")
    assert cut(seg, [("A01.P01", "없는 글자")]) is None
    assert cut(seg, [("A01.P09", "첫")]) is None
