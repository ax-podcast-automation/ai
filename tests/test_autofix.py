"""자동 수정 — 고치는 방법이 하나뿐인 것만, 글자를 더하지 않고 (§3-4)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ax_podcast.stages.p0_ingest import ingest, parse
from ax_podcast.text.autofix import (
    FIX_INAL,
    FIX_QUOTE_STYLE,
    QUOTE_STYLE,
    autofix,
)

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
STEMS = sorted(p.stem for p in FIXTURES.glob("*.txt"))


def sentences_of(stem: str) -> list[str]:
    raw = (FIXTURES / f"{stem}.txt").read_text(encoding="utf-8")
    article, _ = ingest(
        parse(raw), article_ref="A01", source_id="S01", order=1, broadcast_date=date(2026, 9, 29)
    )
    return [u.text for u in article.units]


def test_double_quotes_become_single():
    fixed, applied = autofix('그는 "투자가 필요하다"고 말했다.')
    assert fixed == "그는 '투자가 필요하다'고 말했다."
    assert applied == [FIX_QUOTE_STYLE]


def test_curly_quotes_become_single():
    fixed, _ = autofix("“인류에게 남은 시간”이라며 ‘경고’했다")
    assert fixed == "'인류에게 남은 시간'이라며 '경고'했다"


def test_inal_is_removed_outside_quotes():
    fixed, applied = autofix("김 총장은 이날 행사에서 설명했습니다. 이날, 학생들이 모였습니다.")
    assert fixed == "김 총장은 행사에서 설명했습니다. 학생들이 모였습니다."
    assert applied == [FIX_INAL]


def test_inal_inside_a_quote_is_kept():
    """인용 안은 발화자의 말이다."""
    text = "그는 '이날 회의에서 결정했다'고 밝혔습니다."
    assert autofix(text) == (text, [])


def test_inal_with_a_particle_is_left_for_the_gate():
    """`이날의` 를 지우면 문장이 깨진다. 남겨서 FORBIDDEN_RELATIVE_DATE 가 잡게 한다."""
    text = "이날의 행사는 성황이었습니다."
    assert autofix(text) == (text, [])


def test_inal_inside_another_word_is_untouched():
    text = "어이날 다른 낱말입니다."
    assert autofix(text)[0] == text


@pytest.mark.parametrize("stem", STEMS)
def test_autofix_only_deletes_or_swaps_quotes(stem: str):
    """실기사 전 문장에서: 결과는 원문의 따옴표만 바꾸고 글자를 지운 것이어야 한다."""
    quotes = set(QUOTE_STYLE)
    for sentence in sentences_of(stem):
        fixed, _ = autofix(sentence)
        normalized = "".join("'" if ch in quotes else ch for ch in sentence)
        # fixed 는 normalized 의 부분열이다 (순서 유지, 삭제만).
        it = iter(normalized)
        assert all(ch in it for ch in fixed), (sentence, fixed)


@pytest.mark.parametrize("stem", STEMS)
def test_autofix_is_idempotent(stem: str):
    for sentence in sentences_of(stem):
        once, _ = autofix(sentence)
        assert autofix(once) == (once, [])
