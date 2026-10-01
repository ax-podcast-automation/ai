"""P0 정제 — 실제 기사 4건으로 검증한다.

기사가 두 계열이다.
  보도자료 요약형  합쇼체, 헤더·이미지 없음        (교육교부금, 직무발명)
  취재 기사형      평서체, CMS 헤더·이미지·캡션    (종말시계, 트로이카)
둘 다 통과해야 한다.
"""

from datetime import date
from pathlib import Path

import pytest

from ax_podcast.stages.p0_ingest import ingest, parse, split_units

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
ARTICLES = sorted(FIXTURES.glob("*.txt"))


def load(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("path", ARTICLES, ids=lambda p: p.stem)
def test_no_contamination_survives(path: Path):
    """오염이 본문에 남으면 팩트카드로 들어가고, J1은 그걸 잡지 못한다."""
    p = parse(path.read_text(encoding="utf-8"))
    assert "(사진=" not in p.body, "사진 캡션이 본문에 남았다"
    assert ".jpg" not in p.body and ".jpeg" not in p.body, "이미지 파일명이 남았다"
    assert "hit " not in p.body, "조회수가 남았다"
    assert not p.body.startswith("【"), "지역 태그가 남았다"


def test_title_tag_is_stripped():
    """`[뉴스]` 접두는 topic_label에 들어가면 안 된다."""
    p = parse(load("vou_04_트로이카.txt"))
    assert p.title.startswith("역동전 넘어")
    assert "[뉴스]" not in p.title


def test_header_gives_publish_date():
    """헤더에 발행일이 있으면 사용자에게 묻지 않아도 된다."""
    p = parse(load("vou_03_종말시계.txt"))
    assert p.published_at == date(2026, 9, 23)
    assert p.reporter == "이서현"
    assert p.has_publish_date


def test_missing_header_needs_user_input():
    """보도자료 요약형에는 헤더가 없다. 발행일을 물어야 한다."""
    p = parse(load("vou_01_교육교부금.txt"))
    assert not p.has_publish_date


def test_bullet_markers_survive_caption_filter():
    """`▲`는 캡션 마커이면서 본문 불릿이다. 불릿을 버리면 안 된다.

    캡션   ▲ 지난 21일, 학생들이 ... (사진=오채원 기자)
    본문   학생들은 ▲지속 가능한 축제 재정 모델 구축 ▲지역문화 기반 ...
    """
    p = parse(load("vou_04_트로이카.txt"))
    assert "▲지속 가능한 축제 재정 모델 구축" in p.body
    assert "지역상권 연계 및 축제 공간 활성화" in p.body
    assert "학생들이 서울시립대에 마련된" not in p.body  # 캡션은 빠졌다


def test_inline_image_filename_is_removed():
    """파일명이 캡션과 줄바꿈 없이 붙어 온다. 라인 단위로는 못 잡는다."""
    raw = "제목\nd828e6a9adf81ee512a97062011e9c34_1790259214_8647.jpg▲ 캡션 (사진=오채원 기자)\n본문입니다."
    p = parse(raw)
    assert "본문입니다." in p.body
    assert "8647" not in p.body


def test_subheadings_are_collected_not_dropped():
    """기자가 나눠둔 섹션 제목은 P2 아웃라인의 힌트다."""
    p = parse(load("vou_03_종말시계.txt"))
    assert "강대국 기다릴 수 없어" in p.subheadings
    assert "대학·과학자·시민사회 역할 강조" in p.subheadings
    assert "강대국 기다릴 수 없어" not in p.body


def test_editors_note_is_separated():
    """`#` 편집자주는 본문 사실이 아니다. 팩트카드로 만들지 않는다."""
    p = parse(load("vou_03_종말시계.txt"))
    assert p.editors_note is not None
    assert "Peace BAR Festival" in p.editors_note
    assert "우리신문은 UN 세계평화의 날인" not in p.body


@pytest.mark.parametrize("path", ARTICLES, ids=lambda p: p.stem)
def test_body_keeps_most_of_the_article(path: Path):
    """정제가 본문을 과하게 깎지 않는지 본다."""
    raw = path.read_text(encoding="utf-8")
    p = parse(raw)
    assert len(p.body) > len(raw) * 0.6, f"본문의 40% 이상이 사라졌다: {p.dropped}"


def test_dropped_lines_are_reported():
    """조용히 지우지 않는다. 잘못 버렸는지 확인할 수 있어야 한다."""
    p = parse(load("vou_04_트로이카.txt"))
    assert len(p.dropped) == 3
    assert all("(사진=" in d for d in p.dropped)


def test_quotes_survive_intact():
    """직접 인용은 QUOTE_ALTERED 대조 대상이다. 정제가 건드리면 안 된다."""
    p = parse(load("vou_03_종말시계.txt"))
    assert "강대국이 우리를 구하러 올 때까지 기다릴 수 없다" in p.body
    assert "AI는 인간을 대체하는 것이 아니라 인간에게 봉사해야 한다" in p.body


# ── 문장 분할 ─────────────────────────────────────────────────────────
#
# 예외마다 테스트를 따로 둔다. 한 덩어리로 묶으면 어느 규칙이 깨졌는지 알 수 없다.


def texts(body: str, ref: str = "A01") -> list[str]:
    return [u.text for u in split_units(ref, body)]


def test_unit_ids_and_order_are_sequential():
    """팩트카드가 이 id를 가리킨다. 형식이 깨지면 계약 검증에서 걸린다."""
    units = split_units("A03", "첫 문장입니다. 둘째 문장입니다.")
    assert [u.unit_id for u in units] == ["A03.U001", "A03.U002"]
    assert [u.order for u in units] == [1, 2]


def test_decimal_point_is_not_a_boundary():
    """`20.7%` — 숫자 사이의 마침표는 종결이 아니다. 실기사(교육교부금)에 있다."""
    body = "지금까지 교부금은 내국세의 20.7%를 재원으로 배분하는 방식이 유지돼 왔습니다."
    assert texts(body) == [body]


def test_decimal_in_date_notation_is_not_a_boundary():
    """`2026.09.24` 도 같은 규칙으로 살아남아야 한다."""
    assert texts("행사는 2026.09.24 열렸다. 끝.") == ["행사는 2026.09.24 열렸다.", "끝."]


def test_ellipsis_is_not_a_boundary():
    """점 여러 개를 문장 셋으로 세면 안 된다."""
    assert texts("3년만에 완전체로 돌아온... 그래서 반응이 좋았다.") == [
        "3년만에 완전체로 돌아온... 그래서 반응이 좋았다."
    ]


def test_paren_with_student_id_is_not_a_boundary():
    """`김태욱(응용영어통번역학 2020)` — 괄호 안에서 끊으면 직함이 떨어진다."""
    body = "김태욱(응용영어통번역학 2020) 고운위 위원장은 감사하다고 말했다."
    assert texts(body) == [body]


def test_period_inside_quote_keeps_one_sentence():
    """인용 안의 마침표. 실기사(종말시계) 첫 문장이 이 모양이다."""
    body = "“지구 종말 시계는 현재 자정 85초 전을 가리키고 있다. 시계가 만들어진 이후 자정에 가장 가까운 시간이다.”"
    assert texts(body) == [body]


def test_closing_quote_followed_by_particle_keeps_sentence():
    """`”고 말했다.` — 닫는 따옴표 뒤 조사. 여기서 끊으면 서술어가 떨어진다."""
    body = "홀츠 의장은 “군축조약은 만료되고 있다”고 말했다."
    assert texts(body) == [body]


def test_sentence_ends_after_closing_quote():
    """인용이 닫히고 공백이 오면 거기서 문장이 끝난다. 조사가 붙는 경우와 갈린다."""
    assert texts("그는 “끝났다.” 회의장은 조용해졌다.") == [
        "그는 “끝났다.”",
        "회의장은 조용해졌다.",
    ]


def test_mixed_quote_styles_in_one_sentence():
    """한 문장에 스마트·직선 따옴표가 섞인다. 실기사(종말시계 U014)에 있다."""
    body = '그는 “붉은불이 깜빡이고 있다”며 "협력체계가 마련되지 않았다"고 지적했다.'
    assert texts(body) == [body]


def test_two_straight_quoted_clauses_stay_one_sentence():
    """실기사(교육교부금) — 직선 따옴표 네 개가 한 문장 안에서 두 번 열고 닫힌다."""
    body = (
        '황인성 한국사립대학총장협의회 사무총장은 "대학이 AI를 비롯한 첨단산업 인재를 '
        '양성하기 위해서는 정부의 직접적인 재정 투자가 필요하다"며, "대학 자체 재원만으로 '
        '시설과 첨단 기자재를 확충하는 데에는 한계가 있다"고 설명했습니다.'
    )
    assert texts(body) == [body]


def test_unbalanced_straight_quote_does_not_swallow_the_line():
    """짝이 홀수면 추적을 포기한다.

    잘못 추적하면 줄 전체가 인용 안으로 들어가 한 문장이 된다.
    과하게 쪼개는 쪽이 통째로 묶는 쪽보다 복구 가능하다.
    """
    assert len(texts('그는 "시작이라고 말했다. 회의는 끝났다.')) == 2


def test_line_break_is_always_a_boundary():
    """종결부호 없이 끝나는 줄이 있다. 단락과 불릿이 섞여 있어서다."""
    assert texts("종결부호 없는 줄\n다음 줄입니다.") == ["종결부호 없는 줄", "다음 줄입니다."]


def test_bullet_line_stays_one_unit():
    """`▲` 불릿 나열은 한 문장이다. 쪼개면 각 항목이 근거 없는 카드가 된다."""
    body = "학생들은 ▲지속 가능한 축제 재정 모델 구축 ▲지역문화 기반 콘텐츠 강화 등을 선보였다."
    assert texts(body) == [body]


@pytest.mark.parametrize("path", ARTICLES, ids=lambda p: p.stem)
def test_split_loses_no_text(path: Path):
    """분할이 본문을 잃지 않는지 본다.

    조용히 사라진 문장은 카드가 없어 방송에 못 나가고, P2c도 없어진 카드는 모른다.
    공백만 무시하고 글자 단위로 대조한다.
    """
    body = parse(path.read_text(encoding="utf-8")).body
    joined = "".join(texts(body)).replace(" ", "")
    assert joined == body.replace(" ", "").replace("\n", "")


@pytest.mark.parametrize("path", ARTICLES, ids=lambda p: p.stem)
def test_split_shape_is_sane(path: Path):
    """실기사 4건의 분할 결과를 눈으로 확인할 수 있게 둔다.

    문장 수와 최장·최단 길이가 사람이 읽는 범위를 벗어나면 규칙이 깨진 것이다.
    두 계열(보도자료형 15~18문장 / 취재형 16~37문장)을 모두 담는 범위로 잡았다.
    """
    body = parse(path.read_text(encoding="utf-8")).body
    units = texts(body)
    lengths = [len(t) for t in units]

    assert 10 <= len(units) <= 60, f"문장 수가 범위를 벗어났다: {len(units)}"
    assert min(lengths) >= 10, f"지나치게 짧게 쪼갠 문장이 있다: {min(units, key=len)!r}"
    assert max(lengths) <= 220, f"분할이 안 된 문장이 있다: {max(units, key=len)!r}"
    assert all(t == t.strip() for t in units), "앞뒤 공백이 남았다"


# ── ingest — 발행일 ───────────────────────────────────────────────────
#
# 기준일이 틀리면 text/dates.py 가 계산하는 상대 표현이 전부 틀어진다.


def ingest_fixture(stem: str, **kw):
    return ingest(
        parse(load(f"{stem}.txt")),
        article_ref="A01",
        source_id="S01",
        order=1,
        broadcast_date=date(2026, 9, 29),
        **kw,
    )


def test_header_date_wins():
    article, report = ingest_fixture("vou_03_종말시계")
    assert article.published_at == date(2026, 9, 23)
    assert report.date_source == "header"
    assert not report.date_is_assumed
    assert report.warnings == []


def test_user_date_used_when_header_has_none():
    article, report = ingest_fixture(
        "vou_01_교육교부금", published_at_override=date(2026, 9, 25)
    )
    assert article.published_at == date(2026, 9, 25)
    assert report.date_source == "user"
    assert report.warnings == []


def test_assumed_broadcast_date_is_reported_not_silent():
    """조용히 넘어가면 그 오류를 아무도 보지 못한다."""
    article, report = ingest_fixture("vou_01_교육교부금")
    # 추정이라는 사실이 남아야 하므로 published_at 을 채우지 않는다.
    assert article.published_at is None
    assert report.date_source == "assumed_broadcast"
    assert report.date_is_assumed
    assert report.resolved_date == date(2026, 9, 29)
    assert any("방송일" in w for w in report.warnings)


def test_header_and_user_disagreement_is_reported():
    """한쪽이 틀렸다. 헤더를 쓰되 알린다."""
    article, report = ingest_fixture(
        "vou_03_종말시계", published_at_override=date(2026, 9, 1)
    )
    assert article.published_at == date(2026, 9, 23)
    assert any("다릅니다" in w for w in report.warnings)


def test_report_carries_subheadings_and_dropped():
    """소제목은 P2 아웃라인의 힌트다. Article 계약에 자리가 없어도 버리지 않는다."""
    article, report = ingest_fixture("vou_03_종말시계")
    assert "강대국 기다릴 수 없어" in report.subheadings
    assert report.editors_note is not None
    assert report.unit_count == len(article.units)
