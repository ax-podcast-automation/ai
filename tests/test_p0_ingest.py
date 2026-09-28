"""P0 정제 — 실제 VOU 기사 4건으로 검증한다.

기사가 두 계열이다.
  보도자료 요약형  합쇼체, 헤더·이미지 없음        (교육교부금, 직무발명)
  취재 기사형      평서체, CMS 헤더·이미지·캡션    (종말시계, 트로이카)
둘 다 통과해야 한다.
"""

from datetime import date
from pathlib import Path

import pytest

from ax_podcast.stages.p0_ingest import parse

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
