"""P0 — 자료 정제.

입력은 **붙여넣은 기사 텍스트**다. CMS 화면에서 그대로 복사하므로
제목·기자명·발행일·조회수 헤더와 이미지 파일명·사진 캡션이 같이 딸려온다.
붙여넣기 하나가 기사 하나다.

그래서 이 단계는 파싱이 아니라 정제다. PDF 텍스트 추출도, 기사 경계 분할도,
크롤링도 없다. 대신 아래를 한다.

1. 메타 헤더 분리
   제목 / 기자명 / 발행일 / 조회수. **발행일이 여기 있으면 사용자 입력이 불필요하다.**
   상대 날짜를 코드가 계산하려면 기준점이 필요한데(text/dates.py),
   기사 본문에 `지난 8월 21일` 같은 작성일 기준 표현이 실제로 들어 있다.

2. 오염 제거
   이미지 파일명, 사진 캡션, 지역 태그. 실물에서 확인된 형태만 잡는다.

   ⚠️ `▲`는 캡션 마커이면서 본문 불릿이기도 하다.
      캡션    `▲ 지난 21일, 학생들이 ... (사진=오채원 기자)`
      본문 불릿 `학생들은 ▲지속 가능한 축제 재정 모델 구축 ▲지역문화 기반 ...`
      `▲`만 보고 버리면 본문이 날아간다. `(사진=` 을 기준으로 가른다.

   ⚠️ 이미지 파일명이 캡션과 줄바꿈 없이 붙어 오는 경우가 있다.
      라인 단위가 아니라 문자열 치환으로 제거한다.

3. 소제목 수집
   기자가 이미 기사를 섹션으로 나눠놨다. 버리지 않고 P2 아웃라인 힌트로 넘긴다.

4. 편집자주 분리
   `#`로 시작하는 취재 배경. 본문 사실이 아니므로 팩트카드로 만들지 않되,
   lead_summary 재료로는 쓸 수 있다.

오염이 팩트카드로 들어가면 J1은 잡지 못한다 — 카드와 대본이 일치하기 때문이다.
닫힌 세계 원칙의 구멍이 여기로 열리므로 결정론적으로 막는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from ..contracts import Article, SourceUnit

#: 제목 접두 태그. `[뉴스]`, `[보도]`, `[기획]` …
TITLE_TAG = re.compile(r"^\s*\[[^\]]{1,10}\]\s*")

#: 본문 첫머리 지역 태그. `【서울】`, `【국제】`
REGION_TAG = re.compile(r"^\s*【[^】]{1,10}】\s*")

#: CMS 이미지 파일명. 캡션과 붙어 올 수 있어 라인이 아니라 문자열에서 지운다.
IMAGE_FILE = re.compile(r"[0-9a-f]{16,}_\d+_\d+\.(?:jpe?g|png|gif)", re.IGNORECASE)

#: 헤더의 발행일. `2026-09-24`
HEADER_DATE = re.compile(r"^\s*(\d{4})[-.](\d{1,2})[-.](\d{1,2})\s*$")

#: 헤더의 조회수. `hit 119`
HEADER_HIT = re.compile(r"^\s*(?:hit|조회)\s*[:\s]?\s*\d+\s*$", re.IGNORECASE)

#: 헤더의 기자명. 짧고 문장부호가 없는 한글 이름 한 줄.
HEADER_REPORTER = re.compile(r"^\s*[가-힣]{2,4}\s*(?:기자)?\s*$")

#: 사진 캡션. `▲`로 시작하든 아니든 사진 출처 표기를 포함하면 캡션이다.
#: `(사진=오채원 기자)` / `[사진 = 교육부 제공]` / `(자료: 산업부)`
CAPTION = re.compile(r"[(\[]\s*(?:사진|자료|그래픽|영상)\s*[=:]")

#: 그 밖의 잡음 줄. 실물에는 없었으나 복사 방식에 따라 딸려올 수 있는 안전망.
NOISE_LINE = re.compile(
    r"^\s*(?:"
    r"무단\s*전재|재배포\s*금지|저작권자|ⓒ|©"
    r"|관련\s*기사|이전\s*기사|다음\s*기사"
    r"|구독하기|공유하기|댓글\s*\d*"
    r"|[\w.\-]+@[\w.\-]+\s*$"
    r")",
    re.IGNORECASE,
)

#: 소제목. 짧고 종결어미가 없는 독립 줄.
SENTENCE_END = re.compile(r"(?:다|요|죠|까|나)[.!?]\s*$|[.!?]\s*$")


@dataclass
class ParsedArticle:
    """정제 결과. 버린 것을 같이 들고 다니는 게 중요하다.

    조용히 지우면 기사 내용이 사라져도 아무도 모른다.
    """

    title: str
    body: str
    reporter: str | None = None
    published_at: date | None = None
    editors_note: str | None = None
    #: 기자가 나눠둔 섹션 제목. P2 아웃라인 힌트.
    subheadings: list[str] = field(default_factory=list)
    #: 버린 줄. 리포트에서 잘못 버렸는지 확인한다.
    dropped: list[str] = field(default_factory=list)

    @property
    def has_publish_date(self) -> bool:
        """False면 사용자에게 발행일을 물어야 한다."""
        return self.published_at is not None


def _split_header(lines: list[str]) -> tuple[str, str | None, date | None, int]:
    """앞부분의 메타 헤더를 뜯어낸다. (제목, 기자명, 발행일, 본문 시작 줄) 을 돌려준다."""
    title = TITLE_TAG.sub("", lines[0]).strip() if lines else ""
    reporter: str | None = None
    published: date | None = None

    i = 1
    # 헤더는 제목 바로 뒤 몇 줄에만 온다. 본문까지 훑지 않는다.
    for line in lines[1:6]:
        if not line.strip():
            i += 1
            continue
        if m := HEADER_DATE.match(line):
            published = date(int(m[1]), int(m[2]), int(m[3]))
        elif HEADER_HIT.match(line):
            pass
        elif reporter is None and published is None and HEADER_REPORTER.match(line):
            reporter = line.strip().removesuffix("기자").strip()
        else:
            break
        i += 1

    return title, reporter, published, i


def _is_subheading(line: str) -> bool:
    """소제목인가 — 짧고 종결어미가 없는 독립 줄."""
    s = line.strip().strip("“”‘’\"'")
    return bool(s) and len(s) <= 40 and not SENTENCE_END.search(s)


def parse(raw: str) -> ParsedArticle:
    """붙여넣은 원문에서 메타·오염·소제목을 분리한다."""
    raw = IMAGE_FILE.sub("", raw)  # 캡션과 붙어 있을 수 있으므로 먼저 지운다
    lines = raw.splitlines()
    if not lines:
        return ParsedArticle(title="", body="")

    title, reporter, published, start = _split_header(lines)

    kept: list[str] = []
    dropped: list[str] = []
    subheadings: list[str] = []
    editors_note: str | None = None

    for line in lines[start:]:
        s = line.strip()
        if not s:
            kept.append("")
            continue
        if CAPTION.search(s) or NOISE_LINE.match(s):
            dropped.append(s)
            continue
        if s.startswith("#") and editors_note is None:
            editors_note = s.lstrip("#").strip()
            continue
        if _is_subheading(s):
            subheadings.append(s.strip("“”‘’\"'"))
            continue
        kept.append(REGION_TAG.sub("", s))

    body = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return ParsedArticle(
        title=title,
        body=body,
        reporter=reporter,
        published_at=published,
        editors_note=editors_note,
        subheadings=subheadings,
        dropped=dropped,
    )


def clean(text: str) -> tuple[str, list[str]]:
    """본문만 정제한다. (정제된 본문, 버린 줄)"""
    p = parse("제목\n" + text)
    return p.body, p.dropped


def split_units(article_ref: str, body: str) -> list[SourceUnit]:
    """문장 단위로 쪼갠다. 팩트카드가 가리킬 최소 단위.

    한국어 문장 경계는 `다.` 종결이 기본이나 예외가 많다.
      - 직접 인용 안의 마침표  `"...필요하다"고 말했다.`
      - 숫자 소수점            `20.7%`
      - 줄임표                 `...`
    """
    raise NotImplementedError("문장 분할 — 인용·소수점 예외 규칙 확정 후")


def ingest(
    parsed: ParsedArticle,
    *,
    article_ref: str,
    source_id: str,
    order: int,
    broadcast_date: date,
    published_at_override: date | None = None,
) -> Article:
    """정제된 기사를 Article로 만든다.

    Args:
        published_at_override: 헤더에 발행일이 없을 때 사용자가 입력한 값.
            둘 다 없으면 방송일로 가정하고 경고를 남긴다.
    """
    raise NotImplementedError("P0 — split_units 완성 후")
