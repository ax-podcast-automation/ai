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
from typing import Literal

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


#: 발행일이 어디서 왔는가. 기준일이 틀리면 상대 날짜가 전부 틀어지므로 출처를 남긴다.
DateSource = Literal["header", "user", "assumed_broadcast"]


@dataclass
class IngestReport:
    """P0 수용 결과. Article 계약에 자리가 없는 것들을 여기 담는다.

    소제목이 대표적이다. 기자가 이미 기사를 섹션으로 나눠둔 것이고 P2 아웃라인의
    힌트인데, `Article`에는 필드가 없다. 계약을 늘리지 않고 리포트로 들고 나간다.
    """

    article_ref: str
    date_source: DateSource
    #: 이 기사의 상대 날짜 계산에 실제로 쓰일 기준일.
    resolved_date: date
    unit_count: int
    subheadings: list[str] = field(default_factory=list)
    editors_note: str | None = None
    dropped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def date_is_assumed(self) -> bool:
        """True면 상대 날짜 표현을 믿을 수 없다. 사용자에게 알려야 한다."""
        return self.date_source == "assumed_broadcast"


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


# ── 문장 분할 ─────────────────────────────────────────────────────────

#: 종결부호. `…`는 넣지 않는다 — 줄임표는 종결이 아니다.
TERMINATORS = ".!?"

#: 종결 뒤에 따라붙어 그 문장에 속하는 문자들.
CLOSERS = "\"'“”‘’)]》】〉"

#: 짝이 같은 모양인 따옴표. 열고 닫기를 토글로 센다.
STRAIGHT_QUOTES = {'"': "straight_double", "'": "straight_single"}

#: 짝이 다른 모양인 따옴표·괄호. 깊이로 센다.
NESTING = {
    "“": ("smart_double", +1),
    "”": ("smart_double", -1),
    "‘": ("smart_single", +1),
    "’": ("smart_single", -1),
    "(": ("paren", +1),
    ")": ("paren", -1),
    "[": ("paren", +1),
    "]": ("paren", -1),
    "【": ("paren", +1),
    "】": ("paren", -1),
    "（": ("paren", +1),
    "）": ("paren", -1),
}


class _Scanner:
    """한 줄을 훑으며 지금 따옴표·괄호 안에 있는지를 추적한다."""

    def __init__(self, line: str) -> None:
        self.depth = {"smart_double": 0, "smart_single": 0, "paren": 0}
        self.toggled = {"straight_double": False, "straight_single": False}
        # 직선 따옴표는 여는 모양과 닫는 모양이 같다. 짝이 홀수면 추적을 포기한다 —
        # 잘못 추적하면 줄 전체가 인용 안으로 들어가 한 문장이 되어버린다.
        # 과하게 쪼개는 쪽이 통째로 묶는 쪽보다 복구 가능하다.
        self.track = {key: line.count(ch) % 2 == 0 for ch, key in STRAIGHT_QUOTES.items()}

    def feed(self, ch: str) -> None:
        if key := STRAIGHT_QUOTES.get(ch):
            if self.track[key]:
                self.toggled[key] = not self.toggled[key]
            return
        if ch in NESTING:
            key, delta = NESTING[ch]
            self.depth[key] = max(0, self.depth[key] + delta)

    @property
    def in_quote(self) -> bool:
        return (
            self.depth["smart_double"] > 0
            or self.depth["smart_single"] > 0
            or any(self.toggled.values())
        )

    @property
    def in_paren(self) -> bool:
        return self.depth["paren"] > 0

    def closes_quote_at(self, line: str, start: int) -> int | None:
        """start부터 닫는 부호를 삼켰을 때 인용이 완전히 닫히는 위치.

        닫히지 않으면 None. `“…이다.”`는 닫히고 `“…이다. 그리고`는 닫히지 않는다.
        상태를 복제해서 훑으므로 판단만 하고 실제 추적은 건드리지 않는다.
        """
        probe = _Scanner.__new__(_Scanner)
        probe.depth = dict(self.depth)
        probe.toggled = dict(self.toggled)
        probe.track = dict(self.track)

        i = start
        while i < len(line) and line[i] in CLOSERS:
            probe.feed(line[i])
            i += 1
            if not probe.in_quote:
                return i
        return None


def _is_decimal_point(line: str, i: int) -> bool:
    """숫자 사이의 마침표 — `20.7%`, `2026.09.24`. 종결이 아니다."""
    return (
        line[i] == "."
        and i > 0
        and line[i - 1].isdigit()
        and i + 1 < len(line)
        and line[i + 1].isdigit()
    )


def _ellipsis_end(line: str, i: int) -> int | None:
    """점이 둘 이상 이어지면 줄임표다. 그 끝 위치를 돌려준다.

    `돌아온...` 을 문장 셋으로 세지 않기 위한 규칙이다.
    """
    if line[i] != ".":
        return None
    j = i
    while j < len(line) and line[j] == ".":
        j += 1
    return j if j - i >= 2 else None


def _ends_sentence_at(line: str, j: int) -> bool:
    """j에서 문장이 끝나는가 — 줄끝이거나 공백이 와야 한다.

    공백 요구가 `20.7%`·`A.B` 같은 비종결을 걸러내는 마지막 그물이다.
    """
    return j >= len(line) or line[j].isspace()


def _split_line(line: str) -> list[str]:
    """한 줄을 문장들로 쪼갠다. 줄바꿈 경계는 호출부가 이미 처리했다."""
    scanner = _Scanner(line)
    out: list[str] = []
    start = 0
    i = 0

    while i < len(line):
        ch = line[i]

        if ch in TERMINATORS:
            if _is_decimal_point(line, i):
                i += 1
                continue
            if (end := _ellipsis_end(line, i)) is not None:
                i = end
                continue

            if scanner.in_paren:
                # 괄호 안. 괄호는 문장의 부속이므로 안에서 끊지 않는다.
                scanner.feed(ch)
                i += 1
                continue

            if scanner.in_quote:
                # 인용 안의 마침표. 인용이 곧바로 닫히고 뒤에 공백이 오면 거기서
                # 문장이 끝난다. 조사가 붙으면(`”고`, `”며`) 서술어가 아직 안 나왔다.
                closed = scanner.closes_quote_at(line, i + 1)
                if closed is not None and _ends_sentence_at(line, closed):
                    out.append(line[start:closed].strip())
                    for c in line[i:closed]:
                        scanner.feed(c)
                    start = i = closed
                    continue
                scanner.feed(ch)
                i += 1
                continue

            # 바깥의 종결부호. 뒤따르는 종결·닫는 부호까지 이 문장에 넣는다.
            j = i + 1
            while j < len(line) and line[j] in TERMINATORS:
                j += 1
            while j < len(line) and line[j] in CLOSERS:
                j += 1
            if _ends_sentence_at(line, j):
                out.append(line[start:j].strip())
                for c in line[i:j]:
                    scanner.feed(c)
                start = i = j
                continue

        scanner.feed(ch)
        i += 1

    if tail := line[start:].strip():
        out.append(tail)
    return [s for s in out if s]


def split_units(article_ref: str, body: str) -> list[SourceUnit]:
    """문장 단위로 쪼갠다. 팩트카드가 가리킬 최소 단위.

    종결부호 하나로 자르면 실기사 4건에서 전부 깨진다. 예외마다 이유가 다르므로
    규칙도 따로 둔다 — 정규식 하나로 합치면 어느 규칙이 무엇을 막는지 알 수 없고,
    기사가 늘어날 때 고칠 수가 없다.

        20.7%                      소수점. 숫자 사이의 마침표는 종결이 아니다
        3년만에 돌아온...            줄임표. 점 여러 개를 문장 셋으로 세면 안 된다
        김태욱(응용영어통번역학 2020)  괄호 안. 학번·연도에 마침표가 들어올 수 있다
        “…시간이다.”                인용 안의 마침표. 인용은 한 문장으로 둔다
        “…필요하다”고 말했다.        닫는 따옴표 뒤 조사. 여기서 끊으면 서술어가 떨어진다

    마지막 둘이 핵심이다. `”` 뒤에 조사(`고` `며` `라고`)가 붙으면 문장이 이어지고,
    공백이나 줄끝이 오면 거기서 끝난다. 실기사에서 `”` 뒤에 오는 것을 전수 확인한
    결과가 그 두 갈래였다.
    """
    sentences: list[str] = []
    # 줄바꿈은 무조건 경계다. 단락과 불릿 줄이 섞여 있어 종결부호 없이 끝나는 줄이 있다.
    for line in body.splitlines():
        if stripped := line.strip():
            sentences.extend(_split_line(stripped))

    return [
        SourceUnit(unit_id=f"{article_ref}.U{i:03d}", text=text, order=i)
        for i, text in enumerate(sentences, start=1)
    ]


def ingest(
    parsed: ParsedArticle,
    *,
    article_ref: str,
    source_id: str,
    order: int,
    broadcast_date: date,
    published_at_override: date | None = None,
) -> tuple[Article, IngestReport]:
    """정제된 기사를 Article로 만든다.

    발행일이 기준점이다. 틀리면 `text/dates.py`가 계산하는 상대 표현이 전부 틀어지고
    청취자는 다른 날짜로 알아듣는다(레퍼런스 A-1). 그래서 어느 경로로 정해졌는지를
    리포트에 남긴다 — 조용히 방송일로 가정하면 그 오류를 아무도 보지 못한다.

        헤더에 있음      header
        사용자가 입력    user
        둘 다 없음       assumed_broadcast + 경고

    마지막 경우에 `published_at`을 채우지 않는 것은 의도다. 채우면 "발행일을 안다"와
    "방송일로 가정했다"가 구별되지 않는다. 계약(`Article.published_at`)과
    `p1_facts.verify()`가 None을 방송일 폴백으로 처리한다.

    Args:
        published_at_override: 헤더에 발행일이 없을 때 사용자가 입력한 값.

    Returns:
        (Article, IngestReport). 리포트가 버린 줄과 소제목을 같이 들고 나온다 —
        소제목은 Article 계약에 자리가 없지만 P2 아웃라인의 힌트라 버리지 않는다.
    """
    warnings: list[str] = []

    if parsed.published_at is not None:
        published: date | None = parsed.published_at
        date_source: DateSource = "header"
        # 헤더와 사용자 입력이 다르면 한쪽이 틀렸다. 헤더를 쓰되 알린다.
        if published_at_override and published_at_override != parsed.published_at:
            warnings.append(
                f"헤더 발행일({parsed.published_at})과 입력값({published_at_override})이 "
                "다릅니다. 헤더를 사용했습니다."
            )
    elif published_at_override is not None:
        published, date_source = published_at_override, "user"
    else:
        published, date_source = None, "assumed_broadcast"
        warnings.append(
            f"발행일을 알 수 없어 방송일({broadcast_date})로 가정했습니다. "
            "기사의 상대 날짜 표현이 어긋날 수 있습니다."
        )

    units = split_units(article_ref, parsed.body)
    if not units:
        warnings.append("본문에서 문장을 찾지 못했습니다. 정제가 과했는지 확인하십시오.")

    article = Article(
        article_ref=article_ref,
        source_id=source_id,
        order=order,
        title=parsed.title,
        body=parsed.body,
        published_at=published,
        units=units,
    )
    report = IngestReport(
        article_ref=article_ref,
        date_source=date_source,
        resolved_date=published or broadcast_date,
        unit_count=len(units),
        subheadings=list(parsed.subheadings),
        editors_note=parsed.editors_note,
        dropped=list(parsed.dropped),
        warnings=warnings,
    )
    return article, report
