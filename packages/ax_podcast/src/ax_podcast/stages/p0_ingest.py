"""P0 — 자료 정제.

입력은 **붙여넣은 기사 텍스트**다. 방송국 담당자가 기사 본문을 복사해서
붙여넣고, 제목과 발행일을 같이 입력한다. 붙여넣기 하나가 기사 하나다.

그래서 이 단계는 파싱이 아니라 정제다.
  - PDF 텍스트 추출 없음 (다단 레이아웃 문제 없음)
  - 기사 경계 분할 없음 (1붙여넣기 = 1기사)
  - 크롤링 없음

대신 해야 하는 것

1. 붙여넣기 오염 제거
   기자 바이라인, 사진 캡션, `무단전재 및 재배포 금지`, 관련기사 링크,
   구독 안내 등이 같이 딸려온다. **이게 팩트카드로 들어가면 J1은 못 잡는다**
   — 카드와 대본이 일치하기 때문이다. 닫힌 세계 원칙의 구멍이 여기로 열린다.
   결정론적 필터로 충분한 종류이므로 코드가 막는다.

2. 발행일 확보
   상대 날짜를 코드가 계산하려면 기준점이 필요하다 (text/dates.py).
   붙여넣기에는 발행일이 없으므로 사용자가 입력한다.
   비어 있으면 방송일로 가정하되 리포트에 남긴다 — 지난주 기사를 오늘 방송에
   넣으면 `지난 22일`이 틀리게 계산되기 때문이다.

3. 문장 분할
   SourceUnit 을 만든다. 팩트카드가 이 id를 가리키고,
   검토 화면이 '이 문장의 근거'를 보여줄 때 되짚어 올라가는 종점이다.
"""

from __future__ import annotations

import re
from datetime import date

from ..contracts import Article, Source, SourceUnit

#: 붙여넣기에 딸려오는 잡음. 한 줄 전체가 이 패턴이면 버린다.
NOISE_LINE = re.compile(
    r"^\s*(?:"
    r"무단\s*전재|재배포\s*금지|저작권자|ⓒ|©"
    r"|\[?사진\s*=|\[?사진제공|\[?자료\s*=|사진\s*출처"
    r"|관련\s*기사|이전\s*기사|다음\s*기사"
    r"|구독하기|공유하기|댓글"
    r"|기자\s*=|/?\s*\S+\s*기자\s*$"
    r"|[\w.\-]+@[\w.\-]+"          # 기자 이메일 단독 줄
    r")",
    re.IGNORECASE,
)

#: 본문 끝에 붙는 바이라인. `홍길동 기자 hong@khu.ac.kr`
BYLINE_TAIL = re.compile(r"\n[^\n]{0,40}기자[^\n]{0,60}$")


def clean(text: str) -> tuple[str, list[str]]:
    """붙여넣기 오염을 제거한다. (정제된 본문, 버린 줄) 을 돌려준다.

    버린 줄을 같이 돌려주는 이유: 잘못 버렸는지 리포트에서 확인할 수 있어야 한다.
    조용히 지우면 기사 내용이 사라져도 아무도 모른다.
    """
    kept: list[str] = []
    dropped: list[str] = []
    for line in text.splitlines():
        (dropped if NOISE_LINE.match(line) else kept).append(line)

    body = "\n".join(kept).strip()
    body = BYLINE_TAIL.sub("", body).strip()
    # 붙여넣기에서 흔한 과다 줄바꿈 정리
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body, [d for d in dropped if d.strip()]


def split_units(article_ref: str, body: str) -> list[SourceUnit]:
    """문장 단위로 쪼갠다. 팩트카드가 가리킬 최소 단위."""
    raise NotImplementedError("문장 분할 — 한국어 문장 경계 규칙 확정 후")


def ingest(
    source: Source,
    *,
    article_ref: str,
    title: str,
    body: str,
    published_at: date | None,
    broadcast_date: date,
) -> Article:
    """붙여넣은 기사 하나를 Article로 만든다.

    Args:
        title: 별도로 입력받는다. 붙여넣기만으로는 제목 경계를 알 수 없고,
            topic_label이 제목 단어에서만 나오도록 설계돼 있다 (p4_merge.md 6장).
        published_at: 없으면 broadcast_date로 가정하고 경고를 남긴다.
    """
    raise NotImplementedError("P0")
