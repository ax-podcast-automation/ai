"""인물 표기 정리 — 결정론.

교내 기사에는 방송에 그대로 내보낼 수 없는 표기가 있다.

    김태욱(응용영어통번역학 2020) 고운위 위원장
      → TTS가 학번을 `이천이십`으로 읽는다. 방송이 망가진다.
      → 약어 `고운위`도 청취자가 모른다.
      → 방송용:  고황대회운영위원회 김태욱 위원장

    송재룡(사회학) 특임교수
      → 괄호 안이 학과. 방송에서는 뺀다.
      → 방송용:  송재룡 특임교수

약어는 기사 본문이 스스로 풀어준다. `고황대회운영위원회(고운위)` 같은 정의 패턴을
기사에서 긁어 매핑을 만든다. 기사에 없으면 약어를 그대로 두고 리포트에 남긴다
— 멋대로 풀면 그게 FABRICATION이다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: 괄호 안 소속/학번. `(응용영어통번역학 2020)` `(사회학)` `(경영학 2025)`
PAREN_AFFILIATION = re.compile(r"\(\s*[^)]{1,30}?\s*(?:\d{4})?\s*\)")

#: 본문이 스스로 풀어주는 약어 정의. `고황대회운영위원회(고운위)`
ABBREV_DEF = re.compile(r"([가-힣A-Za-z]{4,30})\(([가-힣A-Za-z]{2,10})\)")

#: 직함. 첫 언급 풀네임 검사(text.checks)와 같은 목록을 쓴다.
TITLES = (
    "교수|장관|대표|의원|총장|부총장|회장|사장|국장|처장|위원장|위원|"
    "연구원|부장|차관|구청장|의장|단장|본부장|사무총장|CEO|씨"
)
PERSON = re.compile(rf"([가-힣]{{2,4}})\s*(?:\([^)]*\))?\s*([가-힣A-Za-z·\s]{{0,20}}?)\s*({TITLES})")


@dataclass(frozen=True)
class Person:
    """방송에 나갈 인물 표기."""

    name: str
    title: str
    affiliation: str | None = None

    def full(self) -> str:
        """첫 언급용. `고황대회운영위원회 김태욱 위원장`"""
        parts = [p for p in (self.affiliation, self.name, self.title) if p]
        return " ".join(parts)

    def short(self) -> str:
        """이후 언급용. `김 위원장`"""
        return f"{self.name[0]} {self.title}"


def abbreviations(article_text: str) -> dict[str, str]:
    """기사가 스스로 풀어준 약어만 모은다.

    >>> abbreviations("우리학교 고황대회운영위원회(고운위)는")
    {'고운위': '고황대회운영위원회'}
    """
    out: dict[str, str] = {}
    for full, abbr in ABBREV_DEF.findall(article_text):
        if abbr != full and abbr not in out:
            out[abbr] = full
    return out


def strip_affiliation_paren(text: str) -> str:
    """괄호 안 학과·학번을 뗀다.

    >>> strip_affiliation_paren("김태욱(응용영어통번역학 2020) 고운위 위원장")
    '김태욱 고운위 위원장'
    """
    return re.sub(r"\s{2,}", " ", PAREN_AFFILIATION.sub("", text)).strip()


def broadcast_name(raw: str, abbrev_map: dict[str, str] | None = None) -> Person | None:
    """원문 인물 표기를 방송용으로 바꾼다.

    약어는 abbrev_map에 있을 때만 푼다. 없으면 그대로 둔다 — 멋대로 푸는 것은
    팩트카드에 없는 정보를 넣는 것이고, J1은 그걸 잡지 못한다.

    >>> m = {"고운위": "고황대회운영위원회"}
    >>> broadcast_name("김태욱(응용영어통번역학 2020) 고운위 위원장", m).full()
    '고황대회운영위원회 김태욱 위원장'
    >>> broadcast_name("송재룡(사회학) 특임교수").full()
    '송재룡 특임교수'
    """
    cleaned = strip_affiliation_paren(raw)
    m = PERSON.search(cleaned)
    if not m:
        return None

    name, middle, title = m[1], m[2].strip(), m[3]
    # 이름 앞에 붙은 소속 (`하버드대학교 아비 로브 석좌교수`)
    prefix = cleaned[: m.start(1)].strip()
    affiliation = " ".join(p for p in (prefix, middle) if p).strip() or None

    if affiliation and (abbrev_map := abbrev_map or {}):
        for abbr, full in abbrev_map.items():
            affiliation = affiliation.replace(abbr, full)

    # `특임`, `석좌` 같은 수식어는 직함에 붙여 읽는다
    if affiliation and affiliation.endswith(("특임", "석좌", "명예", "객원")):
        title = affiliation[-2:] + title
        affiliation = affiliation[:-2].strip() or None

    return Person(name=name, title=title, affiliation=affiliation)


def unresolved_abbreviations(text: str, abbrev_map: dict[str, str]) -> list[str]:
    """기사가 풀어주지 않은 약어 후보. 리포트로 남긴다."""
    candidates = re.findall(r"(?<![가-힣])([가-힣]{2,4}(?:위|회|처|청|부|원|단))(?=\s)", text)
    return sorted({c for c in candidates if c not in abbrev_map and len(c) <= 4})
