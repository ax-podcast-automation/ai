"""결정론적 대본 검사.

정답이 결정론적으로 알려진 오류는 LLM에게 묻지 않는다.
여기 있는 것들은 전부 코드가 판정하며, Judge는 판단이 필요한 것만 본다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HANJA = re.compile(r"[一-鿿]")
DOUBLE_QUOTE = re.compile(r"[\"“”]")
# 인물 축약형: 성 한 글자 + 공백 + 직함 (`양 교수`, `김 장관`)
SHORT_NAME = re.compile(r"(?<![가-힣])([가-힣])\s+(교수|장관|대표|의원|총장|회장|사장|국장|처장|위원장|연구원|부장|차관)")
# 풀네임: 이름 2~4자 + 공백 + 직함
FULL_NAME = re.compile(r"([가-힣]{2,4})\s+(교수|장관|대표|의원|총장|회장|사장|국장|처장|위원장|연구원|부장|차관)")


@dataclass(frozen=True)
class Finding:
    code: str
    turn_uid: str
    detail: str


def check_charset(turn_uid: str, text: str) -> list[Finding]:
    """한자 누수. 생성 모델이 흘리는 문자로, TTS가 읽지 못한다."""
    hits = HANJA.findall(text)
    if not hits:
        return []
    return [Finding("CHARSET_HANJA", turn_uid, f"한자 {len(hits)}자: {''.join(hits)}")]


def check_quote_style(turn_uid: str, text: str) -> list[Finding]:
    """직접 인용은 작은따옴표로 통일한다. 큰따옴표는 QUOTE_ALTERED 대조를 흐린다."""
    if DOUBLE_QUOTE.search(text):
        return [Finding("QUOTE_STYLE", turn_uid, "큰따옴표 사용")]
    return []


def check_name_introduction(turns: list[tuple[str, str]]) -> list[Finding]:
    """인물 축약형이 풀네임보다 먼저 나오면 청취자가 맥락을 잃는다.

    Args:
        turns: [(turn_uid, text)] — 방송 순서대로.
    """
    seen: set[str] = set()
    findings: list[Finding] = []
    for uid, text in turns:
        for name, title in FULL_NAME.findall(text):
            seen.add(name[0])
        for surname, title in SHORT_NAME.findall(text):
            if surname not in seen:
                findings.append(
                    Finding(
                        "NAME_NOT_INTRODUCED",
                        uid,
                        f"`{surname} {title}` 앞에 풀네임 소개가 없음",
                    )
                )
    return findings


def check_bridge_not_question(turn_uid: str, text: str) -> list[Finding]:
    """브릿지의 recap/bridge 파트는 질문으로 끝나지 않는다.

    질문은 headline 다음의 question 파트가 담당한다 (P3 소관).
    """
    if text.rstrip().endswith("?"):
        return [Finding("BRIDGE_ENDS_QUESTION", turn_uid, "브릿지가 물음표로 끝남")]
    return []


def check_no_causal_bridge(turn_uid: str, text: str) -> list[Finding]:
    """두 꼭지 사이 인과관계 주장 금지.

    원문에 없는 연결 논리를 앵커가 창작하는 것은 미묘한 FABRICATION이다.
    허용: 전환(한편), 대비(반면), 범위 확장(~뿐만 아니라).
    """
    causal = ["때문에", "로 이어지면서", "으로 이어지면서", "이해하려면", "그 결과"]
    hits = [c for c in causal if c in text]
    if hits:
        return [Finding("BRIDGE_CAUSAL", turn_uid, f"인과 표현: {', '.join(hits)}")]
    return []
