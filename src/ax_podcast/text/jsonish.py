"""LLM이 돌려준 텍스트에서 JSON을 건진다.

JSON만 내라고 지시해도 설명이나 코드펜스가 붙어 올 때가 있다. 프리필로 강제하는
수법은 현행 모델에서 거부되므로, 받은 뒤 건지는 쪽이 유일한 방어선이다.

판정 하나를 버리면 캘리브레이션 라벨링 표본이 그만큼 줄어든다. 그래서 한 번 더
건져보고, 그래도 안 되면 **원문을 담아서** 실패시킨다 — 무엇이 왔는지 모르면
프롬프트를 고칠 수 없다.
"""

from __future__ import annotations

import json


def parse_object(text: str) -> dict:
    """첫 JSON 객체를 돌려준다. 중괄호 깊이를 세어 끝을 찾는다."""
    text = text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        pass
    else:
        if isinstance(parsed, dict):
            return parsed
        # 객체 하나를 리스트로 감싸 오는 모델이 있다. 설명을 덧붙이는 것과 같은 종류의
        # 포장이므로 벗긴다 — 실측에서 J2 자연스러움 판정이 `[{...}]` 로 왔다.
        if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
            return parsed[0]
        # 여럿이면 어느 것이 답인지 코드가 정할 수 없다. 조용히 첫 번째를 고르지 않는다.
        raise ValueError(
            f"JSON 객체가 아닙니다: {type(parsed).__name__} — {text[:200]!r}"
        )

    start = text.find("{")
    if start == -1:
        raise ValueError(f"JSON을 찾을 수 없습니다: {text[:200]!r}")

    depth = 0
    in_string = False
    escaped = False
    for i, ch in enumerate(text[start:], start=start):
        # 문자열 안의 중괄호를 세면 깊이가 어긋난다.
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])

    raise ValueError(f"JSON이 닫히지 않았습니다: {text[:200]!r}")
