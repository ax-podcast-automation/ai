"""LLM 응답에서 JSON 건지기.

JSON만 내라고 지시해도 포장이 붙어 온다. 판정 하나를 버리면 캘리브레이션 표본이
그만큼 줄어들므로, 건질 수 있는 포장은 건지고 아닌 것은 **원문을 담아** 실패시킨다.
여기 있는 사례는 전부 실제 모델 응답에서 나온 것이다.
"""

from __future__ import annotations

import pytest

from ax_podcast.text.jsonish import parse_object


def test_plain_object():
    assert parse_object('{"score": 3}') == {"score": 3}


def test_code_fence_and_chatter_are_stripped():
    raw = '네, 판정 결과입니다.\n```json\n{"score": 4, "comment": "자연스럽다"}\n```'
    assert parse_object(raw) == {"score": 4, "comment": "자연스럽다"}


def test_single_object_wrapped_in_a_list_is_unwrapped():
    """실측 — J2 자연스러움 판정이 `[{...}]` 로 왔다. 설명을 덧붙이는 것과 같은 포장이다."""
    assert parse_object('[{"score": 3, "comment": "무난하다"}]') == {
        "score": 3,
        "comment": "무난하다",
    }


def test_several_objects_fail_loudly():
    """어느 것이 답인지 코드가 정할 수 없다. 조용히 첫 번째를 고르면 틀린 판정이 섞인다."""
    with pytest.raises(ValueError, match="JSON 객체가 아닙니다"):
        parse_object('[{"score": 1}, {"score": 5}]')


def test_braces_inside_strings_do_not_confuse_the_scanner():
    raw = '설명\n{"comment": "괄호 { 가 들어간 문장", "score": 2}\n끝'
    assert parse_object(raw) == {"comment": "괄호 { 가 들어간 문장", "score": 2}


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("판정할 수 없습니다", "JSON을 찾을 수 없습니다"),
        ('{"cards": [{"text": "잘린', "JSON이 닫히지 않았습니다"),
        ('"그냥 문자열"', "JSON 객체가 아닙니다"),
    ],
)
def test_failures_carry_the_original_text(raw: str, message: str):
    """무엇이 왔는지 모르면 프롬프트를 고칠 수 없다."""
    with pytest.raises(ValueError) as e:
        parse_object(raw)
    assert message in str(e.value)
    assert raw[:20] in str(e.value)
