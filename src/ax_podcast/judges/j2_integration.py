"""J2 — 통합 검증.

J1까지 통과한 문장은 전부 검증을 받았다. 그런데 P4b가 브릿지를 새로 만들면서
아무도 본 적 없는 문장이 대본에 섞인다. J2의 존재 이유는 그 하나다.

  G  브릿지 근거 이탈    → 하드 게이트 (origin == P4b 인 part만)
  N  자연스러움 1~5      → 리포트
  C1 표현 반복 / C2 길이 → 코드 리포트

검증 방법이 J1과 다르다. J2는 입력 설계가 위반을 구조적으로 억제하므로
표본이 작고 위반율이 낮아 Kappa가 무너진다(유병률 역설).
대신 주입 위반 검출률로 잰다. 게이트마다 발생률이 다르므로 검증 방법도 다르다.

쪼개지 않는다
------------
브릿지의 닫힌 세계는 문장 서너 개다. 직전 리포터 발언 하나와 다음 기사 이름 한 줄이
전부다. 이렇게 좁은 대상을 위반 유형별로 나누면 문항 수만 늘고 판정 품질은 안 오른다.
한 문항으로 묻고, FAIL일 때 어느 부분이 문제였는지 인용하게 한다. J1이 문항을 셋으로
나눈 것과 반대 결정이고, 이유는 판정 대상의 크기다.

게이트는 하나, 나머지는 리포트
----------------------------
막는 것은 사실 근거성 하나뿐이다. 자연스러움·반복·길이는 기준선이 불명확해서
게이트로 세우면 오탐이 재시도 루프를 태운다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .. import prompts
from ..contracts import EpisodeScript, Part, Segment, Turn
from ..providers import LLMProvider, LLMRequest
from ..text import budget, checks
from ..text.jsonish import parse_object

#: C1 — 같은 n-gram이 서로 다른 꼭지에서 몇 회 이상이면 반복으로 볼 것인가.
#:
#: 설계 문서는 **3회**로 적었다. 그 값은 꼭지 8개(브릿지 7개)를 전제한 것이고,
#: 우리는 꼭지가 2~6개라 브릿지가 1~5개뿐이다. 브릿지마다 같은 리액션을 써도
#: 3회에 도달하는 것이 **구조적으로 불가능**해서 리포트가 영원히 비어 있게 된다.
#:
#: 그래서 꼭지 수에 비례시킨다. 비율 0.4는 설계값을 재현하는 값이다 (8 x 0.4 = 3).
REPEAT_NGRAM = 4
REPEAT_RATIO = 0.4
REPEAT_MINIMUM = 2


def repeat_threshold(segment_count: int, ratio: float = REPEAT_RATIO) -> int:
    """꼭지 수에 맞춘 반복 임계값. 최소 2 — 한 번은 반복이 아니다."""
    return max(REPEAT_MINIMUM, round(segment_count * ratio))

#: C2 — 꼭지 길이가 예산 예상치에서 이 비율 밖이면 리포트.
#:
#: 설계 문서 6장은 `기사당 75초 ± 30초`(공백 제외 266~622자)를 썼으나 그 값은
#: **5분 제품을 전제한 것이라 폐기됐다**(docs/README.md 2번). 길이는 위에서 주지 않고
#: 팩트 밀도에서 유도하므로, 기준도 고정 초가 아니라 `budget` 이 그 꼭지에 대해
#: 예상한 길이여야 한다. 그러지 않으면 팩트가 적어 짧게 나온 꼭지를 매번 때린다.
LENGTH_TOLERANCE = 0.4

#: 자연스러움 점수 범위.
SCORE_RANGE = (1, 5)


@dataclass
class BridgeVerdict:
    """브릿지 하나의 게이트 판정."""

    turn_uid: str
    verdict: str = "PASS"
    span: str | None = None
    explanation: str = ""
    attempt: int = 1
    #: Judge가 대상에 없는 span을 지어냈으면 기각한다. J1과 같은 후처리다.
    rejected_span: bool = False

    def failed(self) -> bool:
        return self.verdict == "FAIL"


@dataclass
class J2Report:
    """게이트 하나와 리포트 셋.

    `run_id | 자연스러움 | J1 재작성 횟수 | G 재생성 횟수` 를 같이 쌓아야
    "J1을 어디까지 조여도 되나"의 근거가 된다. 리포트에 액션이 붙지 않으면
    예쁜 로그일 뿐이고, 그 매핑이 액션이다(설계 문서 5.2).
    """

    episode_id: str
    bridges: list[BridgeVerdict] = field(default_factory=list)
    naturalness: int | None = None
    naturalness_comment: str = ""
    repeated: list[tuple[str, int]] = field(default_factory=list)
    findings: list[checks.Finding] = field(default_factory=list)
    #: 추세 로그용. 호출부가 채운다.
    j1_rewrites: int = 0
    bridge_retries: int = 0
    model: str | None = None
    prompt_digest: str | None = None

    def failed_bridges(self) -> list[str]:
        return [b.turn_uid for b in self.bridges if b.failed()]

    def passed(self) -> bool:
        """게이트는 브릿지 근거성 하나뿐이다."""
        return not self.failed_bridges()

    def trend_row(self) -> dict:
        """축적해서 산점도로 보는 한 줄."""
        return {
            "episode_id": self.episode_id,
            "naturalness": self.naturalness,
            "j1_rewrites": self.j1_rewrites,
            "bridge_retries": self.bridge_retries,
            "repeated_phrases": len(self.repeated),
        }

    def summary(self) -> str:
        bits = [f"브릿지 {len(self.bridges)}개"]
        bits.append("PASS" if self.passed() else f"FAIL ({', '.join(self.failed_bridges())})")
        if self.naturalness is not None:
            bits.append(f"자연스러움 {self.naturalness}/5")
        if self.repeated:
            bits.append(f"반복 표현 {len(self.repeated)}개")
        if self.findings:
            bits.append(f"리포트 {len(self.findings)}건")
        return " · ".join(bits)


# ── 범위 — 아직 아무도 안 본 문장 ────────────────────────────────────


def bridge_parts(turn: Turn) -> list[Part]:
    """이 턴에서 J2가 봐야 할 part. P4b가 만들고 아직 검증되지 않은 것이다.

    turn 수준 `verified_by` 로는 판별할 수 없다 — BRIDGE_Q 는 한 턴 안에 J1이 본
    headline 과 아무도 안 본 recap 이 같이 있다. part 수준 필드가 정본이다
    (architecture.md 3장).
    """
    if not turn.parts:
        return []
    return [
        p
        for p in (turn.parts.recap, turn.parts.bridge)
        if p and p.text.strip() and p.origin == "P4b" and p.verified_by is None
    ]


def targets(script: EpisodeScript) -> list[tuple[Segment, Turn, str]]:
    """(꼭지, 도입 턴, 판정 대상 문자열). 브릿지가 없는 첫 꼭지는 빠진다."""
    out: list[tuple[Segment, Turn, str]] = []
    for segment in script.segments:
        for turn in segment.turns:
            if parts := bridge_parts(turn):
                out.append((segment, turn, " ".join(p.text.strip() for p in parts)))
    return out


# ── G — 근거 이탈 게이트 ─────────────────────────────────────────────


def gate_bridge(
    prev_last_answer: str,
    topic_label: str,
    bridge_text: str,
    provider: LLMProvider,
    *,
    turn_uid: str = "",
    attempt: int = 1,
    prompt_name: str = "j2_gate",
) -> BridgeVerdict:
    """두 자료에 없는 내용이 있으면 FAIL.

    한 문항으로 묻는다. 판정 대상이 문장 서너 개라 유형별로 나눌 이유가 없다.
    """
    prompt = prompts.render(
        prompt_name,
        prev_reporter_turn=prev_last_answer or "(없음)",
        next_topic_label=topic_label or "(없음)",
        bridge_text=bridge_text,
    )
    response = provider.complete(LLMRequest(prompt=prompt, json_mode=True, max_tokens=1024))
    payload = parse_object(response.text)

    verdict = str(payload.get("verdict", "FAIL")).upper()
    if verdict not in ("PASS", "FAIL"):
        # 모르는 값은 통과로 읽지 않는다. 미탐의 비용이 오탐보다 크다.
        verdict = "FAIL"
    span = str(payload.get("span", "")).strip() or None
    result = BridgeVerdict(
        turn_uid=turn_uid,
        verdict=verdict,
        span=span,
        explanation=str(payload.get("explanation", "")).strip(),
        attempt=attempt,
    )

    # span 존재 검증. J1과 같은 후처리다 — Judge가 근거를 지어냈으면 기각한다.
    if result.verdict == "FAIL" and span and span not in bridge_text:
        result.verdict = "PASS"
        result.rejected_span = True
    return result


# ── N — 자연스러움 ───────────────────────────────────────────────────


def render_script(script: EpisodeScript) -> str:
    """사람이 읽는 형태. 판정자도 청취자처럼 읽어야 한다."""
    lines = []
    for turn in script.all_turns():
        who = "앵커" if turn.speaker == "ANCHOR" else "리포터"
        lines.append(f"{who}: {turn.text}")
    return "\n\n".join(lines)


def naturalness(
    script: EpisodeScript, provider: LLMProvider, *, prompt_name: str = "j2_naturalness"
) -> tuple[int | None, str]:
    """1~5. 에피소드 전체를 한 번에 본다.

    한 편의 점수는 의미가 적다. J1 재작성 횟수와 함께 축적해서
    '게이트를 조일 때 무엇을 잃는가'의 근거로 쓴다.
    """
    prompt = prompts.render(prompt_name, episode_script=render_script(script))
    response = provider.complete(LLMRequest(prompt=prompt, json_mode=True, max_tokens=512))
    payload = parse_object(response.text)

    raw = payload.get("score")
    lo, hi = SCORE_RANGE
    try:
        score = int(raw)
    except (TypeError, ValueError):
        return None, "점수를 읽을 수 없습니다"
    if not lo <= score <= hi:
        return None, f"점수가 범위를 벗어났습니다: {score}"
    return score, str(payload.get("comment", "")).strip()


# ── C1 — 표현 반복 ───────────────────────────────────────────────────


def ngrams(text: str, n: int = REPEAT_NGRAM) -> set[str]:
    """어절 n-gram. 글자 단위로 세면 조사 차이까지 반복으로 잡힌다."""
    words = text.split()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def check_repetition(
    script: EpisodeScript, n: int = REPEAT_NGRAM, threshold: int | None = None
) -> list[tuple[str, int]]:
    """C1 — 같은 n-gram이 서로 다른 꼭지에서 임계값 이상 나오는가.

    샘플 대본에서 `~라는 말씀이시군요`가 브릿지마다 반복된다. 프롬프트로 다양화를
    강제하면 억지 표현이 나와 자연스러움이 오히려 떨어질 위험이 있으므로,
    먼저 관측하고 빈도를 본 뒤 결정한다.

    꼭지를 단위로 센다 — 한 꼭지 안에서 같은 말이 반복되는 것은 그 꼭지의 문제이고,
    꼭지를 넘어 반복되는 것이 에피소드의 문제다.

    Args:
        threshold: 없으면 꼭지 수에서 계산한다 (`repeat_threshold`).
    """
    if threshold is None:
        threshold = repeat_threshold(len(script.segments))
    counts: Counter[str] = Counter()
    for segment in script.segments:
        seen: set[str] = set()
        for turn in segment.turns:
            seen |= ngrams(turn.text, n)
        counts.update(seen)
    # 고정 문구(오프닝·클로징)는 반복이 설계다. 꼭지만 센다.
    return sorted(
        ((phrase, count) for phrase, count in counts.items() if count >= threshold),
        key=lambda item: (-item[1], item[0]),
    )


# ── C2 — 길이 ────────────────────────────────────────────────────────


def segment_seconds(segment: Segment) -> float:
    return budget.seconds_for_chars(sum(len(t.text) for t in segment.turns))


def check_length(
    script: EpisodeScript, *, tolerance: float = LENGTH_TOLERANCE
) -> list[checks.Finding]:
    """C2 — 꼭지 길이가 예산 예상치에서 벗어났는가.

    고정 초(설계 문서의 75초)를 쓰지 않는다. 길이를 위에서 주지 않고 팩트 밀도에서
    유도하므로, 기준도 그 꼭지의 쌍 수가 예상한 길이여야 한다. 고정 기준을 쓰면
    팩트가 적어 짧게 나온 꼭지를 매번 때리고, 그 리포트는 아무도 보지 않게 된다.
    """
    out: list[checks.Finding] = []
    for index, segment in enumerate(script.segments):
        expected = budget.segment_chars(segment.qa_pairs, is_lead=index == 0)
        actual = sum(len(t.text) for t in segment.turns)
        lo, hi = expected * (1 - tolerance), expected * (1 + tolerance)
        if not lo <= actual <= hi:
            out.append(
                checks.Finding(
                    "SEGMENT_LENGTH",
                    segment.segment_id,
                    f"{actual}자 (쌍 {segment.qa_pairs}개 예상 {expected}자, "
                    f"허용 {round(lo)}~{round(hi)}자)",
                )
            )

    total = sum(len(t.text) for t in script.all_turns())
    seconds = budget.seconds_for_chars(total)
    target_lo, target_hi = budget.TARGET_SECONDS
    if not target_lo <= seconds <= target_hi:
        out.append(
            checks.Finding(
                "EPISODE_LENGTH",
                script.episode_id or "episode",
                f"{round(seconds)}초 (목표 {target_lo}~{target_hi}초)",
            )
        )
    return out


# ── 에피소드 단위 ────────────────────────────────────────────────────


def judge_episode(
    script: EpisodeScript,
    gate_provider: LLMProvider,
    *,
    naturalness_provider: LLMProvider | None = None,
    prev_answers: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    attempt: int = 1,
    with_gate: bool = True,
    with_naturalness: bool = True,
) -> J2Report:
    """브릿지마다 G, 전체에 N 한 번, 코드 리포트 둘.

    LLM 호출은 브릿지 수 + 1회다.

    Args:
        prev_answers: 꼭지 ref → 직전 꼭지 리포터 마지막 발언. 없으면 대본에서 찾는다.
        labels: 꼭지 ref → topic_label. 없으면 꼭지에서 읽는다.
        with_gate: False면 G를 돌리지 않는다. 브릿지 재생성 루프를 **조립 전에**
            슬롯 단위로 돌린 경우다 — 조립 후에 다시 물으면 같은 판정을 두 번 한다.
    """
    report = J2Report(episode_id=script.episode_id)
    prev_answers = prev_answers or {}
    labels = labels or {}

    for segment, turn, text in targets(script) if with_gate else []:
        ref = segment.article_ref
        verdict = gate_bridge(
            prev_answers.get(ref) or _previous_answer(script, ref),
            labels.get(ref, segment.topic_label),
            text,
            gate_provider,
            turn_uid=turn.turn_uid,
            attempt=attempt,
        )
        report.bridges.append(verdict)
        report.model = getattr(gate_provider, "model", None) or report.model

    report.repeated = check_repetition(script)
    report.findings.extend(check_length(script))
    for phrase, count in report.repeated:
        report.findings.append(
            checks.Finding("PHRASE_REPEATED", script.episode_id or "episode", f"{phrase} x{count}")
        )

    if with_naturalness:
        provider = naturalness_provider or gate_provider
        report.naturalness, report.naturalness_comment = naturalness(script, provider)

    report.prompt_digest = prompts.digest("j2_gate")
    return report


def _previous_answer(script: EpisodeScript, ref: str) -> str:
    """브릿지 리액션의 닫힌 세계 — 직전 꼭지에서 리포터가 마지막으로 한 말."""
    previous: Segment | None = None
    for segment in script.segments:
        if segment.article_ref == ref:
            break
        previous = segment
    if previous is None:
        return ""
    for turn in reversed(previous.turns):
        if turn.speaker == "REPORTER" and turn.text.strip():
            return turn.text.strip()
    return ""


def mark_verified(script: EpisodeScript, report: J2Report) -> EpisodeScript:
    """통과한 브릿지에 `verified_by="J2"` 를 박는다.

    턴 수준도 같이 채운다 — 이제 그 턴의 모든 part가 검증을 받았다. 누가 무엇을
    봤는지는 part 수준 필드가 계속 들고 있다 (headline=J1, recap=J2).
    """
    failed = set(report.failed_bridges())
    segments = []
    for segment in script.segments:
        turns = []
        for turn in segment.turns:
            parts_to_mark = bridge_parts(turn)
            if not parts_to_mark or turn.turn_uid in failed:
                turns.append(turn)
                continue
            parts = turn.parts
            update = {}
            for name in ("recap", "bridge"):
                part = getattr(parts, name)
                if part and part in parts_to_mark:
                    update[name] = part.model_copy(update={"verified_by": "J2"})
            turns.append(
                turn.model_copy(
                    update={"parts": parts.model_copy(update=update), "verified_by": "J2"}
                )
            )
        segments.append(segment.model_copy(update={"turns": turns}))
    return script.model_copy(update={"segments": segments})
