"""P4 — 병합 · 브릿지 · 조립.

  P4a [코드]  병합 · ID 네임스페이스 · origin 태그 · topic_label 확정
  P4b [LLM]   브릿지 x (N-1)   ← 이 단계에서 LLM은 여기 하나뿐
  P4c [코드]  고정 문구 삽입 · 순서 계산 · 구조 검사 · text 조합

P4a/P4c는 P3 텍스트를 한 글자도 건드리지 않으며, 그것을 코드로 증명한다.
바뀌면 J1 통과 사실이 무효가 된다.

브릿지는 슬롯 단위로 독립이다
----------------------------
J2에서 브릿지 하나가 FAIL하면 그 문장만 재생성해야 한다. 통짜로 만들면 통과했던
브릿지까지 바뀌어 J2를 처음부터 다시 돌려야 한다. 브릿지 id를 기사쌍으로 키잉하므로
(`X.BR.A01-A03`) 기사 순서가 바뀌면 id가 자동으로 달라지고, 잘못된 캐시 재사용이
구조적으로 발생하지 않는다.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date

from .. import prompts
from ..contracts import (
    Article,
    BridgeParts,
    BridgeRelation,
    EpisodeScript,
    Part,
    Segment,
    Turn,
)
from ..providers import LLMProvider, LLMRequest
from ..text import checks
from ..text.dates import format_broadcast_date
from ..text.jsonish import parse_object

# 샘플 대본 2건에서 날짜 외 전부 일치함을 확인한 고정 문구.
# LLM으로 생성할 이유가 없다.
OPEN_ANCHOR = "가장 빠르고 정확한 오늘의 소식, {program}. {date}입니다."
OPEN_REPORTER = "네, 오늘도 중요한 소식들이 기다리고 있습니다. 바로 시작하겠습니다."
LEAD_FIRST = "네, 그럼 첫 번째 소식입니다."
LEAD_LAST = "이제 오늘 준비한 마지막 소식이네요."
CLOSE_ANCHOR_1 = "오늘 준비한 소식은 여기까지입니다. 수고하셨습니다."
CLOSE_REPORTER = "네, 고생하셨습니다. 청취해 주신 여러분, 감사합니다."
CLOSE_ANCHOR_2 = "저희는 다음 시간에 다시 찾아뵙겠습니다. 지금까지 {program}이었습니다."

#: 에피소드가 성립하는 최소 기사 수. 이 아래로 내려가면 중단한다.
MIN_SEGMENTS = 1

#: 브릿지 생성 실패 시 폴백. 3회를 넘기면 최소 형태로 둔다.
FALLBACK_BRIDGE = "다음 소식입니다."

#: 조립 후 완성 턴 길이 밴드 (참고 레퍼런스 측정치). 리포트 기준이다.
ASSEMBLED_BANDS = {"LEAD_Q": (130, 240), "BRIDGE_Q": (130, 230)}


def opening_turns(program: str, broadcast: date) -> list[Turn]:
    """오프닝 2턴. 날짜는 코드가 만든다 (LLM 생성 금지)."""
    return [
        Turn(
            turn_uid="X.OPEN.1",
            speaker="ANCHOR",
            role="OPENING",
            origin="template",
            verified_by="code",
            text=OPEN_ANCHOR.format(
                program=program, date=format_broadcast_date(broadcast)
            ),
        ),
        Turn(
            turn_uid="X.OPEN.2",
            speaker="REPORTER",
            role="OPENING",
            origin="template",
            verified_by="code",
            text=OPEN_REPORTER,
        ),
    ]


def closing_turns(program: str) -> list[Turn]:
    specs = [
        ("X.CLOSE.1", "ANCHOR", CLOSE_ANCHOR_1),
        ("X.CLOSE.2", "REPORTER", CLOSE_REPORTER),
        ("X.CLOSE.3", "ANCHOR", CLOSE_ANCHOR_2.format(program=program)),
    ]
    return [
        Turn(
            turn_uid=uid,
            speaker=spk,  # type: ignore[arg-type]
            role="CLOSING",
            origin="template",
            verified_by="code",
            text=txt,
        )
        for uid, spk, txt in specs
    ]


def bridge_uid(from_ref: str, to_ref: str) -> str:
    """브릿지 ID는 기사쌍으로 키잉한다.

    기사 순서가 바뀌면 ID가 자동으로 달라지므로,
    잘못된 캐시 재사용이 구조적으로 발생하지 않는다.
    """
    return f"X.BR.{from_ref}-{to_ref}"


def compose_bridge_text(parts: BridgeParts, *, lead_last: bool = False) -> str:
    """parts를 코드가 이어 붙인다.

    LLM이 최종 문자열을 만들면 구조 검증과 실제 문장이 어긋날 수 있다.

    Args:
        lead_last: 마지막 꼭지면 `이제 오늘 준비한 마지막 소식이네요.` 를
            리액션과 연결 사이에 넣는다 (p4_merge.md 8.2).
    """
    chunks: list[str] = []
    if parts.recap and parts.recap.text.strip():
        chunks.append(parts.recap.text.strip())
    if lead_last:
        chunks.append(LEAD_LAST)
    if parts.bridge and parts.bridge.text.strip():
        chunks.append(parts.bridge.text.strip())
    chunks.append(parts.headline.text.strip())
    chunks.append(parts.question.text.strip())
    return " ".join(c for c in chunks if c)


# ── P4a 병합 ──────────────────────────────────────────────────────────


@dataclass
class MergeReport:
    """무엇을 병합했고 무엇을 뺐는가."""

    episode_id: str
    order: list[str] = field(default_factory=list)
    #: J1 최종 실패로 빠진 기사. 브릿지 생성 **전에** 확정돼야 한다 —
    #: 드롭 전에 브릿지를 만들면 존재하지 않는 기사를 가리킨다.
    dropped: list[str] = field(default_factory=list)
    findings: list[checks.Finding] = field(default_factory=list)

    def passed(self) -> bool:
        return not self.findings


def merge(
    articles: list[Article],
    segments: list[Segment],
    *,
    episode_id: str = "",
    run_id: str = "",
    drop: list[str] | None = None,
) -> tuple[EpisodeScript, MergeReport]:
    """P4a — 병합 · 태그 · 메타데이터.

    사용자가 정한 순서(`Article.order`)대로 꼭지를 늘어놓는다. 꼭지의 `order` 는
    여기서 다시 매기지만 `turn_uid` 는 건드리지 않는다 — 재정렬하면 J2가 FAIL시킨
    브릿지가 재생성 후 다른 id를 갖게 되어 재시도 이력과 사람 라벨이 어긋난다.
    """
    drop = drop or []
    report = MergeReport(episode_id=episode_id, dropped=list(drop))

    by_ref = {a.article_ref: a for a in articles}
    usable = [s for s in segments if s.article_ref not in drop]
    missing = [s.article_ref for s in usable if s.article_ref not in by_ref]
    for ref in missing:
        report.findings.append(
            checks.Finding("ARTICLE_NOT_FOUND", ref, f"{ref} 기사를 찾을 수 없습니다")
        )

    # 사용자가 정한 순서. 기사를 못 찾으면 뒤로 보낸다.
    usable.sort(key=lambda s: by_ref[s.article_ref].order if s.article_ref in by_ref else 999)

    if len(usable) < MIN_SEGMENTS:
        report.findings.append(
            checks.Finding(
                "TOO_FEW_SEGMENTS",
                episode_id or "episode",
                f"남은 기사 {len(usable)}건. 에피소드를 만들 수 없습니다",
            )
        )

    ordered: list[Segment] = []
    for i, segment in enumerate(usable, start=1):
        ordered.append(segment.model_copy(update={"order": i}))
    report.order = [s.article_ref for s in ordered]

    script = EpisodeScript(episode_id=episode_id, run_id=run_id, segments=ordered)
    return script, report


# ── P4b 브릿지 ────────────────────────────────────────────────────────


@dataclass
class BridgeSlot:
    """브릿지 하나. 슬롯 단위로 독립이라 하나만 재생성할 수 있다."""

    turn_uid: str
    from_ref: str
    to_ref: str
    recap: str
    bridge: str
    relation: BridgeRelation = "shift"
    #: 폴백으로 채웠는가. J2 재시도 한도를 넘긴 경우다.
    fallback: bool = False
    findings: list[checks.Finding] = field(default_factory=list)

    def cache_key(self) -> str:
        """직전 발언과 다음 이름이 그대로면 다시 호출하지 않는다."""
        return self.turn_uid


def last_reporter_text(segment: Segment) -> str:
    """직전 꼭지에서 리포터가 마지막으로 한 말. 브릿지 리액션의 닫힌 세계다."""
    for turn in reversed(segment.turns):
        if turn.speaker == "REPORTER" and turn.text.strip():
            return turn.text.strip()
    return ""


def make_bridge(
    prev_last_answer: str,
    next_topic_label: str,
    provider: LLMProvider,
    *,
    from_ref: str = "",
    to_ref: str = "",
    prompt_name: str = "p4b_bridge",
) -> BridgeSlot:
    """P4b — recap / bridge 파트만 만든다.

    다음 기사 본문을 주지 않는다. 보면 요약하려 들고, 요약하면 근거 없는 진술이
    나온다. 프롬프트로 타이르는 것보다 입력에서 자르는 편이 확실하다.

    headline / question은 P3가 만든 것을 P4c가 여기에 끼워 넣는다.
    """
    slot = BridgeSlot(
        turn_uid=bridge_uid(from_ref, to_ref),
        from_ref=from_ref,
        to_ref=to_ref,
        recap="",
        bridge="",
    )
    prompt = prompts.render(
        prompt_name, prev_last_turn=prev_last_answer or "(없음)", next_topic_label=next_topic_label
    )
    response = provider.complete(
        LLMRequest(prompt=prompt, json_mode=True, max_tokens=1024)
    )
    payload = parse_object(response.text)

    slot.recap = str(payload.get("recap", "")).strip()
    slot.bridge = str(payload.get("bridge", "")).strip()
    relation = str(payload.get("relation", "shift")).strip()
    if relation not in ("shift", "contrast", "expand"):
        # 인과는 의도적으로 없다. 모르는 값이 오면 전환으로 둔다.
        relation = "shift"
    slot.relation = relation  # type: ignore[assignment]

    if not slot.bridge:
        slot.bridge = FALLBACK_BRIDGE
        slot.fallback = True
    slot.findings = check_bridge(slot, next_topic_label)
    return slot


def check_bridge(slot: BridgeSlot, topic_label: str) -> list[checks.Finding]:
    """브릿지 결정론 검사. J2가 판단할 것만 J2에게 남긴다."""
    out: list[checks.Finding] = []
    for text in (slot.recap, slot.bridge):
        if not text:
            continue
        out.extend(checks.check_charset(slot.turn_uid, text))
        out.extend(checks.check_bridge_not_question(slot.turn_uid, text))
        out.extend(checks.check_no_causal_bridge(slot.turn_uid, text))
    if topic_label and topic_label not in f"{slot.recap} {slot.bridge}":
        # 리포트다. 라벨 단어가 안 보여도 자연스러운 연결이 있을 수 있다.
        out.append(
            checks.Finding("BRIDGE_LABEL_MISSING", slot.turn_uid, f"`{topic_label}` 미언급")
        )
    return out


def fallback_slot(from_ref: str, to_ref: str) -> BridgeSlot:
    """J2 재시도 한도 초과 시 최소 형태. 파이프라인을 멈추지 않는다."""
    return BridgeSlot(
        turn_uid=bridge_uid(from_ref, to_ref),
        from_ref=from_ref,
        to_ref=to_ref,
        recap="",
        bridge=FALLBACK_BRIDGE,
        fallback=True,
    )


def bridge_cache_key(prev_last_answer: str, next_topic_label: str) -> str:
    """내용 해시. 바뀌지 않은 브릿지는 재호출하지 않는다."""
    body = f"{prev_last_answer}\x00{next_topic_label}".encode("utf-8")
    return hashlib.sha256(body).hexdigest()[:16]


def make_bridges(
    script: EpisodeScript,
    provider: LLMProvider,
    *,
    reuse: dict[str, BridgeSlot] | None = None,
) -> tuple[dict[str, BridgeSlot], dict[str, str]]:
    """꼭지 사이마다 브릿지 하나. N개 꼭지면 N-1개다.

    Args:
        reuse: 내용 해시 → 이미 만든 슬롯. J2 재시도에서 바뀌지 않은 것을 건너뛴다.

    Returns:
        (to_ref → 슬롯, 내용 해시 → to_ref). 두 번째는 다음 재시도의 reuse 키다.
    """
    reuse = reuse or {}
    slots: dict[str, BridgeSlot] = {}
    keys: dict[str, str] = {}

    for prev, nxt in zip(script.segments, script.segments[1:]):
        prev_text = last_reporter_text(prev)
        key = bridge_cache_key(prev_text, nxt.topic_label)
        keys[key] = nxt.article_ref
        if cached := reuse.get(key):
            slots[nxt.article_ref] = cached
            continue
        slots[nxt.article_ref] = make_bridge(
            prev_text,
            nxt.topic_label,
            provider,
            from_ref=prev.article_ref,
            to_ref=nxt.article_ref,
        )
    return slots, keys


# ── P4c 조립 ──────────────────────────────────────────────────────────


@dataclass
class AssembleReport:
    """조립 검사. 빌드를 멈춰야 하는 것과 리포트를 가른다."""

    episode_id: str
    findings: list[checks.Finding] = field(default_factory=list)
    bridges: int = 0
    turns: int = 0
    chars: int = 0
    fallback_bridges: list[str] = field(default_factory=list)
    lead_last_inserted: bool = False

    @property
    def fatal(self) -> list[checks.Finding]:
        """빌드 중단. P3 텍스트가 바뀌었거나 구조가 깨진 경우다."""
        return [f for f in self.findings if f.code in FATAL_CODES]

    @property
    def soft(self) -> list[checks.Finding]:
        return [f for f in self.findings if f.code not in FATAL_CODES]

    def passed(self) -> bool:
        return not self.fatal

    def summary(self) -> str:
        bits = [f"{self.turns}턴 {self.chars:,}자 브릿지 {self.bridges}개"]
        if self.fatal:
            bits.append("중단: " + ", ".join(sorted({f.code for f in self.fatal})))
        if self.soft:
            bits.append(f"리포트 {len(self.soft)}건")
        return " · ".join(bits)


#: 빌드를 멈추는 코드. 나머지는 리포트다.
FATAL_CODES = frozenset(
    {
        "P3_TEXT_MUTATED",
        "BRIDGE_COUNT",
        "SPEAKER_ORDER",
        "MISSING_BRIDGE",
        "ARTICLE_NOT_FOUND",
        "TOO_FEW_SEGMENTS",
        "CHARSET_HANJA",
    }
)


def assemble(
    script: EpisodeScript,
    program: str,
    broadcast: date,
    *,
    bridges: dict[str, BridgeSlot] | None = None,
) -> tuple[EpisodeScript, AssembleReport]:
    """P4c — 고정 문구 삽입 · 순서 계산 · 구조 검사 · text 조합.

    P3 텍스트를 한 글자도 건드리지 않는다. 그것을 코드로 증명하는 것이
    `P3_TEXT_MUTATED` 검사이고, 통과해야 J1 통과 사실이 병합 후에도 유효하다.
    """
    bridges = bridges or {}
    report = AssembleReport(episode_id=script.episode_id)
    before = {t.turn_uid: _p3_texts(t) for s in script.segments for t in s.turns}

    expected = max(0, len(script.segments) - 1)
    if len(bridges) != expected:
        report.findings.append(
            checks.Finding(
                "BRIDGE_COUNT",
                script.episode_id or "episode",
                f"브릿지 {len(bridges)}개 (필요 {expected}개)",
            )
        )

    segments: list[Segment] = []
    for index, segment in enumerate(script.segments):
        is_first = index == 0
        is_last = index == len(script.segments) - 1
        turns = list(segment.turns)
        if not turns:
            segments.append(segment)
            continue

        intro = turns[0]
        parts = intro.parts
        if parts is None:
            report.findings.append(
                checks.Finding("MISSING_BRIDGE", intro.turn_uid, "도입 턴에 parts가 없습니다")
            )
            segments.append(segment)
            continue

        if is_first:
            # LEAD_FIRST 는 독립 턴이 아니라 접두 문자열이다.
            text = f"{LEAD_FIRST} {compose_bridge_text(parts)}"
            role = "LEAD_Q"
        else:
            slot = bridges.get(segment.article_ref)
            if slot is None:
                report.findings.append(
                    checks.Finding(
                        "MISSING_BRIDGE", intro.turn_uid, f"{segment.article_ref} 브릿지 없음"
                    )
                )
                segments.append(segment)
                continue
            parts = parts.model_copy(
                update={
                    "recap": Part(text=slot.recap, origin="P4b") if slot.recap else None,
                    "bridge": Part(text=slot.bridge, origin="P4b"),
                    "relation": slot.relation,
                }
            )
            text = compose_bridge_text(parts, lead_last=is_last)
            role = "BRIDGE_Q"
            report.bridges += 1
            report.findings.extend(slot.findings)
            if slot.fallback:
                report.fallback_bridges.append(slot.turn_uid)
            if is_last:
                report.lead_last_inserted = True

        update: dict = {"parts": parts, "text": text, "role": role}
        if not is_first:
            # 브릿지 part 가 붙으면서 이 턴에 **아무도 보지 않은 문장**이 섞였다.
            # 턴 수준 verified_by 를 비워야 `EpisodeScript.unverified()` 가 J2에게
            # 이 턴을 넘긴다. 누가 무엇을 봤는지는 part 수준 필드가 들고 있다 —
            # headline 은 J1, recap·bridge 는 아직 None.
            update["verified_by"] = None
        turns[0] = intro.model_copy(update=update)
        segments.append(segment.model_copy(update={"turns": turns}))

    assembled = script.model_copy(
        update={
            "program_name": program,
            "opening": opening_turns(program, broadcast),
            "segments": segments,
            "closing": closing_turns(program),
        }
    )

    report.findings.extend(_check_integrity(assembled, before))
    report.findings.extend(_check_alternation(assembled))
    report.findings.extend(_check_assembled_length(assembled))
    if len(script.segments) == 1:
        report.findings.append(
            checks.Finding(
                "LEAD_LAST_SKIPPED",
                script.episode_id or "episode",
                "꼭지가 하나뿐이라 `마지막 소식` 문구를 넣을 브릿지가 없습니다",
            )
        )

    turns = assembled.all_turns()
    report.turns = len(turns)
    report.chars = sum(len(t.text) for t in turns)
    return assembled, report


def _p3_texts(turn: Turn) -> tuple[str, ...]:
    """J1을 통과한 문자열. 병합 전후로 바이트가 같아야 한다."""
    if turn.parts:
        return tuple(
            p.text
            for p in (turn.parts.headline, turn.parts.question)
            if p and p.origin == "P3"
        )
    return (turn.text,) if turn.origin == "P3" else ()


def _check_integrity(
    script: EpisodeScript, before: dict[str, tuple[str, ...]]
) -> list[checks.Finding]:
    """P4a/P4c가 P3 텍스트를 건드리지 않았음을 증명한다.

    바뀌면 J1 통과 사실이 무효가 되므로 빌드를 멈춘다. 이 검사가 없으면
    "건드리지 않는다"가 약속일 뿐이고, 약속은 리팩터링에서 깨진다.
    """
    out: list[checks.Finding] = []
    for segment in script.segments:
        for turn in segment.turns:
            was = before.get(turn.turn_uid)
            if was is None:
                continue
            now = _p3_texts(turn)
            if was != now:
                out.append(
                    checks.Finding(
                        "P3_TEXT_MUTATED",
                        turn.turn_uid,
                        f"P3 텍스트가 바뀌었습니다: {was!r} → {now!r}",
                    )
                )
    return out


def _check_alternation(script: EpisodeScript) -> list[checks.Finding]:
    """화자가 교대하는가. TTS가 화자별 음성으로 읽으므로 교대가 깨지면 방송이 깨진다.

    설계 문서 8.3은 브릿지를 별도 턴으로 두고 `render_group` 으로 묶으라고 했다.
    계약이 BRIDGE_Q를 **한 턴 + 4파트**로 정한 뒤에는(docs/README.md 3번)
    같은 화자가 연속하는 자리가 아예 없어진다.

        OPENING  앵커 → 리포터
        꼭지     앵커(도입) → 리포터(답변) → 앵커(후속) → 리포터(답변)
        CLOSING  앵커 → 리포터 → 앵커

    그래서 여기서는 연속을 **허용하지 않고** 잡는다. 사람이 검토 화면에서 턴을
    넣다가 깨뜨리는 경우가 남아 있다.
    """
    out: list[checks.Finding] = []
    previous: str | None = None
    for turn in script.all_turns():
        if previous == turn.speaker:
            out.append(checks.Finding("SPEAKER_ORDER", turn.turn_uid, f"{turn.speaker} 연속"))
        previous = turn.speaker
    return out


def _check_assembled_length(script: EpisodeScript) -> list[checks.Finding]:
    """완성 턴 길이. 레퍼런스 측정치이고 리포트 기준이다."""
    out: list[checks.Finding] = []
    for turn in script.all_turns():
        band = ASSEMBLED_BANDS.get(turn.role)
        if not band:
            continue
        lo, hi = band
        if not lo <= len(turn.text) <= hi:
            out.append(
                checks.Finding(
                    "ASSEMBLED_LENGTH", turn.turn_uid, f"{len(turn.text)}자 (기준 {lo}~{hi})"
                )
            )
    return out


def render_groups(script: EpisodeScript) -> list[list[Turn]]:
    """TTS에 넘길 묶음. 같은 화자가 연속하면 한 번에 생성한다.

    쪼개서 생성하면 흐름이 끊겨 부자연스러워진다 — 한 묶음을 통째로 넘겨야
    억양이 이어진다(legacy/tts/generate_podcast.py 주석). 묶음 사이에만 pause를 넣는다.

    현재 구조에서는 화자가 항상 교대하므로 묶음 하나가 턴 하나다. 사람이 턴을
    넣어 연속이 생기는 경우를 위해 묶는 쪽으로 둔다.
    """
    groups: list[list[Turn]] = []
    for turn in script.all_turns():
        if groups and groups[-1][-1].speaker == turn.speaker:
            groups[-1].append(turn)
        else:
            groups.append([turn])
    return groups
