"""P4 — 병합 · 조립. 전부 코드다. LLM 은 없다.

  P4a  병합 · 순서 · 드롭 확정
  P4b  오프닝 · 전환 · 클로징 고정 문구 삽입 (config 의 방송국 멘트)

기사 문단은 한 글자도 건드리지 않으며, 그것을 코드로 증명한다 (`P3_TEXT_MUTATED`).
바뀌면 J1 통과 사실과 L3 원문 대조가 무효가 된다.

2인 대담판의 브릿지 생성(LLM)·J2 는 태그 `dialogue-v1` 에 있다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from ..config import StationConfig
from ..contracts import Article, EpisodeScript, Segment, Turn
from ..text import checks
from ..text.dates import format_broadcast_date

#: 에피소드가 성립하는 최소 기사 수. 이 아래로 내려가면 중단한다.
MIN_SEGMENTS = 1


@dataclass
class MergeReport:
    """무엇을 병합했고 무엇을 뺐는가."""

    episode_id: str
    order: list[str] = field(default_factory=list)
    #: L3 까지 실패해 빠진 기사. 원문에 본문 문장이 없을 때만 생긴다.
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
    여기서 다시 매기지만 `turn_uid` 는 건드리지 않는다 — 재정렬로 id 가 바뀌면
    재시도 이력과 사람 라벨이 어긋난다.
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


def _news_texts(turn: Turn) -> tuple[str, ...]:
    """검증을 통과한 기사 문단의 문자열. 조립 전후로 바이트가 같아야 한다."""
    return (turn.text,) if turn.role == "NEWS" else ()


def _check_integrity(
    script: EpisodeScript, before: dict[str, tuple[str, ...]]
) -> list[checks.Finding]:
    """조립이 기사 문단을 건드리지 않았음을 증명한다.

    바뀌면 J1 통과 사실이 무효가 되므로 빌드를 멈춘다. 이 검사가 없으면
    "건드리지 않는다"가 약속일 뿐이고, 약속은 리팩터링에서 깨진다.
    """
    out: list[checks.Finding] = []
    for segment in script.segments:
        for turn in segment.turns:
            was = before.get(turn.turn_uid)
            if was is None:
                continue
            now = _news_texts(turn)
            if was != now:
                out.append(
                    checks.Finding(
                        "P3_TEXT_MUTATED",
                        turn.turn_uid,
                        f"P3 텍스트가 바뀌었습니다: {was!r} → {now!r}",
                    )
                )
    return out


# ── P4b 조립 ──────────────────────────────────────────────────────────


#: 빌드를 멈추는 코드. 나머지는 리포트다.
FATAL_CODES = frozenset(
    {
        "P3_TEXT_MUTATED",
        "ARTICLE_NOT_FOUND",
        "TOO_FEW_SEGMENTS",
        "CHARSET_HANJA",
        "UNVERIFIED_TURN",
    }
)


@dataclass
class AssembleReport:
    """조립 검사. 빌드를 멈춰야 하는 것과 리포트를 가른다."""

    episode_id: str
    findings: list[checks.Finding] = field(default_factory=list)
    turns: int = 0
    chars: int = 0
    transitions: int = 0

    @property
    def fatal(self) -> list[checks.Finding]:
        return [f for f in self.findings if f.code in FATAL_CODES]

    @property
    def soft(self) -> list[checks.Finding]:
        return [f for f in self.findings if f.code not in FATAL_CODES]

    def passed(self) -> bool:
        return not self.fatal

    def summary(self) -> str:
        bits = [f"{self.turns}턴 {self.chars:,}자 전환 {self.transitions}개"]
        if self.fatal:
            bits.append("중단: " + ", ".join(sorted({f.code for f in self.fatal})))
        return " · ".join(bits)


def fill(text: str, program: str, broadcast: date) -> str:
    """`{program}`·`{date}` 자리표시만 채운다. 그 밖의 글자는 그대로 — format() 을 쓰지
    않는 이유는 방송국 문구에 중괄호가 있어도 깨지지 않게 하려는 것이다."""
    return text.replace("{program}", program).replace("{date}", format_broadcast_date(broadcast))


def _template(uid: str, role: str, text: str, ref: str | None = None) -> Turn:
    return Turn(
        turn_uid=uid,
        article_ref=ref,
        role=role,  # type: ignore[arg-type]
        origin="template",
        verified_by="code",
        text=text,
    )


def opening_turns(station: StationConfig, program: str, broadcast: date) -> list[Turn]:
    return [
        _template(f"X.OPEN.{i}", "OPENING", fill(text, program, broadcast))
        for i, text in enumerate(station.opening, start=1)
    ]


def closing_turns(station: StationConfig, program: str, broadcast: date) -> list[Turn]:
    return [
        _template(f"X.CLOSE.{i}", "CLOSING", fill(text, program, broadcast))
        for i, text in enumerate(station.closing, start=1)
    ]


def transition_texts(count: int, station: StationConfig) -> list[str | None]:
    """기사 수에 따른 전환 멘트 (설계안 §2-2).

        1건  없음
        2건  첫 번째 · 마지막
        n건  첫 번째 · 다음 × (n−2) · 마지막
    """
    t = station.transitions
    if count <= 1:
        return [None] * count
    return [t.first, *([t.middle] * (count - 2)), t.last]


def assemble(
    script: EpisodeScript,
    station: StationConfig,
    program: str,
    broadcast: date,
) -> tuple[EpisodeScript, AssembleReport]:
    """P4b — 오프닝 · 꼭지마다 전환 멘트 · 클로징. 전부 config 의 고정 문구다.

    기사 문단을 한 글자도 건드리지 않는다. 그것을 코드로 증명하는 것이
    `P3_TEXT_MUTATED` 이고, 조립 뒤 아무도 통과시키지 않은 턴이 남으면
    `UNVERIFIED_TURN` 으로 멈춘다.
    """
    report = AssembleReport(episode_id=script.episode_id)
    before = {t.turn_uid: _news_texts(t) for s in script.segments for t in s.turns}

    segments: list[Segment] = []
    for segment, text in zip(script.segments, transition_texts(len(script.segments), station)):
        turns = [t for t in segment.turns if t.role != "TRANSITION"]
        if text:
            ref = segment.article_ref
            turns.insert(0, _template(f"X.TR.{ref}", "TRANSITION", text, ref))
            report.transitions += 1
        segments.append(segment.model_copy(update={"turns": turns}))

    assembled = script.model_copy(
        update={
            "program_name": program,
            "opening": opening_turns(station, program, broadcast),
            "segments": segments,
            "closing": closing_turns(station, program, broadcast),
        }
    )

    report.findings.extend(_check_integrity(assembled, before))
    for turn in assembled.all_turns():
        report.findings.extend(checks.check_charset(turn.turn_uid, turn.text))
    for turn in assembled.unverified():
        report.findings.append(
            checks.Finding("UNVERIFIED_TURN", turn.turn_uid, "아무도 통과시키지 않은 턴입니다")
        )
    report.turns = len(assembled.all_turns())
    report.chars = sum(len(t.text) for t in assembled.all_turns())
    return assembled, report
