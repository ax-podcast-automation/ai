"""폴백 사다리의 아래 두 칸 — L2 문장 삭제, L3 원문 발췌. 전부 코드다. LLM 은 없다.

    L0  초안 → 코드 검사 → J1
    L1  지적된 문단만 재생성 (p3_script.fix_paragraphs)
    L2  걸린 **문장**을 지운다            ← 여기
    L3  원문 문장을 그대로 이어 붙인다    ← 여기
    드롭  L3 도 불가 (쓸 수 있는 본문 문장이 0)

기사를 버리지 않는 것이 목적이다. 검증 **기준**은 낮추지 않는다 — 실패한 기사는
사실성이 코드로 보장되는 쪽으로 물러날 뿐이다. 수기 VOU 데모에서 방송국이 만족한
방식(원문 발췌)이 L3 이다.

L3 에서 하는 일은 **삭제뿐**이다 (설계안 §6). 허용된 변형은 넷이다.

    문장 선택        salience 상위를 예산 안에서 고르고, 출력은 원래 순서
    문두 접속어 삭제  앞 문장이 빠졌을 때만, CONNECTIVES 목록만
    따옴표 교체      `"` → `'` (text/autofix.py)
    `이날 ` 삭제      (text/autofix.py, 계획 P5)

이 넷을 되돌리면 원문과 글자까지 같아야 한다 — `is_verbatim` 이 그것을 코드로 확인한다.

설계: docs/pipeline/monologue_and_coverage.md §3-2, §3-3. 계획 P3·P4·P5.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from ..contracts import Article, Segment, SourceUnit, Turn
from ..text import checks
from ..text.autofix import autofix
from ..text.dates import find_forbidden_relative, stale_relative
from .p0_ingest import _split_line
from .p3_script import OUTLET_SELF

#: 앞 문장이 빠졌을 때 지워도 되는 문두 접속어. 긴 것부터 — `또한` 을 `또` 로 자르지 않는다.
CONNECTIVES = ("그러나", "하지만", "따라서", "아울러", "또한", "한편", "이에", "또")

#: 앞 문장을 가리키는 지시어. 앞 문장이 빠졌으면 이 문장은 뜻이 서지 않으므로 뺀다.
DEMONSTRATIVES = ("이러한", "이 같은", "이같은", "해당", "이는", "이에 따라", "이를")

_CONNECTIVE = re.compile(rf"^(?:{'|'.join(CONNECTIVES)})(?:,\s*|\s+)")


# ── 문장 ──────────────────────────────────────────────────────────────


def sentences(text: str) -> list[str]:
    """P0 와 같은 분리기. 따옴표·소수점·말줄임 처리가 이미 실기사로 검증돼 있다."""
    out: list[str] = []
    for line in text.splitlines():
        if line.strip():
            out.extend(_split_line(line.strip()))
    return out


def strip_connective(sentence: str) -> str:
    """문두 접속어 하나를 뗀다. 없으면 그대로."""
    return _CONNECTIVE.sub("", sentence, count=1)


def starts_with_demonstrative(sentence: str) -> bool:
    return sentence.startswith(DEMONSTRATIVES)


# ── L2 문장 삭제 ──────────────────────────────────────────────────────


def cut(segment: Segment, spans: list[tuple[str, str | None]]) -> Segment | None:
    """걸린 span 이 든 **문장 전체**를 지운다. 못 하면 None — L3 로 간다.

    부분 삭제는 문법이 깨진다. 그래서 문장 단위다. 재작성 프롬프트의 원칙("빼는 것이
    첫 번째 방법")을 코드가 수행하는 것이다.

    None 이 되는 경우
      - span 이 없는 위반이 있다 (귀속 누락·빈 문단·없는 카드 — 문장으로 짚을 수 없다)
      - span 이 그 문단의 어느 문장에도 없다
      - 리드 문단이 비게 된다 (계획 P4 — 리드에 1문장 이상 남아야 한다)

    지워진 문단은 `verified_by` 를 비운다 — J1 이 다시 판정해야 한다 (계획 P3).
    빈 문단은 꼭지에서 뺀다.
    """
    if not segment.paragraphs or any(span is None for _, span in spans):
        return None

    by_uid: dict[str, list[str]] = {}
    for uid, span in spans:
        by_uid.setdefault(uid, []).append(span or "")

    turns: list[Turn] = []
    lead_uid = segment.paragraphs[0].turn_uid
    for turn in segment.turns:
        targets = by_uid.pop(turn.turn_uid, None)
        if not targets or turn.role != "NEWS":
            turns.append(turn)
            continue
        parts = sentences(turn.text)
        keep = [s for s in parts if not any(t in s for t in targets)]
        if any(not any(t in s for s in parts) for t in targets):
            return None
        if not keep:
            if turn.turn_uid == lead_uid:
                return None
            continue
        turns.append(turn.model_copy(update={"text": " ".join(keep), "verified_by": None}))

    if by_uid:  # 꼭지에 없는 문단을 가리켰다
        return None
    return segment.model_copy(update={"turns": turns, "level": "L2"})


# ── L3 원문 발췌 ──────────────────────────────────────────────────────


@dataclass
class ExcerptReport:
    """무엇을 왜 뺐는가. 들어보다 이상한 곳을 원문에서 찾을 때 쓴다."""

    article_ref: str
    #: 이유 → unit_id. 이유는 날짜·한자·방송주체·지시어·이름소개·대조실패.
    excluded: dict[str, list[str]] = field(default_factory=dict)
    selected: list[str] = field(default_factory=list)
    connective_dropped: list[str] = field(default_factory=list)
    salience_fallback: bool = False
    chars: int = 0

    def exclude(self, reason: str, unit_id: str) -> None:
        self.excluded.setdefault(reason, []).append(unit_id)

    def as_json(self) -> dict:
        return {
            "article_ref": self.article_ref,
            "selected": self.selected,
            "excluded": self.excluded,
            "connective_dropped": self.connective_dropped,
            "salience_fallback": self.salience_fallback,
            "chars": self.chars,
        }


def is_verbatim(sentence: str, unit_text: str) -> bool:
    """허용된 변형(따옴표·`이날 `·문두 접속어)을 빼면 원문 문장과 글자까지 같은가."""
    fixed, _ = autofix(unit_text)
    return sentence in {fixed, strip_connective(fixed)}


def _ineligible(text: str, published: date | None, broadcast: date) -> str | None:
    """이 원문 문장을 방송에 그대로 낼 수 없는 이유. 고쳐 쓰지 않고 뺀다."""
    if not text.strip():
        return "빈 문장"
    if find_forbidden_relative(text):
        return "금지 상대날짜"
    if stale_relative(text, published, broadcast):
        return "방송일 기준 날짜가 달라짐"
    if checks.HANJA.search(text):
        return "한자"
    if OUTLET_SELF.search(text):
        return "방송 주체 혼동"
    return None


def _scores(units: list[SourceUnit]) -> tuple[dict[str, float], bool]:
    """P1a salience. 없으면 두괄식 폴백 — 앞 문장일수록 높다 (p2_outline.card_scores 와 같다)."""
    total = len(units) or 1
    has = any(u.salience is not None for u in units)
    scores = {
        u.unit_id: u.salience if u.salience is not None else round(1.0 - (u.order - 1) / total, 4)
        for u in units
    }
    return scores, not has


def excerpt(
    article: Article,
    *,
    paragraphs: int,
    chars_budget: int,
    broadcast: date,
    order: int,
    topic_label: str = "",
) -> tuple[Segment | None, ExcerptReport]:
    """L3 — 원문 문장을 그대로 이어 붙인 꼭지. 쓸 문장이 없으면 None (드롭).

    1. 리드 = 쓸 수 있는 첫 문장
    2. 나머지 = salience 상위를 예산 안에서. 출력은 원래 순서
    3. 앞 문장이 빠진 문장: 지시어로 시작하면 빼고, 허용 접속어로 시작하면 접속어만 뗀다
    4. 축약형 이름(`김 교수`)이 풀네임 소개 없이 나오면 뺀다
    5. 모든 문장을 `is_verbatim` 으로 원문과 대조한다
    """
    report = ExcerptReport(article_ref=article.article_ref)
    units = sorted(article.units, key=lambda u: u.order)
    fixed: dict[str, str] = {}
    eligible: list[SourceUnit] = []
    for unit in units:
        text, _ = autofix(unit.text)
        reason = _ineligible(text, article.published_at, broadcast)
        if reason:
            report.exclude(reason, unit.unit_id)
            continue
        fixed[unit.unit_id] = text
        eligible.append(unit)
    if not eligible:
        return None, report

    scores, report.salience_fallback = _scores(units)
    lead = eligible[0]
    chosen = {lead.unit_id}
    used = len(fixed[lead.unit_id])
    for unit in sorted(eligible[1:], key=lambda u: (-scores[u.unit_id], u.order)):
        length = len(fixed[unit.unit_id]) + 1
        if used + length <= chars_budget:
            chosen.add(unit.unit_id)
            used += length

    picked = _resolve_context(
        [u for u in units if u.unit_id in chosen], units, fixed, report
    )
    picked = _drop_unintroduced_names(picked, report)
    picked = [(u, s) for u, s in picked if _checked(u, s, report)]
    if not picked:
        return None, report

    report.selected = [u.unit_id for u, _ in picked]
    report.chars = sum(len(s) for _, s in picked) + len(picked) - 1
    turns = _paragraphs(article.article_ref, picked, paragraphs)
    segment = Segment(
        segment_id=f"S{order:02d}",
        article_ref=article.article_ref,
        order=order,
        topic_label=topic_label,
        topic_label_origin="title_fallback",
        level="L3",
        turns=turns,
    )
    return segment, report


def _resolve_context(
    picked: list[SourceUnit],
    units: list[SourceUnit],
    fixed: dict[str, str],
    report: ExcerptReport,
) -> list[tuple[SourceUnit, str]]:
    """앞 문장이 빠진 문장을 정리한다. 지시어 문장을 빼면 그 다음 문장의 앞이 또
    빠지므로, 바뀌지 않을 때까지 되풀이한다."""
    previous = {u.unit_id: units[i - 1].unit_id if i else None for i, u in enumerate(units)}
    current = list(picked)
    while True:
        ids = {u.unit_id for u in current}
        out: list[tuple[SourceUnit, str]] = []
        removed = False
        for unit in current:
            text = fixed[unit.unit_id]
            before = previous[unit.unit_id]
            if before is not None and before not in ids:
                if starts_with_demonstrative(text):
                    report.exclude("지시어 — 앞 문장 없음", unit.unit_id)
                    removed = True
                    continue
                stripped = strip_connective(text)
                if stripped != text:
                    if unit.unit_id not in report.connective_dropped:
                        report.connective_dropped.append(unit.unit_id)
                    text = stripped
            out.append((unit, text))
        if not removed:
            return out
        current = [u for u, _ in out]


def _drop_unintroduced_names(
    picked: list[tuple[SourceUnit, str]], report: ExcerptReport
) -> list[tuple[SourceUnit, str]]:
    """`김 교수` 가 풀네임 소개보다 먼저 나오면 청취자가 누구인지 모른다. 그 문장을 뺀다."""
    out: list[tuple[SourceUnit, str]] = []
    for unit, text in picked:
        named = [(u.unit_id, s) for u, s in out] + [(unit.unit_id, text)]
        late = {f.turn_uid for f in checks.check_name_introduction(named)}
        if unit.unit_id in late:
            report.exclude("이름 소개 없음", unit.unit_id)
            continue
        out.append((unit, text))
    return out


def _checked(unit: SourceUnit, text: str, report: ExcerptReport) -> bool:
    """원문 대조. 실패는 코드 결함이다 — 내보내지 않고 기록한다."""
    if is_verbatim(text, unit.text):
        return True
    report.exclude("원문 대조 실패", unit.unit_id)
    return False


def _paragraphs(
    ref: str, picked: list[tuple[SourceUnit, str]], paragraphs: int
) -> list[Turn]:
    """문장을 순서대로 k 문단에 나눈다. 글자 수가 고르게, 리드 문장은 첫 문단에."""
    k = max(1, min(paragraphs, len(picked)))
    total = sum(len(s) for _, s in picked)
    groups: list[list[tuple[SourceUnit, str]]] = [[]]
    acc = 0
    for index, item in enumerate(picked):
        remaining_items = len(picked) - index
        remaining_groups = k - len(groups)
        boundary = total * len(groups) / k
        if groups[-1] and remaining_groups > 0 and (acc >= boundary or remaining_items <= remaining_groups):
            groups.append([])
        groups[-1].append(item)
        acc += len(item[1])
    return [
        Turn(
            turn_uid=f"{ref}.P{i:02d}",
            article_ref=ref,
            role="NEWS",
            origin="P0",
            verified_by="code",
            text=" ".join(s for _, s in group),
            source_unit_ids=[u.unit_id for u, _ in group],
        )
        for i, group in enumerate(groups, start=1)
    ]
