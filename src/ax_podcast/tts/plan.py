"""TTS 실행 계획 — 무엇을 어떤 단위로 넘길 것인가.

여기가 자연스러움을 좌우한다. 음성 모델 설정보다 **넘기는 단위**가 더 큰 영향을 준다.

실측에서 배운 것
---------------
1. **문장마다 쪼개지 말 것.** 쪼개서 생성하고 이어 붙이면 모델이 문맥을 타지 못해
   억양이 뚝뚝 끊기고 기계처럼 들린다. `legacy/tts/generate_podcast.py` 주석이
   같은 말을 하고("문장 쪼개기 삭제!"), 장문 합성 연구도 같다.

2. **2~3분을 한 번에 넘기지도 말 것.** 1인 낭독은 화자가 하나라 화자 묶음으로 넘기면
   에피소드 전체가 클립 하나가 되고, 장문 드리프트·조기 종료 위험이 커진다
   (tools/render_single_anchor.py, VOU 데모).

3. **문장 끝마다 묵음을 넣지 말 것.** 0.4초씩 강제로 넣었더니 억양이 더 끊겼다.
   묵음은 **클립 경계**에만, 경계의 종류에 따라 다르게 넣는다.

4. **쉼표를 덧붙이지 말 것.** 모델이 쉼표 없는 자리에서도 알아서 호흡을 끊는다.

그래서 계획의 단위는 **문단**이다 (설계안 §2-4).

    오프닝     클립 1
    기사 문단  문단마다 클립 1. 전환 멘트("다음 소식입니다.")는 별도 클립이 아니라
               그 기사 첫 문단 앞에 붙인다 — 짧은 문장을 따로 생성하면 억양이 튄다
    클로징     클립 1

묵음(ms)은 VOU 데모 값이 기본이다. 감으로 정한 초기값이고 레퍼런스 실측 전이다.

    오프닝 뒤 900 · 같은 기사 안 500 · 기사 경계 1000 · 클로징 앞 1000 · 마지막 0

이 모듈은 오디오 라이브러리를 import하지 않는다. 계획이 맞는지는 소리를 만들지 않고도
확인할 수 있어야 한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..contracts import EpisodeScript, Turn
from ..text import budget

#: 경계 종류별 묵음. config 의 `tts.pause_ms` 가 덮어쓴다.
PAUSE_MS = {
    "after_opening": 900,
    "within_article": 500,
    "between_articles": 1000,
    "before_closing": 1000,
}

#: 참조 오디오 규격. 스테레오를 그대로 넣으면 음질이 깨진다.
REF_SAMPLE_RATE = 16_000
REF_CHANNELS = 1


@dataclass
class Clip:
    """한 번의 TTS 호출. 문단 하나(또는 오프닝·클로징)가 클립 하나다."""

    clip_id: str
    speaker: str
    text: str
    turn_uids: list[str] = field(default_factory=list)
    #: OPENING · NEWS · CLOSING. 묵음을 정하는 기준이다.
    kind: str = "NEWS"
    article_ref: str | None = None
    #: 이 클립 뒤에 넣을 묵음. 마지막 클립은 0이다.
    pause_ms: int = 0

    @property
    def chars(self) -> int:
        return len(self.text)

    @property
    def seconds(self) -> float:
        return budget.seconds_for_chars(self.chars)


@dataclass
class TTSPlan:
    """에피소드 하나의 실행 계획."""

    episode_id: str
    clips: list[Clip] = field(default_factory=list)
    voices: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.clips)

    @property
    def chars(self) -> int:
        return sum(c.chars for c in self.clips)

    @property
    def seconds(self) -> float:
        speech = sum(c.seconds for c in self.clips)
        pauses = sum(c.pause_ms for c in self.clips) / 1000
        return speech + pauses

    def human_duration(self) -> str:
        total = round(self.seconds)
        return f"{total // 60}분 {total % 60}초"

    def summary(self) -> str:
        bits = [f"{self.calls}회 호출", f"{self.chars:,}자", self.human_duration()]
        if self.warnings:
            bits.append(f"경고 {len(self.warnings)}건")
        return " · ".join(bits)


def build_plan(
    script: EpisodeScript,
    voices: dict[str, str],
    *,
    pause_ms: dict[str, int] | None = None,
) -> TTSPlan:
    """대본을 클립 목록으로. 문단 단위이고 문장 단위가 아니다."""
    pause = {**PAUSE_MS, **(pause_ms or {})}
    plan = TTSPlan(episode_id=script.episode_id, voices=dict(voices))

    groups: list[tuple[str, str | None, list[Turn]]] = []
    if script.opening:
        groups.append(("OPENING", None, list(script.opening)))
    for segment in script.segments:
        pending: list[Turn] = []
        for turn in segment.turns:
            if turn.role == "TRANSITION":
                pending.append(turn)  # 다음 문단 앞에 붙인다
                continue
            groups.append(("NEWS", segment.article_ref, [*pending, turn]))
            pending = []
    if script.closing:
        groups.append(("CLOSING", None, list(script.closing)))

    groups = [g for g in groups if _group_text(g[2])]
    for index, (kind, ref, turns) in enumerate(groups, start=1):
        speaker = turns[-1].speaker
        if speaker not in voices and f"{speaker} 참조 음성이 없습니다" not in plan.warnings:
            plan.warnings.append(f"{speaker} 참조 음성이 없습니다")
        plan.clips.append(
            Clip(
                clip_id=_clip_id(index, kind, turns),
                speaker=speaker,
                text=_group_text(turns),
                turn_uids=[t.turn_uid for t in turns],
                kind=kind,
                article_ref=ref,
            )
        )
    for index, clip in enumerate(plan.clips):
        clip.pause_ms = _pause_after(plan.clips, index, pause)

    if not plan.clips:
        plan.warnings.append("읽을 내용이 없습니다")
    _check_unreadable(plan)
    return plan


def _clip_id(index: int, kind: str, turns: list[Turn]) -> str:
    """`01_opening` · `02_a01_p01` · `08_closing`. 파일 이름이 되므로 순서대로 정렬된다."""
    if kind == "NEWS":
        return f"{index:02d}_{turns[-1].turn_uid.lower().replace('.', '_')}"
    return f"{index:02d}_{kind.lower()}"


def _pause_after(clips: list[Clip], index: int, pause: dict[str, int]) -> int:
    """클립 뒤 묵음. 오프닝 뒤·클로징 앞·기사 경계는 길게, 같은 기사 안은 짧게, 마지막은 0.

    tools/render_single_anchor.py 의 `_pause_after` 와 같은 규칙이다 (VOU 데모).
    """
    if index == len(clips) - 1:
        return 0
    here, nxt = clips[index], clips[index + 1]
    if here.kind == "OPENING":
        return int(pause["after_opening"])
    if nxt.kind == "CLOSING":
        return int(pause["before_closing"])
    if here.article_ref and here.article_ref == nxt.article_ref:
        return int(pause["within_article"])
    return int(pause["between_articles"])


def _group_text(group: list[Turn]) -> str:
    """묶음 하나를 한 문자열로. 모델이 통째로 받아야 억양이 이어진다."""
    return " ".join(t.text.strip() for t in group if t.text.strip()).strip()


#: TTS가 읽지 못하거나 엉뚱하게 읽는 문자. P5a를 거쳤으면 남아 있지 않아야 한다.
UNREADABLE = {
    "한자": "一-鿿",
    "영문": "A-Za-z",
    "괄호": r"()\[\]",
    "기호": "%&~·",
}


def _check_unreadable(plan: TTSPlan) -> None:
    """P5a가 치우지 못한 것이 남았는지 본다.

    막지 않는다 — 소리를 만들지 못하는 것보다 어색하게 읽는 편이 낫다.
    다만 무엇이 남았는지는 알아야 P5a 규칙을 늘릴 수 있다.
    """
    import re

    for clip in plan.clips:
        for label, charset in UNREADABLE.items():
            if found := re.findall(f"[{charset}]+", clip.text):
                plan.warnings.append(
                    f"{clip.clip_id}: {label} 남음 — {', '.join(sorted(set(found))[:3])}"
                )


def clip_path(root: Path | str, clip: Clip) -> Path:
    return Path(root) / "tts" / f"{clip.clip_id}.wav"
