"""TTS 실행 계획 — 무엇을 어떤 단위로 넘길 것인가.

여기가 자연스러움을 좌우한다. 음성 모델 설정보다 **넘기는 단위**가 더 큰 영향을 준다.

실측에서 배운 것
---------------
1. **문장마다 쪼개지 말 것.** 쪼개서 생성하고 이어 붙이면 모델이 문맥을 타지 못해
   억양이 뚝뚝 끊기고 기계처럼 들린다. `legacy/tts/generate_podcast.py` 주석이
   같은 말을 하고("문장 쪼개기 삭제!"), 장문 합성 연구도 같다 — 쪼갤 수밖에 없을 때는
   앞 문맥을 이어 붙여야 운율이 유지된다.

2. **문장 끝마다 묵음을 넣지 말 것.** 0.4초씩 강제로 넣었더니 억양이 더 끊겼다.
   묵음은 **화자가 바뀌는 자리**에만 넣는다.

3. **쉼표를 덧붙이지 말 것.** 모델이 쉼표 없는 자리에서도 알아서 호흡을 끊는다.
   P5가 구두점을 건드리지 않는 이유다.

그래서 계획의 단위는 문장이 아니라 **묶음(render group)** 이다. 같은 화자가 연속하는
턴을 한 번에 넘기고, 묶음 사이에만 pause를 둔다.

이 모듈은 오디오 라이브러리를 import하지 않는다. 계획이 맞는지는 소리를 만들지 않고도
확인할 수 있어야 한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..contracts import EpisodeScript, Turn
from ..text import budget

#: 화자가 바뀌는 자리의 묵음. legacy 실측값이다.
TURN_PAUSE_MS = 800

#: 참조 오디오 규격. 스테레오를 그대로 넣으면 음질이 깨진다.
REF_SAMPLE_RATE = 16_000
REF_CHANNELS = 1


@dataclass
class Clip:
    """한 번의 TTS 호출. 묶음 하나가 클립 하나다."""

    clip_id: str
    speaker: str
    text: str
    turn_uids: list[str] = field(default_factory=list)
    #: 이 클립 뒤에 넣을 묵음. 마지막 클립은 0이다.
    pause_ms: int = TURN_PAUSE_MS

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
    script: EpisodeScript, voices: dict[str, str], *, pause_ms: int = TURN_PAUSE_MS
) -> TTSPlan:
    """대본을 클립 목록으로. 묶음 단위이고 문장 단위가 아니다."""
    plan = TTSPlan(episode_id=script.episode_id, voices=dict(voices))

    groups = [g for g in _speaker_runs(script) if _group_text(g)]
    for index, group in enumerate(groups, start=1):
        speaker = group[0].speaker
        if speaker not in voices:
            plan.warnings.append(f"{speaker} 참조 음성이 없습니다")
        plan.clips.append(
            Clip(
                clip_id=f"{index:03d}_{speaker.lower()}",
                speaker=speaker,
                text=_group_text(group),
                turn_uids=[t.turn_uid for t in group],
                # 마지막 클립 뒤에는 묵음을 두지 않는다. 끝나고 숨 쉬지 않는다.
                pause_ms=pause_ms if index < len(groups) else 0,
            )
        )

    if not plan.clips:
        plan.warnings.append("읽을 내용이 없습니다")
    _check_unreadable(plan)
    return plan


def _speaker_runs(script: EpisodeScript) -> list[list[Turn]]:
    """턴 하나가 클립 하나다. 1인 낭독은 화자가 하나라 화자 묶음이 의미가 없다 —
    묶으면 2~3분이 한 번에 생성돼 장문 드리프트가 생긴다 (render_single_anchor 참고).
    6단계에서 전환 멘트를 첫 문단에 붙이고 경계별 쉼을 넣는다."""
    return [[turn] for turn in script.all_turns()]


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
