"""TTS 실행 계획.

자연스러움은 모델 설정보다 **넘기는 단위**가 더 크게 좌우한다. 실측에서 나온 것이다.

    문장마다 쪼개 생성  → 모델이 문맥을 타지 못해 억양이 뚝뚝 끊긴다
    문장 끝마다 묵음    → 더 끊긴다. 묵음은 화자가 바뀔 때만
    쉼표를 덧붙임       → 모델이 스스로 끊는 호흡과 겹친다

그래서 계획의 단위가 문장이 아니라 묶음이고, 그 계획이 맞는지는 소리를 만들지 않고도
확인할 수 있어야 한다. 이 테스트는 오디오 라이브러리를 import하지 않는다.
"""

from __future__ import annotations

import pytest

from ax_podcast.contracts import EpisodeScript, Segment, Turn
from ax_podcast.tts import TURN_PAUSE_MS, build_plan
from ax_podcast.tts.plan import REF_CHANNELS, REF_SAMPLE_RATE

VOICES = {"ANCHOR": "legacy/tts/anchor_sample.mp3", "REPORTER": "legacy/tts/reporter2_sample.mp3"}


def turn(uid: str, speaker: str, text: str, role: str = "ANSWER") -> Turn:
    return Turn(
        turn_uid=uid,
        speaker=speaker,  # type: ignore[arg-type]
        role=role,  # type: ignore[arg-type]
        origin="P3",
        text=text,
    )


def script_of(*turns: Turn) -> EpisodeScript:
    return EpisodeScript(
        episode_id="E1",
        run_id="r1",
        segments=[
            Segment(
                segment_id="S01",
                article_ref="A01",
                order=1,
                topic_label="교부금",
                turns=list(turns),
            )
        ],
    )


def alternating() -> EpisodeScript:
    return script_of(
        turn("A01.T001", "ANCHOR", "첫 질문입니다. 두 문장째입니다. 세 문장째입니다."),
        turn("A01.T002", "REPORTER", "답변입니다. 두 문장째입니다."),
        turn("A01.T003", "ANCHOR", "후속 질문입니다."),
        turn("A01.T004", "REPORTER", "다시 답변입니다."),
    )


# ── 단위 — 문장이 아니라 묶음 ────────────────────────────────────────


def test_one_call_per_turn_not_per_sentence():
    """쪼개서 생성하고 이어 붙이면 억양이 끊긴다. 묶음을 통째로 넘긴다."""
    plan = build_plan(alternating(), VOICES)
    assert plan.calls == 4

    sentences = sum(t.text.count(".") for t in alternating().all_turns())
    assert sentences > plan.calls, "문장 단위로 쪼갰다면 호출이 더 많았을 것이다"


def test_multi_sentence_turn_stays_one_clip():
    plan = build_plan(alternating(), VOICES)
    assert plan.clips[0].text.count(".") == 3
    assert plan.clips[0].turn_uids == ["A01.T001"]


def test_consecutive_same_speaker_turns_are_merged():
    """사람이 턴을 넣어 화자 연속이 생기면 한 번에 읽어야 흐름이 이어진다."""
    plan = build_plan(
        script_of(
            turn("A01.T001", "ANCHOR", "앞 문장입니다."),
            turn("A01.T002", "ANCHOR", "이어지는 문장입니다."),
            turn("A01.T003", "REPORTER", "답변입니다."),
        ),
        VOICES,
    )
    assert plan.calls == 2
    assert plan.clips[0].turn_uids == ["A01.T001", "A01.T002"]
    assert plan.clips[0].text == "앞 문장입니다. 이어지는 문장입니다."


def test_empty_turns_are_skipped():
    plan = build_plan(
        script_of(
            turn("A01.T001", "ANCHOR", "읽을 내용입니다."),
            turn("A01.T002", "REPORTER", "   "),
        ),
        VOICES,
    )
    assert plan.calls == 1


def test_empty_script_is_reported():
    plan = build_plan(script_of(), VOICES)
    assert plan.calls == 0
    assert any("읽을 내용이 없습니다" in w for w in plan.warnings)


# ── 묵음 — 화자가 바뀔 때만 ──────────────────────────────────────────


def test_pause_goes_between_clips_only():
    """문장 끝마다 0.4초를 넣었더니 억양이 더 끊겼다. 묵음은 묶음 사이에만."""
    plan = build_plan(alternating(), VOICES)
    assert [c.pause_ms for c in plan.clips] == [TURN_PAUSE_MS] * 3 + [0]


def test_last_clip_has_no_trailing_silence():
    """끝나고 숨 쉬지 않는다."""
    plan = build_plan(alternating(), VOICES)
    assert plan.clips[-1].pause_ms == 0


def test_pause_is_configurable():
    plan = build_plan(alternating(), VOICES, pause_ms=500)
    assert plan.clips[0].pause_ms == 500


def test_legacy_pause_value_is_kept():
    assert TURN_PAUSE_MS == 800


# ── 읽을 수 없는 것이 남았는지 ───────────────────────────────────────


def test_leftover_hanja_is_warned_not_blocked():
    """소리를 만들지 못하는 것보다 어색하게 읽는 편이 낫다. 다만 알아야 한다."""
    plan = build_plan(script_of(turn("A01.T001", "ANCHOR", "當局의 발표입니다.")), VOICES)
    assert any("한자" in w for w in plan.warnings)
    assert plan.calls == 1


def test_leftover_english_is_warned():
    plan = build_plan(script_of(turn("A01.T001", "ANCHOR", "GDDR7 사양입니다.")), VOICES)
    assert any("영문" in w for w in plan.warnings)


def test_leftover_symbols_are_warned():
    plan = build_plan(script_of(turn("A01.T001", "ANCHOR", "20.7% 입니다.")), VOICES)
    assert any("기호" in w for w in plan.warnings)


def test_normalized_text_produces_no_warnings():
    """P5a를 거친 문장은 경고가 없어야 한다."""
    from ax_podcast.stages.p5_normalize import normalize_numbers

    raw = "GDP는 20.7% 늘었고 1,200kg 규모입니다. 고운위(고황대회운영위원회)가 밝혔습니다."
    plan = build_plan(script_of(turn("A01.T001", "ANCHOR", normalize_numbers(raw))), VOICES)
    assert plan.warnings == [], plan.warnings


def test_missing_voice_is_warned():
    plan = build_plan(alternating(), {"ANCHOR": "a.mp3"})
    assert any("REPORTER" in w for w in plan.warnings)


# ── 길이 예상 ─────────────────────────────────────────────────────────


def test_duration_includes_pauses():
    plan = build_plan(alternating(), VOICES)
    speech = sum(c.seconds for c in plan.clips)
    assert plan.seconds > speech
    assert plan.seconds - speech == pytest.approx(3 * TURN_PAUSE_MS / 1000)


def test_summary_reads_cleanly():
    plan = build_plan(alternating(), VOICES)
    summary = plan.summary()
    assert "4회 호출" in summary
    assert "분" in summary and "초" in summary


def test_clip_ids_are_ordered_and_name_the_speaker():
    plan = build_plan(alternating(), VOICES)
    assert [c.clip_id for c in plan.clips] == [
        "001_anchor",
        "002_reporter",
        "003_anchor",
        "004_reporter",
    ]


# ── 참조 오디오 규격 ─────────────────────────────────────────────────


def test_reference_audio_spec_matches_the_measurement():
    """스테레오를 그대로 넣으면 음질이 깨진다. 16kHz 모노로 변환해서 넣는다."""
    assert (REF_SAMPLE_RATE, REF_CHANNELS) == (16_000, 1)


def test_plan_does_not_import_audio_libraries():
    """대본까지의 모든 단계는 오디오 라이브러리 없이 검증되어야 한다."""
    import ax_podcast.tts.plan as module

    source = module.__file__
    assert source
    with open(source, encoding="utf-8") as handle:
        body = handle.read()
    for banned in ("import torch", "from pydub", "import soundfile", "qwen_tts"):
        assert banned not in body, banned
