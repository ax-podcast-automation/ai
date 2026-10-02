"""TTS 합성 — 오디오 조립 경로.

모델을 부르지 않는다. 가짜 음성 복제기를 끼워 **조립**만 본다 — 클립 파일이 떨어지는가,
묵음이 화자가 바뀌는 자리에만 들어가는가, 에피소드가 하나로 합쳐지는가.

이걸 따로 테스트하는 이유가 있다. 실제 합성은 한 클립에 80초씩 걸려 에피소드 한 편이
두 시간이다. 조립 단계의 버그가 두 시간 뒤에 드러나면 그 두 시간이 버려진다.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ax_podcast.contracts import EpisodeScript, Segment, Turn
from ax_podcast.tts import TURN_PAUSE_MS, build_plan
from ax_podcast.tts.qwen import QwenVoiceCloner, render

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")

RATE = 24_000
CLIP_SECONDS = 0.5


class FakeCloner:
    """모델 자리에 끼운다. 클립마다 길이가 다른 파형을 돌려준다."""

    def __init__(self, rate: int = RATE) -> None:
        self.rate = rate
        self.device = "cpu"
        self.calls: list[tuple[str, str]] = []

    def synthesize(self, text: str, ref_audio: Path, *, speaker: str = ""):
        self.calls.append((speaker, text))
        samples = int(self.rate * CLIP_SECONDS)
        return np.full(samples, 0.1, dtype="float32"), self.rate


def reference(tmp_path: Path, name: str) -> str:
    """참조 음성 자리. 실제 mp3 대신 짧은 wav 를 둔다."""
    path = tmp_path / f"{name}.wav"
    sf.write(str(path), np.zeros(int(16_000 * 0.3), dtype="float32"), 16_000)
    return str(path)


def turn(uid: str, speaker: str, text: str) -> Turn:
    return Turn(
        turn_uid=uid,
        speaker=speaker,  # type: ignore[arg-type]
        role="ANSWER",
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


@pytest.fixture
def voices(tmp_path: Path) -> dict[str, str]:
    return {
        "ANCHOR": reference(tmp_path, "anchor"),
        "REPORTER": reference(tmp_path, "reporter"),
    }


def alternating_plan(voices: dict[str, str]):
    return build_plan(
        script_of(
            turn("A01.T001", "ANCHOR", "앵커 발화입니다."),
            turn("A01.T002", "REPORTER", "리포터 발화입니다."),
            turn("A01.T003", "ANCHOR", "다시 앵커입니다."),
        ),
        voices,
    )


# ── 조립 ──────────────────────────────────────────────────────────────


def test_render_writes_clips_and_the_episode(tmp_path: Path, voices: dict[str, str]):
    cloner = FakeCloner()
    result = render(alternating_plan(voices), tmp_path, cloner=cloner)

    assert result.rendered, result.summary()
    assert len(result.clips) == 3
    assert all(p.exists() for p in result.clips)
    assert result.episode_path and result.episode_path.exists()
    assert result.device == "cpu"


def test_speaker_is_passed_so_icl_mode_can_apply(tmp_path: Path, voices: dict[str, str]):
    """참조 음성의 전사가 화자별로 다르다. 어느 화자인지 넘겨야 ICL 을 고를 수 있다."""
    cloner = FakeCloner()
    render(alternating_plan(voices), tmp_path, cloner=cloner)
    assert [speaker for speaker, _ in cloner.calls] == ["ANCHOR", "REPORTER", "ANCHOR"]


def test_pause_lands_between_clips_only(tmp_path: Path, voices: dict[str, str]):
    """문장 끝마다 묵음을 넣으면 억양이 끊긴다 — 실측. 화자가 바뀌는 자리에만 넣는다."""
    plan = alternating_plan(voices)
    result = render(plan, tmp_path, cloner=FakeCloner())

    data, rate = sf.read(str(result.episode_path), dtype="float32")
    speech = 3 * CLIP_SECONDS
    pauses = 2 * TURN_PAUSE_MS / 1000  # 마지막 클립 뒤에는 없다
    assert rate == RATE
    assert len(data) / rate == pytest.approx(speech + pauses, abs=0.05)


def test_last_clip_has_no_trailing_silence(tmp_path: Path, voices: dict[str, str]):
    """끝나고 숨 쉬지 않는다."""
    plan = build_plan(script_of(turn("A01.T001", "ANCHOR", "하나뿐입니다.")), voices)
    result = render(plan, tmp_path, cloner=FakeCloner())

    data, rate = sf.read(str(result.episode_path), dtype="float32")
    assert len(data) / rate == pytest.approx(CLIP_SECONDS, abs=0.02)


def test_silence_is_actually_quiet(tmp_path: Path, voices: dict[str, str]):
    """묵음 구간이 발화 구간보다 훨씬 조용해야 한다.

    0으로 단정하지 않는다 — 에피소드를 mp3 로 쓰므로 0.1에서 0으로 급변하는 자리에
    손실 압축의 링잉이 남는다. 코덱 특성이지 조립 버그가 아니다.
    """
    plan = alternating_plan(voices)
    result = render(plan, tmp_path, cloner=FakeCloner())
    data, rate = sf.read(str(result.episode_path), dtype="float32")

    speech = float(np.abs(data[int(rate * 0.1) : int(rate * 0.4)]).max())
    gap_start = int(rate * CLIP_SECONDS) + int(rate * 0.1)
    silence = float(np.abs(data[gap_start : gap_start + int(rate * 0.5)]).max())

    assert speech > 0.05, speech
    assert silence < speech / 10, (silence, speech)


def test_clips_can_be_discarded(tmp_path: Path, voices: dict[str, str]):
    result = render(alternating_plan(voices), tmp_path, cloner=FakeCloner(), keep_clips=False)
    assert result.clips == []
    assert result.episode_path.exists()


def test_differing_clip_rates_are_resampled(tmp_path: Path, voices: dict[str, str]):
    """클립마다 샘플레이트가 다르면 이어 붙일 때 길이가 어긋난다."""

    class Drifting(FakeCloner):
        def synthesize(self, text, ref_audio, *, speaker=""):
            self.calls.append((speaker, text))
            rate = 16_000 if len(self.calls) % 2 else RATE
            return np.full(int(rate * CLIP_SECONDS), 0.1, dtype="float32"), rate

    result = render(alternating_plan(voices), tmp_path, cloner=Drifting())
    data, rate = sf.read(str(result.episode_path), dtype="float32")
    expected = 3 * CLIP_SECONDS + 2 * TURN_PAUSE_MS / 1000
    assert len(data) / rate == pytest.approx(expected, abs=0.05)


# ── 참조 음성 ─────────────────────────────────────────────────────────


def test_reference_is_converted_to_16k_mono(tmp_path: Path):
    """아카이브 샘플이 44.1kHz 스테레오다. 그대로 넣으면 음질이 깨진다."""
    from ax_podcast.tts.plan import REF_CHANNELS, REF_SAMPLE_RATE
    from ax_podcast.tts.qwen import prepare_reference

    source = tmp_path / "stereo.wav"
    stereo = np.zeros((44_100, 2), dtype="float32")
    stereo[:, 0] = 0.2
    sf.write(str(source), stereo, 44_100)

    target = prepare_reference(source, tmp_path / "out" / "ref.wav")
    data, rate = sf.read(str(target), dtype="float32")
    assert rate == REF_SAMPLE_RATE
    assert data.ndim == REF_CHANNELS
    assert len(data) == pytest.approx(REF_SAMPLE_RATE, rel=0.01), "1초가 1초로 남아야 한다"


def test_unreadable_reference_is_reported_not_crashed(tmp_path: Path):
    plan = build_plan(
        script_of(turn("A01.T001", "ANCHOR", "발화입니다.")),
        {"ANCHOR": str(tmp_path / "없는파일.mp3")},
    )
    result = render(plan, tmp_path, cloner=FakeCloner())
    assert not result.rendered
    assert "참조 음성 변환 실패" in result.skipped_reason


def test_missing_voice_skips_before_loading_the_model(tmp_path: Path):
    """모델을 올리기 전에 막아야 한다. 올리는 데 시간이 든다."""
    plan = build_plan(script_of(turn("A01.T001", "ANCHOR", "발화입니다.")), {})
    cloner = FakeCloner()
    result = render(plan, tmp_path, cloner=cloner)

    assert not result.rendered
    assert "참조 음성이 없습니다" in result.skipped_reason
    assert cloner.calls == []


def test_empty_plan_is_reported(tmp_path: Path, voices: dict[str, str]):
    result = render(build_plan(script_of(), voices), tmp_path, cloner=FakeCloner())
    assert not result.rendered
    assert "읽을 내용이 없습니다" in result.skipped_reason


def test_synthesis_failure_keeps_the_clips_made_so_far(tmp_path: Path, voices: dict[str, str]):
    """두 시간짜리 작업이다. 중간에 실패해도 만든 것은 남아야 한다."""

    class FailsOnSecond(FakeCloner):
        def synthesize(self, text, ref_audio, *, speaker=""):
            self.calls.append((speaker, text))
            if len(self.calls) == 2:
                raise RuntimeError("의도된 실패")
            return np.full(int(RATE * CLIP_SECONDS), 0.1, dtype="float32"), RATE

    result = render(alternating_plan(voices), tmp_path, cloner=FailsOnSecond())
    assert not result.rendered
    assert "합성 실패" in result.skipped_reason
    assert len(result.clips) == 1 and result.clips[0].exists()


# ── ICL 모드 선택 ─────────────────────────────────────────────────────


def test_icl_is_off_without_a_transcript():
    """틀린 전사로 ICL 을 켜면 모델이 그 텍스트를 읽은 것으로 간주해 발음이 망가진다."""
    cloner = QwenVoiceCloner(x_vector_only_mode=False, ref_texts={})
    assert cloner.mode_for("ANCHOR") == (True, None)


def test_icl_turns_on_when_a_transcript_exists():
    cloner = QwenVoiceCloner(
        x_vector_only_mode=False, ref_texts={"ANCHOR": "앵커 샘플에서 말한 내용"}
    )
    assert cloner.mode_for("ANCHOR") == (False, "앵커 샘플에서 말한 내용")
    assert cloner.mode_for("REPORTER") == (True, None), "전사가 없는 화자는 음색만"


def test_x_vector_only_wins_when_explicitly_set():
    """true 로 두면 전사가 있어도 음색만 쓴다. 아카이브 설정이 이것이다."""
    cloner = QwenVoiceCloner(x_vector_only_mode=True, ref_texts={"ANCHOR": "전사"})
    assert cloner.mode_for("ANCHOR") == (True, None)
