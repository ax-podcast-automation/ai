"""음량 보정 — 소리로만 드러나는 변경이라 수치로 묶어둔다."""

from __future__ import annotations

import numpy as np
import pytest

from ax_podcast.tts import loudness

RATE = 24_000


def tone(seconds: float, amplitude: float, rate: int = RATE) -> np.ndarray:
    """측정 가능한 신호. 무음은 라우드니스가 -inf 라 테스트 신호로 못 쓴다."""
    t = np.linspace(0.0, seconds, int(rate * seconds), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * 220.0 * t)).astype("float32")


def lufs(wav: np.ndarray, rate: int = RATE) -> float:
    meter = loudness._meter(rate)
    assert meter is not None, "pyloudnorm 이 없으면 이 테스트는 의미가 없다"
    return meter.integrated_loudness(wav)


def rms(wav: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(wav))))


# ── 클립 맞추기 ────────────────────────────────────────────────────────


def test_clips_at_different_levels_end_up_matched():
    """출렁임 제거가 이 모듈의 존재 이유다."""
    clips = [tone(3.0, 0.02), tone(3.0, 0.3), tone(3.0, 0.08)]
    before = [rms(c) for c in clips]
    assert max(before) / min(before) > 10  # 원래는 열 배 넘게 벌어져 있다

    loudness.match_clips(clips, RATE)

    after = [rms(c) for c in clips]
    assert max(after) / min(after) < 1.1  # 보정 후에는 사실상 같다


def test_matched_clips_land_on_the_target():
    clips = [tone(3.0, 0.02), tone(3.0, 0.3)]
    loudness.match_clips(clips, RATE, target_lufs=-19.0)
    for clip in clips:
        assert lufs(clip) == pytest.approx(-19.0, abs=0.5)


def test_short_clips_get_the_median_gain_not_their_own_measurement():
    """짧은 클립의 측정값은 못 믿는다 — BS.1770 게이팅 블록이 400 ms 다.

    자기 값으로 보정하면 그 클립만 도드라진다.
    """
    long_clips = [tone(3.0, 0.05), tone(3.0, 0.05), tone(3.0, 0.05)]
    short = tone(0.3, 0.05)  # 같은 진폭, 측정만 불가능한 길이
    clips = [*long_clips, short]

    report = loudness.match_clips(clips, RATE)

    assert report.median_clips == 1
    assert report.measured_clips == 3
    # 같은 진폭으로 출발했으므로 중앙값 이득을 받으면 긴 클립과 같은 수준이 된다.
    assert rms(clips[-1]) == pytest.approx(rms(clips[0]), rel=0.05)


def test_wild_measurements_fall_back_to_the_median():
    """이득이 MAX_GAIN_DB 를 넘으면 측정이 이상한 것으로 본다."""
    clips = [tone(3.0, 0.05), tone(3.0, 0.05), tone(3.0, 1e-5)]
    report = loudness.match_clips(clips, RATE)
    assert report.median_clips == 1


def test_no_measurable_clip_changes_nothing():
    clips = [tone(0.1, 0.05), tone(0.1, 0.05)]
    originals = [c.copy() for c in clips]
    report = loudness.match_clips(clips, RATE)
    assert report.method == "none"
    for clip, original in zip(clips, originals):
        assert np.array_equal(clip, original)


def test_empty_input_is_not_an_error():
    assert loudness.match_clips([], RATE).method == "none"


# ── 에피소드 정규화 ────────────────────────────────────────────────────


def test_episode_is_normalized_to_the_target():
    clips = [tone(3.0, 0.02), tone(3.0, 0.3)]
    report = loudness.match_clips(clips, RATE)
    episode = np.concatenate([clips[0], np.zeros(RATE, dtype="float32"), clips[1]])

    out = loudness.finalize(episode, RATE, report, target_lufs=-19.0)

    assert lufs(out) == pytest.approx(-19.0, abs=0.5)
    assert report.episode_lufs_after == pytest.approx(-19.0, abs=0.5)


def test_peak_ceiling_is_enforced():
    """-1 dBFS 를 넘기면 Apple Podcasts 기준을 벗어난다."""
    clips = [tone(3.0, 0.9)]
    report = loudness.match_clips(clips, RATE)
    # 일부러 기준보다 크게 만든 뒤 상한이 걸리는지 본다.
    episode = np.concatenate(clips) * 50.0

    out = loudness.finalize(episode, RATE, report, target_lufs=0.0, peak_ceiling_db=-1.0)

    ceiling = 10.0 ** (-1.0 / 20.0)
    assert float(np.max(np.abs(out))) <= ceiling + 1e-6
    assert report.limited


def test_reported_loudness_accounts_for_the_limiter():
    """피크를 깎으면 라우드니스도 내려간다. 보고값이 거짓말을 하면 안 된다."""
    clips = [tone(3.0, 0.9)]
    report = loudness.match_clips(clips, RATE)
    episode = np.concatenate(clips) * 50.0

    out = loudness.finalize(episode, RATE, report, target_lufs=0.0, peak_ceiling_db=-1.0)

    assert report.limited
    assert report.episode_lufs_after == pytest.approx(lufs(out), abs=0.5)


def test_output_stays_float32():
    clips = [tone(2.0, 0.1)]
    report = loudness.match_clips(clips, RATE)
    out = loudness.finalize(np.concatenate(clips), RATE, report)
    assert out.dtype == np.float32


# ── 폴백 ───────────────────────────────────────────────────────────────


def test_rms_fallback_still_removes_the_swing(monkeypatch):
    """pyloudnorm 이 없어도 출렁임은 없앤다. 절대 기준만 포기한다."""
    monkeypatch.setattr(loudness, "_meter", lambda rate: None)

    clips = [tone(3.0, 0.02), tone(3.0, 0.3), tone(3.0, 0.08)]
    report = loudness.match_clips(clips, RATE)

    assert report.method == "RMS"
    after = [rms(c) for c in clips]
    assert max(after) / min(after) < 1.1


def test_rms_fallback_skips_episode_normalization(monkeypatch):
    monkeypatch.setattr(loudness, "_meter", lambda rate: None)
    clips = [tone(3.0, 0.1)]
    report = loudness.match_clips(clips, RATE)
    loudness.finalize(np.concatenate(clips), RATE, report)
    assert report.episode_lufs_after is None


# ── 리포트 ─────────────────────────────────────────────────────────────


def test_summary_names_what_happened():
    clips = [tone(3.0, 0.02), tone(3.0, 0.3)]
    report = loudness.match_clips(clips, RATE)
    loudness.finalize(np.concatenate(clips), RATE, report)
    text = report.summary()
    assert "LUFS" in text and "→" in text
