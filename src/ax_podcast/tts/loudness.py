"""클립 음량을 맞추고 에피소드를 방송 기준으로 정규화한다.

왜 필요한가
----------
클립은 각각 따로 생성된다. 같은 참조 음성을 써도 생성 음량이 매번 다르다.
그대로 이어 붙이면 턴을 넘길 때마다 음량이 출렁이고, 듣는 사람은 그것을
내용보다 먼저 알아챈다 — "편집하지 않은 결과물"로 들린다.

기준값
------
팟캐스트 관행은 스테레오 -16 LUFS (Apple Podcasts 가 ±1 dB 허용) 이고,
모노는 같은 측정값에서 더 크게 들리므로 약 3 LUFS 낮춘 -19 를 쓴다.
우리 출력은 모노이므로 -19 가 기본값이다. true peak 는 -1 dBFS 를 넘기지 않는다.

두 단계로 나누는 이유
--------------------
  1. 클립 맞추기 — 클립 사이의 출렁임을 없앤다. 이게 체감의 대부분이다
  2. 에피소드 전체 정규화 — 묵음까지 포함한 최종 값을 기준에 맞춘다

1 만 하면 묵음 비중에 따라 전체 값이 기준에서 벗어나고, 2 만 하면 클립 사이
출렁임이 그대로 남는다.

짧은 클립을 따로 다루는 이유
---------------------------
ITU-R BS.1770 의 적분 라우드니스는 400 ms 블록을 게이팅해서 구한다. 1 초도 안 되는
클립("네.")은 블록 수가 모자라 측정값이 튀고, 그 값으로 이득을 주면 오히려 그 클립만
도드라진다. 그래서 짧은 클립은 자기 측정값 대신 **긴 클립들의 중앙값 이득**을 쓴다.

이것은 P5 의 선택적 개입 원칙과 같다 — 측정이 신뢰할 수 있는 곳만 측정값으로 고친다.

pyloudnorm 이 없으면
-------------------
RMS 기준으로 클립만 맞추고 LUFS 정규화는 건너뛴다. 출렁임 제거라는 큰 효과는
남고, 절대 기준 맞추기만 빠진다. 소리를 못 만드는 것보다 낫다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: 모노 기준. 스테레오로 내보낸다면 -16 으로 바꾼다.
TARGET_LUFS = -19.0

#: Apple Podcasts 가 요청하는 상한.
PEAK_CEILING_DB = -1.0

#: 이보다 짧은 클립은 자기 측정값을 믿지 않는다 (BS.1770 게이팅 블록 400 ms).
MIN_MEASURABLE_SEC = 1.0

#: 이득이 이 범위를 벗어나면 측정이 이상한 것으로 보고 중앙값으로 되돌린다.
MAX_GAIN_DB = 20.0


@dataclass
class LoudnessReport:
    """무엇을 했는지 숨기지 않는다. 소리로만 드러나는 변경이라 더 그렇다."""

    method: str = "none"
    measured_clips: int = 0
    median_clips: int = 0
    episode_lufs_before: float | None = None
    episode_lufs_after: float | None = None
    peak_db_before: float | None = None
    peak_db_after: float | None = None
    limited: bool = False
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.method == "none":
            return "음량 정규화 안 함"
        bits = [f"음량 {self.method}"]
        if self.episode_lufs_before is not None and self.episode_lufs_after is not None:
            bits.append(f"{self.episode_lufs_before:.1f} → {self.episode_lufs_after:.1f} LUFS")
        if self.limited:
            bits.append("피크 제한 적용")
        return " · ".join(bits)


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _peak_db(wav) -> float:
    import numpy as np

    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    return -float("inf") if peak <= 0 else 20.0 * float(np.log10(peak))


def _meter(rate: int):
    """pyloudnorm 미터. 없으면 None."""
    try:
        import pyloudnorm
    except ImportError:
        return None
    return pyloudnorm.Meter(rate)


def _integrated(meter, wav) -> float | None:
    """적분 라우드니스. 측정 불가(무음·너무 짧음)면 None.

    측정 실패가 렌더링을 깨면 안 된다 — 수십 분짜리 합성이 음량 측정 때문에 버려진다.
    보정을 못 하는 것은 되돌릴 수 있고, 합성을 다시 하는 것은 비싸다.
    """
    import math

    if meter is None:
        return None
    try:
        value = float(meter.integrated_loudness(wav))
    except Exception:  # noqa: BLE001 — 위 주석 참고. 측정은 실패해도 되고 렌더링은 안 된다
        return None
    # 무음이면 -inf 가 나온다.
    return None if math.isnan(value) or math.isinf(value) else value


def match_clips(clips: list, rate: int, *, target_lufs: float = TARGET_LUFS) -> LoudnessReport:
    """클립들의 음량을 서로 맞춘다. 리스트를 제자리에서 바꾼다.

    측정 가능한 클립은 자기 값으로, 짧은 클립은 중앙값 이득으로 맞춘다.
    """
    import numpy as np

    report = LoudnessReport()
    if not clips:
        return report

    meter = _meter(rate)
    if meter is None:
        report.notes.append("pyloudnorm 없음 — RMS 로 클립만 맞춘다 (LUFS 기준 미적용)")
        return _match_by_rms(clips, report)

    report.method = "LUFS"
    gains_db: list[float | None] = []
    for wav in clips:
        long_enough = len(wav) >= rate * MIN_MEASURABLE_SEC
        measured = _integrated(meter, wav) if long_enough else None
        if measured is None:
            gains_db.append(None)
            continue
        gain = target_lufs - measured
        if abs(gain) > MAX_GAIN_DB:
            gains_db.append(None)
            continue
        gains_db.append(gain)

    usable = [g for g in gains_db if g is not None]
    if not usable:
        report.notes.append("측정 가능한 클립이 없다 — 클립 맞추기를 건너뛴다")
        report.method = "none"
        return report

    fallback = float(np.median(usable))
    report.measured_clips = len(usable)
    report.median_clips = len(gains_db) - len(usable)

    for index, gain in enumerate(gains_db):
        applied = fallback if gain is None else gain
        clips[index] = clips[index] * _db_to_linear(applied)

    if report.median_clips:
        report.notes.append(
            f"짧거나 측정이 튄 클립 {report.median_clips}개는 중앙값 이득 "
            f"{fallback:+.1f} dB 를 적용했다"
        )
    return report


def _match_by_rms(clips: list, report: LoudnessReport) -> LoudnessReport:
    """pyloudnorm 없을 때의 폴백. 절대 기준은 못 맞추고 상대 차이만 없앤다."""
    import numpy as np

    report.method = "RMS"
    levels = []
    for wav in clips:
        rms = float(np.sqrt(np.mean(np.square(wav)))) if wav.size else 0.0
        levels.append(rms if rms > 1e-6 else None)

    usable = [v for v in levels if v is not None]
    if not usable:
        report.method = "none"
        return report

    target = float(np.median(usable))
    report.measured_clips = len(usable)
    report.median_clips = len(levels) - len(usable)
    for index, level in enumerate(levels):
        if level is not None:
            clips[index] = clips[index] * (target / level)
    return report


def finalize(
    episode,
    rate: int,
    report: LoudnessReport,
    *,
    target_lufs: float = TARGET_LUFS,
    peak_ceiling_db: float = PEAK_CEILING_DB,
):
    """에피소드 전체를 기준에 맞추고 피크를 제한한다.

    피크는 **샘플 피크**로 잰다. 진짜 true peak 는 오버샘플링해야 나오고 샘플 피크보다
    조금 높다. -1 dBFS 라는 상한 자체가 그 차이를 흡수하는 여유값이라 실무에서 충분하다.
    """
    import numpy as np

    report.peak_db_before = _peak_db(episode)

    if report.method == "LUFS":
        meter = _meter(rate)
        measured = _integrated(meter, episode)
        if measured is not None:
            report.episode_lufs_before = measured
            episode = episode * _db_to_linear(target_lufs - measured)
            report.episode_lufs_after = target_lufs
        else:
            report.notes.append("에피소드 라우드니스를 측정하지 못해 전체 정규화를 건너뛴다")

    ceiling = _db_to_linear(peak_ceiling_db)
    peak = float(np.max(np.abs(episode))) if episode.size else 0.0
    if peak > ceiling:
        episode = episode * (ceiling / peak)
        report.limited = True
        if report.episode_lufs_after is not None:
            # 피크를 깎으면 라우드니스도 같이 내려간다. 보고값을 실제와 맞춘다.
            report.episode_lufs_after -= 20.0 * float(np.log10(peak / ceiling))

    report.peak_db_after = _peak_db(episode)
    return episode.astype("float32")
