"""Qwen3-TTS 음성 복제 — `legacy/tts/generate_podcast.py` 의 실동작을 옮긴 것.

실측에서 확인된 설정을 바꾸지 않는다.

    모델            Qwen/Qwen3-TTS-12Hz-0.6B-Base
    호출            generate_voice_clone
    참조 오디오      16kHz 모노로 변환해서 넣는다. 스테레오면 음질이 깨진다
    x_vector_only   True
    묶음 단위        한 번에 통째로. 문장으로 쪼개지 않는다
    묵음            화자가 바뀌는 자리에만 0.8초

마지막 둘이 실측으로 얻은 것이다. 쪼개면 억양이 끊기고, 문장마다 묵음을 넣으면
더 끊긴다. 자세한 것은 `tts/plan.py`.

의존성이 없으면 소리를 만들지 않고 계획만 돌려준다 — 대본까지의 모든 단계는
오디오 라이브러리 없이 검증되어야 한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .plan import REF_CHANNELS, REF_SAMPLE_RATE, Clip, TTSPlan

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
DEFAULT_LANGUAGE = "Korean"


@dataclass
class TTSResult:
    """합성 결과. 돌았는지 안 돌았는지를 숨기지 않는다."""

    episode_id: str
    plan: TTSPlan
    clips: list[Path] = field(default_factory=list)
    episode_path: Path | None = None
    skipped_reason: str | None = None
    device: str | None = None

    @property
    def rendered(self) -> bool:
        return self.skipped_reason is None and self.episode_path is not None

    def summary(self) -> str:
        if self.skipped_reason:
            return f"건너뜀 — {self.skipped_reason} (계획: {self.plan.summary()})"
        return f"{len(self.clips)}개 클립 → {self.episode_path} · {self.plan.summary()}"


class QwenVoiceCloner:
    """모델을 한 번 올리고 클립마다 재사용한다. 클립마다 올리면 묶음 수만큼 로딩한다."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        language: str = DEFAULT_LANGUAGE,
        x_vector_only_mode: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_name = model
        self.language = language
        self.x_vector_only_mode = x_vector_only_mode
        self._device_hint = device
        self._model = None
        self._device: str | None = None

    @property
    def device(self) -> str | None:
        return self._device

    def _load(self) -> None:
        if self._model is not None:
            return

        import torch
        from qwen_tts import Qwen3TTSModel

        if self._device_hint:
            device = self._device_hint
        elif torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        self._model = Qwen3TTSModel.from_pretrained(
            self.model_name, device_map=device, dtype=torch.float32
        )
        self._device = device

    def synthesize(self, text: str, ref_audio: Path) -> tuple[object, int]:
        """(파형, 샘플레이트). 묶음 하나를 통째로 넘긴다."""
        self._load()
        wavs, sample_rate = self._model.generate_voice_clone(
            text=text,
            language=self.language,
            ref_audio=str(ref_audio),
            x_vector_only_mode=self.x_vector_only_mode,
        )
        return wavs[0], sample_rate


def prepare_reference(source: Path | str, target: Path) -> Path:
    """참조 오디오를 16kHz 모노 wav로 변환한다.

    목소리 톤이 변조되지 않게 하는 핵심이다. 스테레오를 그대로 넣으면 음질이 깨진다.
    """
    from pydub import AudioSegment

    target.parent.mkdir(parents=True, exist_ok=True)
    audio = AudioSegment.from_file(str(source))
    audio = audio.set_frame_rate(REF_SAMPLE_RATE).set_channels(REF_CHANNELS)
    audio.export(str(target), format="wav")
    return target


def render(
    plan: TTSPlan,
    out_dir: Path | str,
    *,
    cloner: QwenVoiceCloner | None = None,
    keep_clips: bool = True,
) -> TTSResult:
    """계획대로 소리를 만든다. 의존성이 없으면 건너뛰고 계획만 남긴다."""
    out = Path(out_dir)
    result = TTSResult(episode_id=plan.episode_id, plan=plan)

    if not plan.clips:
        result.skipped_reason = "읽을 내용이 없습니다"
        return result

    missing = [s for s in {c.speaker for c in plan.clips} if s not in plan.voices]
    if missing:
        result.skipped_reason = f"참조 음성이 없습니다: {', '.join(sorted(missing))}"
        return result

    try:
        import soundfile  # noqa: F401
        from pydub import AudioSegment
    except ImportError as e:
        result.skipped_reason = f"의존성이 없습니다: {e}"
        return result

    cloner = cloner or QwenVoiceCloner()
    refs: dict[str, Path] = {}
    try:
        for speaker, source in plan.voices.items():
            refs[speaker] = prepare_reference(source, out / "tts" / f"ref_{speaker.lower()}.wav")
    except Exception as e:  # 참조 오디오를 못 읽으면 소리를 만들 수 없다
        result.skipped_reason = f"참조 음성 변환 실패: {e}"
        return result

    import soundfile as sf

    episode = AudioSegment.empty()
    try:
        for clip in plan.clips:
            path = out / "tts" / f"{clip.clip_id}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            wav, sample_rate = cloner.synthesize(clip.text, refs[clip.speaker])
            sf.write(str(path), wav, sample_rate)
            result.clips.append(path)

            episode += AudioSegment.from_wav(str(path))
            if clip.pause_ms:
                # 묵음은 화자가 바뀌는 자리에만. 문장마다 넣으면 억양이 끊긴다.
                episode += AudioSegment.silent(duration=clip.pause_ms)
    except Exception as e:
        result.skipped_reason = f"합성 실패: {e}"
        return result

    result.device = cloner.device
    result.episode_path = out / "tts" / "episode.mp3"
    episode.export(str(result.episode_path), format="mp3")

    if not keep_clips:
        for path in result.clips:
            path.unlink(missing_ok=True)
        result.clips = []
    return result


def voices_from_config(tts: dict, root: Path | str = ".") -> dict[str, str]:
    """config의 참조 음성 경로를 푼다. 상대 경로는 레포 기준이다."""
    voices = tts.get("voices") or {}
    return {
        speaker: str((Path(root) / path).resolve() if not Path(path).is_absolute() else path)
        for speaker, path in voices.items()
    }


def cloner_from_config(tts: dict) -> QwenVoiceCloner:
    return QwenVoiceCloner(
        model=tts.get("model", DEFAULT_MODEL),
        language=tts.get("language", DEFAULT_LANGUAGE),
        x_vector_only_mode=tts.get("x_vector_only_mode", True),
        device=tts.get("device"),
    )


def clip_count(plan: TTSPlan) -> int:
    """호출 수. 묶음 수와 같다 — 문장 수가 아니다."""
    return len(plan.clips)
