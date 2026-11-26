"""Qwen3-TTS 음성 복제 — `legacy/tts/generate_podcast.py` 의 실동작을 옮긴 것.

실측에서 확인된 설정을 바꾸지 않는다.

    모델            Qwen/Qwen3-TTS-12Hz-0.6B-Base
    호출            generate_voice_clone
    참조 오디오      16kHz 모노로 변환해서 넣는다. 스테레오면 음질이 깨진다
    x_vector_only   True (아카이브 설정). 아래 참고
    묶음 단위        한 번에 통째로. 문장으로 쪼개지 않는다
    묵음            화자가 바뀌는 자리에만 0.8초

참조 음성이 무엇을 전달하는가 — 설정에 달렸다
--------------------------------------------
패키지 소스가 두 모드를 명시한다.

    x_vector_only_mode=True   화자 임베딩**만** 쓴다. ref_text·ref_code 는 무시된다.
                              → **음색만 전달되고 말투·억양은 전달되지 않는다.**
                                 억양은 전부 텍스트(구두점)와 모델의 prior 에서 나온다
    x_vector_only_mode=False  ICL 모드가 자동으로 켜진다. ref_text 가 **필수**다 —
                              모델이 참조 텍스트 + 참조 speech code 를 조건으로 이어 쓴다.
                              → 말투가 전달될 수 있다

아카이브 코드가 True 였으므로 지금까지 참조 음성은 음색만 바꿨다. 말투를 가져오려면
False 로 두고 **참조 음성의 전사**를 줘야 한다. 전사가 없으면 켤 수 없으므로 config 에
`ref_texts` 로 받고, 없으면 True 로 되돌린다 — 틀린 전사로 ICL 을 켜면 발음이 망가진다.

마지막 둘이 실측으로 얻은 것이다. 쪼개면 억양이 끊기고, 문장마다 묵음을 넣으면
더 끊긴다. 자세한 것은 `tts/plan.py`.

의존성이 없으면 소리를 만들지 않고 계획만 돌려준다 — 대본까지의 모든 단계는
오디오 라이브러리 없이 검증되어야 한다.

오디오 입출력을 pydub 로 하지 않는다
----------------------------------
legacy 코드는 pydub 을 썼고 그러면 **ffmpeg 가 시스템에 깔려 있어야 한다.** mp3 읽기와
쓰기 둘 다 외부 실행 파일을 타므로, 환경마다 되기도 안 되기도 한다.

`soundfile`(libsndfile 1.2)이 mp3 를 직접 읽고 쓴다. 리샘플링은 `soxr` 가 한다.
둘 다 바퀴로 설치되는 파이썬 패키지라 시스템 의존이 사라진다. 참조 음성이
44.1kHz 스테레오인 것도 여기서 처리한다 — 그대로 넣으면 음질이 깨진다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import loudness
from .plan import REF_CHANNELS, REF_SAMPLE_RATE, Clip, TTSPlan
from .timeline import ClipAudio, find_silences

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
    loudness: loudness.LoudnessReport | None = None
    #: 클립마다 에피소드 안의 위치와 묵음. 문장 타임라인(`timeline.py`)의 재료다.
    clip_audio: list[ClipAudio] = field(default_factory=list)

    @property
    def rendered(self) -> bool:
        return self.skipped_reason is None and self.episode_path is not None

    def summary(self) -> str:
        if self.skipped_reason:
            return f"건너뜀 — {self.skipped_reason} (계획: {self.plan.summary()})"
        bits = [f"{len(self.clips)}개 클립 → {self.episode_path}", self.plan.summary()]
        if self.loudness is not None:
            bits.append(self.loudness.summary())
        return " · ".join(bits)


class QwenVoiceCloner:
    """모델을 한 번 올리고 클립마다 재사용한다. 클립마다 올리면 묶음 수만큼 로딩한다."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        language: str = DEFAULT_LANGUAGE,
        x_vector_only_mode: bool = True,
        ref_texts: dict[str, str] | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model
        self.language = language
        self.x_vector_only_mode = x_vector_only_mode
        #: 화자 → 참조 음성의 전사. ICL 모드에 필수다.
        self.ref_texts = dict(ref_texts or {})
        self._device_hint = device
        self._model = None
        self._device: str | None = None

    def mode_for(self, speaker: str) -> tuple[bool, str | None]:
        """(x_vector_only_mode, ref_text). 전사가 없으면 ICL 을 켜지 않는다.

        틀린 전사로 ICL 을 켜면 모델이 그 텍스트를 읽은 것으로 간주해 발음이 망가진다.
        말투를 얻으려다 내용을 잃는 거래는 하지 않는다.
        """
        ref_text = self.ref_texts.get(speaker)
        if self.x_vector_only_mode or not ref_text:
            return True, None
        return False, ref_text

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

    def synthesize(
        self, text: str, ref_audio: Path, *, speaker: str = ""
    ) -> tuple[object, int]:
        """(파형, 샘플레이트). 묶음 하나를 통째로 넘긴다."""
        self._load()
        x_vector_only, ref_text = self.mode_for(speaker)
        wavs, sample_rate = self._model.generate_voice_clone(
            text=text,
            language=self.language,
            ref_audio=str(ref_audio),
            ref_text=ref_text,
            x_vector_only_mode=x_vector_only,
        )
        return wavs[0], sample_rate


def prepare_reference(source: Path | str, target: Path) -> Path:
    """참조 오디오를 16kHz 모노 wav로 변환한다.

    목소리 톤이 변조되지 않게 하는 핵심이다. 아카이브의 두 샘플은 44.1kHz 스테레오이고,
    그대로 넣으면 음질이 깨진다.
    """
    import soundfile as sf
    import soxr

    target.parent.mkdir(parents=True, exist_ok=True)
    data, rate = sf.read(str(source), dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if REF_CHANNELS == 1 else data
    if rate != REF_SAMPLE_RATE:
        mono = soxr.resample(mono, rate, REF_SAMPLE_RATE)
    sf.write(str(target), mono, REF_SAMPLE_RATE)
    return target


def render(
    plan: TTSPlan,
    out_dir: Path | str,
    *,
    cloner: QwenVoiceCloner | None = None,
    keep_clips: bool = True,
    target_lufs: float = loudness.TARGET_LUFS,
    peak_ceiling_db: float = loudness.PEAK_CEILING_DB,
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
        import numpy as np
        import soundfile as sf
        import soxr  # noqa: F401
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

    # 합성을 먼저 끝내고 음량을 맞춘 뒤에 이어 붙인다. 클립 하나의 이득을 정하려면
    # 다른 클립들의 측정값이 필요하므로(짧은 클립은 중앙값을 쓴다) 순서가 이래야 한다.
    waves: list = []
    clip_dir = out / "tts"
    episode_rate: int | None = None
    jobs = [(clip.text, refs[clip.speaker], clip.speaker) for clip in plan.clips]
    try:
        # 원격 합성기(modal_remote)는 클립을 한꺼번에 받아 여러 GPU 에 나눠 돌린다.
        # 결과는 계획 순서대로 하나씩 온다 — 받는 대로 써야 중간 실패에도 앞 클립이 남는다.
        if hasattr(cloner, "synthesize_many"):
            stream = cloner.synthesize_many(jobs)
        else:
            stream = (cloner.synthesize(t, r, speaker=s) for t, r, s in jobs)
        # strict: 원격이 클립을 덜 돌려주면 조용히 짧은 에피소드가 되지 않게 실패로 본다.
        for clip, (wav, sample_rate) in zip(plan.clips, stream, strict=True):
            path = clip_dir / f"{clip.clip_id}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            wav = np.asarray(wav, dtype="float32").reshape(-1)
            if episode_rate is None:
                episode_rate = sample_rate
            elif sample_rate != episode_rate:
                wav = soxr.resample(wav, sample_rate, episode_rate)
            # 합성 직후에 쓴다. 중간에 실패해도 그때까지 만든 것은 남아야 한다 —
            # 한 에피소드가 수십 분이라 다시 돌리는 비용이 크다. 음량 보정은 아래에서
            # 같은 경로에 덮어쓴다.
            sf.write(str(path), wav, episode_rate)
            result.clips.append(path)
            waves.append(wav)
    except Exception as e:
        result.skipped_reason = f"합성 실패: {e}"
        return result

    episode_rate = episode_rate or 24_000
    report = loudness.match_clips(waves, episode_rate, target_lufs=target_lufs)

    # 보정한 값으로 클립을 다시 쓴다. 따로 들어볼 때도 에피소드와 음량이 같아야 한다.
    pieces: list = []
    offset = 0  # 샘플. ms 로 바꾸며 반올림하면 클립마다 오차가 쌓인다
    for path, clip, wav in zip(result.clips, plan.clips, waves):
        sf.write(str(path), wav, episode_rate)
        pieces.append(wav)
        # 이어 붙이기 전에 잰다. 뒤의 정규화·피크 제한은 이득만 바꾸고 길이는 그대로다.
        result.clip_audio.append(
            ClipAudio(
                clip_id=clip.clip_id,
                offset_ms=round(offset * 1000 / episode_rate),
                duration_ms=round(len(wav) * 1000 / episode_rate),
                silences=find_silences(wav, episode_rate),
            )
        )
        offset += len(wav) + int(episode_rate * clip.pause_ms / 1000)
        if clip.pause_ms:
            # 묵음은 화자가 바뀌는 자리에만. 문장마다 넣으면 억양이 끊긴다.
            pieces.append(np.zeros(int(episode_rate * clip.pause_ms / 1000), dtype="float32"))

    episode = loudness.finalize(
        np.concatenate(pieces),
        episode_rate,
        report,
        target_lufs=target_lufs,
        peak_ceiling_db=peak_ceiling_db,
    )

    result.device = cloner.device
    result.loudness = report
    result.episode_path = clip_dir / "episode.mp3"
    sf.write(str(result.episode_path), episode, episode_rate)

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


def cloner_from_config(tts: dict):
    """`tts.backend` — local(기본, 이 기계의 GPU/CPU) 또는 modal(Modal 클라우드 GPU)."""
    backend = tts.get("backend", "local")
    if backend == "modal":
        from .modal_remote import DEFAULT_APP, ModalVoiceCloner

        return ModalVoiceCloner(
            model=tts.get("model", DEFAULT_MODEL),
            language=tts.get("language", DEFAULT_LANGUAGE),
            x_vector_only_mode=tts.get("x_vector_only_mode", True),
            ref_texts=tts.get("ref_texts") or {},
            app_name=tts.get("modal_app", DEFAULT_APP),
        )
    if backend != "local":
        raise ValueError(f"tts.backend 는 local 또는 modal 이어야 합니다: {backend!r}")
    return QwenVoiceCloner(
        model=tts.get("model", DEFAULT_MODEL),
        language=tts.get("language", DEFAULT_LANGUAGE),
        x_vector_only_mode=tts.get("x_vector_only_mode", True),
        ref_texts=tts.get("ref_texts") or {},
        device=tts.get("device"),
    )


def clip_count(plan: TTSPlan) -> int:
    """호출 수. 묶음 수와 같다 — 문장 수가 아니다."""
    return len(plan.clips)
