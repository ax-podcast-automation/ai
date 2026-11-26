"""Modal 클라우드 GPU 로 합성한다 — `tts.backend: modal`.

배포한 서버에 GPU 가 없을 때 쓴다. 이 기계에서는 소리를 만들지 않고 **클립 합성만**
Modal 로 보낸다. 참조 음성 변환, 음량 맞추기, 이어 붙이기, 타임라인은 `qwen.render`
가 그대로 이 기계에서 한다 — 원격으로 보내는 것이 적을수록 로컬과 결과가 같다.

원격 쪽은 `deploy/modal_tts.py` 다. 거기서도 `QwenVoiceCloner` 를 그대로 쓰므로
모델·ICL 판단(`mode_for`)이 로컬과 같다.

    로컬 CPU (Core Ultra 5, 1.7B)   실시간의 약 10배 — 3분 20초 에피소드에 35분
    aurora 3090 (1.7B, float32)     실시간의 약 2배

클립을 한꺼번에 넘기면 Modal 이 여러 컨테이너에 나눠 돌리고, 결과는 계획 순서대로
돌아온다. 컨테이너 수 상한은 배포 쪽 `AX_TTS_MAX_CONTAINERS` 다.

인증은 Modal 클라이언트가 한다 — `MODAL_TOKEN_ID`·`MODAL_TOKEN_SECRET` 환경 변수나
`~/.modal.toml`. 이 모듈은 키를 읽지도 남기지도 않는다.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

DEFAULT_APP = "ax-podcast-tts"
CLASS_NAME = "Synth"


class ModalVoiceCloner:
    """`QwenVoiceCloner` 자리에 끼운다. 모델은 원격에 있다."""

    def __init__(
        self,
        *,
        model: str,
        language: str,
        x_vector_only_mode: bool = True,
        ref_texts: dict[str, str] | None = None,
        app_name: str = DEFAULT_APP,
    ) -> None:
        self.settings = {
            "model": model,
            "language": language,
            "x_vector_only_mode": bool(x_vector_only_mode),
            "ref_texts": dict(ref_texts or {}),
        }
        self.app_name = app_name
        self._device: str | None = None

    @property
    def device(self) -> str | None:
        """원격이 알려준 장치. `modal:L4:cuda` 꼴이다."""
        return self._device

    def synthesize(self, text: str, ref_audio: Path, *, speaker: str = ""):
        return next(iter(self.synthesize_many([(text, ref_audio, speaker)])))

    def synthesize_many(
        self, jobs: Iterable[tuple[str, Path | str, str]]
    ) -> Iterator[tuple[object, int]]:
        """(텍스트, 참조 wav, 화자) 묶음 → 계획 순서대로 (파형, 샘플레이트)."""
        import modal
        import numpy as np

        synth = modal.Cls.from_name(self.app_name, CLASS_NAME)()
        refs: dict[str, bytes] = {}
        args = []
        for text, ref_audio, speaker in jobs:
            key = str(ref_audio)
            if key not in refs:
                refs[key] = Path(ref_audio).read_bytes()
            args.append((text, refs[key], speaker))

        # 파형은 float32 바이트로 받는다. numpy 객체를 그대로 받으면 원격과 이 기계의
        # numpy 버전이 다를 때 역직렬화가 깨질 수 있다.
        for out in synth.synthesize.starmap(
            args, kwargs={"settings": self.settings}, order_outputs=True
        ):
            self._device = out.get("device")
            yield np.frombuffer(out["pcm"], dtype="<f4").copy(), int(out["sample_rate"])
