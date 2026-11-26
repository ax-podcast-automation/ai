"""Modal 에 올리는 TTS 합성기 — `tts.backend: modal` 의 원격 쪽.

받는 것   클립 텍스트 · 16kHz 모노 참조 wav 바이트 · 화자 · 합성 설정
돌려주는 것 float32 파형 바이트 · 샘플레이트 · 장치

모델 판단은 패키지의 `QwenVoiceCloner` 를 그대로 쓴다 — 로컬과 원격이 같은 코드로
ICL 을 켜고 끈다. 음량·이어 붙이기는 호출한 쪽(`qwen.render`)이 한다.

배포 (레포 루트에서, `ax_podcast` 를 이미지에 넣으려면 PYTHONPATH 가 필요하다)

    PYTHONPATH=src modal deploy deploy/modal_tts.py

한 문장 시험 (refs/anchor.wav 로 합성해 modal_smoke.wav 를 남긴다. refs/ 는 git 에 없다)

    PYTHONPATH=src modal run deploy/modal_tts.py --ref <참조 wav>

배포할 때 바꿀 수 있는 것

    AX_TTS_GPU              GPU 종류. 기본 L4 (24GB). A10G·L40S 등
    AX_TTS_MAX_CONTAINERS   한 번에 띄울 컨테이너 상한. 기본 3. 컨테이너마다 모델을
                            새로 올리므로(수십 초) 무작정 늘리면 로딩 비용만 는다

모델 가중치는 Volume(`ax-podcast-hf-cache`)에 받아 두고 다음 컨테이너부터 재사용한다.
"""

from __future__ import annotations

import os

import modal

APP_NAME = "ax-podcast-tts"
GPU = os.environ.get("AX_TTS_GPU", "L4")
MAX_CONTAINERS = int(os.environ.get("AX_TTS_MAX_CONTAINERS", "3"))
CACHE = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.12")
    # qwen-tts 가 sox 파이썬 패키지를 import 하고, 그 패키지가 sox 실행 파일을 찾는다.
    .apt_install("sox", "libsndfile1")
    .pip_install(
        # torchaudio 는 torch 와 짝이 맞아야 한다. qwen-tts 가 transformers·accelerate 를 고정한다.
        "torch==2.11.0",
        "torchaudio==2.11.0",
        "qwen-tts==0.1.1",
        "numpy",
        "soundfile>=0.13",
        "soxr>=0.5",
        "pydantic>=2.7",
        "pyyaml>=6.0",
    )
    .env({"HF_HOME": f"{CACHE}/hf"})
    .add_local_python_source("ax_podcast")
)

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("ax-podcast-hf-cache", create_if_missing=True)


@app.cls(
    image=image,
    gpu=GPU,
    volumes={CACHE: hf_cache},
    max_containers=MAX_CONTAINERS,
    # 한 에피소드의 클립들이 이어서 들어오는 동안은 컨테이너를 살려 둔다. 놀 때는 0 대.
    scaledown_window=120,
    # 문단 하나 합성 상한. 긴 문단도 L4 에서 몇 분 안이다.
    timeout=900,
)
class Synth:
    @modal.enter()
    def setup(self) -> None:
        # 모델 이름 → 복제기. 모델은 첫 합성 때 한 번만 올린다.
        self.cloners: dict = {}
        self.refs: dict[str, str] = {}

    def _ref_path(self, ref_wav: bytes) -> str:
        import hashlib

        key = hashlib.sha1(ref_wav).hexdigest()
        if key not in self.refs:
            path = f"/tmp/ref_{key}.wav"
            with open(path, "wb") as f:
                f.write(ref_wav)
            self.refs[key] = path
        return self.refs[key]

    @modal.method()
    def synthesize(self, text: str, ref_wav: bytes, speaker: str, settings: dict) -> dict:
        import numpy as np

        from ax_podcast.tts.qwen import QwenVoiceCloner

        model = settings["model"]
        cloner = self.cloners.get(model)
        if cloner is None:
            cloner = self.cloners[model] = QwenVoiceCloner(model=model, device="cuda")
        # 모델은 그대로 두고 호출 설정만 바꾼다. 설정마다 모델을 새로 올리지 않는다.
        cloner.language = settings["language"]
        cloner.x_vector_only_mode = settings["x_vector_only_mode"]
        cloner.ref_texts = dict(settings.get("ref_texts") or {})

        wav, rate = cloner.synthesize(text, self._ref_path(ref_wav), speaker=speaker)
        pcm = np.asarray(wav, dtype="<f4").reshape(-1).tobytes()
        return {"pcm": pcm, "sample_rate": int(rate), "device": f"modal:{GPU}:{cloner.device}"}


@app.local_entrypoint()
def smoke(
    text: str = "경희대학교 학생 식당이 다음 달부터 저녁 여덟 시까지 문을 엽니다.",
    ref: str = "refs/anchor.wav",
) -> None:
    """한 문장을 합성해 modal_smoke.wav 로 남긴다. 걸린 시간과 장치를 찍는다."""
    import time
    from pathlib import Path

    import numpy as np
    import soundfile as sf

    from ax_podcast.tts.qwen import prepare_reference

    ref = prepare_reference(Path(ref), Path("modal_smoke_ref16.wav"))
    started = time.time()
    out = Synth().synthesize.remote(
        text,
        ref.read_bytes(),
        "ANNOUNCER",
        {
            "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "language": "Korean",
            "x_vector_only_mode": True,
            "ref_texts": {},
        },
    )
    wav = np.frombuffer(out["pcm"], dtype="<f4")
    seconds = len(wav) / out["sample_rate"]
    sf.write("modal_smoke.wav", wav, out["sample_rate"])
    print(f"{out['device']} · 음성 {seconds:.1f}초 · 걸린 시간 {time.time() - started:.1f}초")
