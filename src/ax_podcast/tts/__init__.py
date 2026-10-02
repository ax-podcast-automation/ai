"""TTS — Qwen3-TTS 음성 복제.

`plan.py` 는 오디오 라이브러리를 import하지 않는다. 무엇을 어떤 단위로 넘길지가
자연스러움을 좌우하고, 그 계획이 맞는지는 소리를 만들지 않고도 확인할 수 있어야 한다.

`qwen.py` 는 실제 합성이다. torch·qwen_tts·pydub·soundfile 이 필요하므로
import 를 호출 시점까지 미룬다.
"""

from .plan import REF_CHANNELS, REF_SAMPLE_RATE, TURN_PAUSE_MS, Clip, TTSPlan, build_plan

__all__ = [
    "REF_CHANNELS",
    "REF_SAMPLE_RATE",
    "TURN_PAUSE_MS",
    "Clip",
    "TTSPlan",
    "build_plan",
]
