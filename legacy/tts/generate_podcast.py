import torch
from qwen_tts import Qwen3TTSModel
from pydub import AudioSegment
import soundfile as sf
import os

print("🎙️ Qwen3-TTS 스크립트 (음색 100% 보존 및 통문장 자연스러운 호흡 복구)...")

# 1. 모델 로드
model = Qwen3TTSModel.from_pretrained(
    'Qwen/Qwen3-TTS-12Hz-0.6B-Base', 
    device_map='mps', 
    dtype=torch.float32
)

# 2. LLM이 완벽하게 정규화한 대본 ("네!" -> "네," 억양 수정 반영)
script_data = [
    {
        "speaker": "A (앵커)", 
        "sample_path": "anchor_sample.mp3", 
        "text": "시청자 여러분, 안녕하십니까. 이천이십육년 구월 십팔일, 열한 시 사십오 분 뉴스입니다. 최근 오이씨디에서 발표한, 한국의 지디피 성장률과 에이아이 산업 동향 리포트가 큰 화제인데요. 자세한 소식, 현장에 나가 있는 최지원 기자 연결해 들어보겠습니다."
    },
    {
        "speaker": "B (기자)", 
        "sample_path": "reporter2_sample.mp3", 
        "text": "네, 저는 지금 케이테크 엑스포 현장에 나와있습니다. 이번 행사에는, 약 열다섯 명의 주요 석학들이 참석해, 내년도 시장 규모가 십오 퍼센트 이상 성장할 것으로 전망했습니다. 특히 무게가 천이백 킬로그램에 달하는 차세대 데이터 서버는, 기존 대비 전력 소모를 삼십 점 오 퍼센트 줄이면서도, 초당 백 기가바이트의 데이터를 처리할 수 있습니다. 전문가들은, 향후 글로벌 아이티 기업 간의 경쟁이 더욱 치열해질 것으로 예상하며, 정부의 적극적인 알앤디 지원이 필수적이라고 입을 모았습니다."
    }
]

combined_podcast = AudioSegment.empty()
turn_pause = AudioSegment.silent(duration=800) # 앵커-기자 교체 시에만 0.8초 쉼

for idx, turn in enumerate(script_data, start=1):
    print(f"[{idx}/{len(script_data)}] {turn['speaker']} 음성 변환 중...")
    
    mp3_path = turn["sample_path"]
    temp_ref_wav = f"temp_ref_{idx}.wav"
    
    # [핵심 1] 목소리 톤이 변조되지 않도록 AI 맞춤형 16kHz 모노 주파수로 강제 변환
    audio = AudioSegment.from_file(mp3_path)
    audio = audio.set_frame_rate(16000).set_channels(1)
    audio.export(temp_ref_wav, format="wav")
    
    # [핵심 2] 문장 쪼개기 삭제! 초기 코드처럼 전체 대본을 한 번에 생성하여 자연스러운 흐름 복구
    wavs, sr = model.generate_voice_clone(
        text=turn["text"],
        language="Korean",
        ref_audio=temp_ref_wav,
        x_vector_only_mode=True
    )
    
    audio_array = wavs[0]
    temp_out_wav = f"temp_out_{idx}.wav"
    sf.write(temp_out_wav, audio_array, sr) 
    
    turn_audio = AudioSegment.from_wav(temp_out_wav)
    combined_podcast += turn_audio + turn_pause
    
    # 사용이 끝난 임시 파일 즉시 삭제
    os.remove(temp_out_wav)
    os.remove(temp_ref_wav)

output_filename = "perfect_restored_podcast.mp3"
combined_podcast.export(output_filename, format="mp3")
print(f"\n🎉 문제 완벽 해결! 파일명: {output_filename}")