# 구 파이프라인

신설계 이전에 돌던 코드다. **P 번호가 다르다** — `docs/README.md` 맨 위 참고.

| 폴더 | 구 단계 | 신설계에서의 자리 |
|---|---|---|
| `salience/` | 구 P1 · 문장 중요도 (klue/bert-base + 문장간 transformer) | **P1a로 남는다.** 문장 점수를 P2 선택의 입력으로 쓴다 |
| `selection/` | 구 P2 · SBERT + MMR 문장 선택 | P2 선택 알고리즘의 원형 |
| `outline/` | 아웃라인 생성 | P2b의 원형 |
| `podcast/` | 구 P3 · Gemini 대본 생성 | P3의 원형 |
| `training/` | salience 모델 학습 | 그대로 |
| `tts/` | Qwen3-TTS 음성 복제 | **TTS 단계의 실제 구현** |

## 체크포인트

`models/salience.pt` (477MB)는 git에 없다. 원본은 `각단계정보/AI/models/salience.pt`.

## TTS — 설계 문서에 없던 정보

`tts/generate_podcast.py`가 실제로 쓰는 방식이다.

- 모델 **`Qwen/Qwen3-TTS-12Hz-0.6B-Base`**, `generate_voice_clone`
- 화자별 참조 음성에서 **음성 복제**. `anchor_sample.mp3` / `reporter2_sample.mp3`
- 참조 오디오는 **16kHz 모노**로 변환해서 넣는다 (모노가 아니면 음질이 깨진다)
- `x_vector_only_mode=True`
- 턴 사이 **0.8초 무음**
- ⚠️ **문장 단위로 쪼개서 생성하지 않는다.** 코드 주석: 쪼개면 흐름이 끊겨
  부자연스러워지고, 한 턴을 통째로 생성해야 자연스러운 억양이 복구된다.

마지막 항목이 설계에 영향을 준다. `run/store.py`가 `tts/{turn_uid}.mp3`로
턴 단위 파일을 상정하고 있으나, P4c의 `render_group`(같은 화자가 연속하는 턴)을
묶어서 한 번에 생성하는 편이 낫다.

## 입출력 샘플

`tests/fixtures/legacy_io/` 에 실제 실행 산출물이 있다.
구 단계의 스키마와 실제 값을 보려면 그쪽을 본다.

    p1_input_article.json     구 P1 입력 (article_id, title, sentences[])
    sentence_scores.json      구 P1 출력 (SRC001…, importance_score)
    selected_sentences.json   구 P2 출력
    outline.json              아웃라인
    podcast_script.json       구 P3 출력
