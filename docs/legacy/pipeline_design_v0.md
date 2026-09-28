# 뉴스 팟캐스트 생성 파이프라인 기술 설계 문서

상세 기술 설계 · 현재 구현 기준

작성일: 2026-09-15

문서 범위: 학습 파이프라인, 단일 기사 추론 파이프라인, 데이터 계약, 실행 환경 및 현재 한계

## 문서 기준 및 읽는 방법

이 문서는 `backend/`에 존재하는 Python 소스 10개(활성 9개, Legacy 1개), 현재 입력·출력 JSON, 가공 학습 데이터, `requirements.txt`, `.gitignore`, 설치 환경을 직접 확인하여 작성했다. 소스 코드를 변경하거나 모델을 재학습하거나 Gemini API를 호출하지 않았다. PDF와 Markdown은 같은 본문을 사용한다.

현재 저장된 산출물은 기사 11문장, 선택 문장 5개, 대본 6발화이다. 저장된 대본은 현재 `validate_script()` 검증을 통과한다. 이전 검증에서 P1·P2가 로컬 캐시로 실제 실행되었고 당시 출력과 일치함을 확인했다. 이번 문서의 예시는 과거 대본이 아니라 문서 작성 시점에 다시 읽은 파일을 사용한다. 현재 대본을 생성한 API 요청 이력·실행 시점·사용 모델의 응답 메타데이터는 현재 코드에서 확인되지 않음.

대용량 원본 JSON은 파일 구조와 첫 기사를 확인했고, 가공 train/valid JSONL은 전체 1,200건을 확인했다. 원본 기사 전체의 의미·라벨 품질과 체크포인트 학습 이력은 검증하지 않았다. 외부 제품의 일반적 기능을 현재 구현 기능으로 간주하지 않는다.

9~11장의 JSON은 표시된 배열 일부를 발췌한 설명용 예시이다. 발췌 예시는 완전한 단계 실행 결과로 간주하지 않는다. 13장은 각 단계에 대응하는 현재 파일의 전체 JSON을 싣는다. JSON의 줄바꿈은 가독성을 위한 것이며 자료형과 값은 유지한다.

## 목차

- [1. 프로젝트 개요](#chapter-1)
- [2. 최종 프로젝트 폴더 구조](#chapter-2)
- [3. 주요 파일별 역할](#chapter-3)
- [4. 전체 시스템 흐름](#chapter-4)
- [5. 학습 데이터 전처리](#chapter-5)
- [6. Dataset 및 배치 구성](#chapter-6)
- [7. SalienceModel 구조](#chapter-7)
- [8. 모델 학습](#chapter-8)
- [9. P1 - 중요 문장 예측](#chapter-9)
- [10. P2 - SBERT + MMR 문장 선택](#chapter-10)
- [11. P3 - Gemini 대본 생성](#chapter-11)
- [12. ID 설계 및 추적 구조](#chapter-12)
- [13. 단계별 데이터 스키마](#chapter-13)
- [14. 실제 실행 방법](#chapter-14)
- [15. 외부 모델 및 라이브러리](#chapter-15)
- [16. 환경변수](#chapter-16)
- [17. Legacy](#chapter-17)
- [18. 현재 설계의 특징](#chapter-18)
- [19. 현재 한계](#chapter-19)
- [20. 향후 개선 방향](#chapter-20)
- [21. 최종 요약](#chapter-21)

<a id="chapter-1"></a>

## 1. 프로젝트 개요

### 1.1 목적과 입출력

프로젝트는 한국어 뉴스 기사에서 대본의 근거로 사용할 원문 문장을 선택하고, 두 진행자 A와 B가 번갈아 말하는 뉴스 팟캐스트 대본을 JSON으로 생성한다. 기사 전체를 곧바로 LLM에 맡기는 방식이 아니라, 학습된 중요도 모델과 문장 유사도 기반 선택을 거친 원문 문장만 대본 생성 입력으로 제공한다.

| 구분 | 현재 구현 |
| --- | --- |
| 입력 | `data/input/article.json`의 기사 한 건: `article_id`, `title`, 문장 배열 `sentences` |
| 최종 출력 | `outputs/podcast_script.json`: 기사 정보와 A/B 교대 6발화 |
| 해결 방식 | 중요도 예측 → 유사한 문장 중복을 줄인 선택 → 대화형 대본 생성 |
| 저장 방식 | 단계마다 UTF-8 JSON 파일로 결과를 전달 |
| 구현되지 않은 입력 단계 | 뉴스 수집, 본문 추출, 추론용 문장 분리의 자동화는 현재 코드에서 확인되지 않음 |
| 구현되지 않은 출력 단계 | TTS, 음성 합성, 오디오 파일 생성, 배포 API는 현재 코드에서 확인되지 않음 |

기사의 문장들은 입력 시 이미 분리되어 있어야 한다. 출력은 오디오가 아니라 텍스트 대본이다. 선택 문장의 ID를 발화의 근거 ID로 연결하지만, 근거 ID가 맞는 것과 발화 내용이 의미적으로 정확한 것은 별개의 보장이다.

### 1.2 학습과 추론의 차이

학습은 정답 라벨이 있는 원본 데이터로 문장 중요도 모델의 가중치를 만드는 과정이다. 추론은 저장된 가중치를 사용하여 새 기사 문장에 중요도를 부여하고, 선택된 문장으로 대본을 생성하는 과정이다. 매 기사 추론 전에 재학습하는 구조는 아니다.

| 구성 요소 | 실제 역할 |
| --- | --- |
| Python | 파일 입출력, 전처리, tensor 구성, 모델 실행, MMR 및 API 호출 제어 |
| BERT | 각 문장의 토큰을 처리해 첫 토큰의 representation을 추출 |
| Inter-Sentence Transformer | 기사 안의 문장 벡터 사이 관계를 반영 |
| SBERT | 중요도 상위 후보 문장의 의미 임베딩 생성 |
| MMR | 중요도와 이미 선택된 문장과의 중복도를 함께 고려해 선택 |
| Gemini | 선택 문장을 근거로 A/B 대화형 자연어 대본 생성 |

### 1.3 코드에서 드러나는 설계 원칙

- 중요도 판단은 `SalienceModel`이 담당하며 Gemini가 수행하지 않는다.
- 중요도 계산(P1)과 중복을 줄이는 선택(P2)을 별도 단계로 분리한다.
- Gemini는 선택 이후의 자연어 대본 작성에 사용한다. 점수 두 종류는 프롬프트에 전달하지 않는다.
- P1에서 원문 문장에 `sentence_id`를 부여하고, P2는 그 ID와 원문을 보존한다.
- P3는 `source_sentence_ids`를 통해 발화에서 선택 문장으로 돌아가는 연결을 제공한다.
- 학습과 추론이 같은 모델 클래스 정의를 공유하여 가중치의 적용 구조를 맞춘다.

이는 구현에서 확인되는 역할 분담이다. 작성자의 별도 설계 의도 문서나 모델 선택 실험은 현재 코드에서 확인되지 않음.

<a id="chapter-2"></a>

## 2. 최종 프로젝트 폴더 구조

아래는 작성 시점의 실제 구조이다. `.env`는 Git 제외 대상이지만 로컬 설정 파일로 존재한다. `docs/`의 두 문서는 이번 작업의 산출물이다. 가상환경, bytecode, IDE 설정과 캐시는 제외했다.

```text
backend/
├── .env                         # Gemini 로컬 환경 설정
├── .gitignore                   # 환경 설정·가상환경·캐시 제외
├── requirements.txt             # 의존성 명세; 실제 환경과 불일치
├── data/                        # 입력과 학습 데이터
│   ├── input/                   # 단일 기사 추론 입력
│   │   └── article.json
│   └── training/                # 모델 학습용 데이터
│       ├── raw/                 # 문단·정답 인덱스가 있는 원본
│       │   ├── train_original.json
│       │   └── valid_original.json
│       └── processed/           # 기사별 문장·라벨 JSONL
│           ├── train.jsonl
│           └── valid.jsonl
├── models/                      # 학습된 가중치
│   └── salience.pt
├── outputs/                     # 추론 중간 결과와 최종 대본
│   ├── sentence_scores.json
│   ├── selected_sentences.json
│   └── podcast_script.json
├── salience/                    # 중요도 모델 정의와 P1 추론
│   ├── model.py
│   └── predict.py
├── training/                    # 전처리·학습·예측 점검
│   ├── prepare_data.py
│   ├── dataset.py
│   ├── train.py
│   └── inspect_predictions.py
├── selection/                   # P2 문장 선택
│   └── mmr.py
├── podcast/                     # P3 프롬프트와 대본 생성
│   ├── prompt.py
│   └── generate.py
├── legacy/                      # 비활성 이전 구조 보관
│   └── outline/
│       ├── build.py
│       └── outline.json
└── docs/                        # 기술 문서
    ├── news_podcast_pipeline_design.md
    └── news_podcast_pipeline_design.pdf
```

활성 코드는 `legacy/`를 import하지 않는다. 전체 파이프라인을 자동 실행하는 runner, 중앙 경로 파일, 공통 추론 runtime 파일은 현재 존재하지 않는다. 단계별 실행은 프로젝트 루트에서 모듈 방식으로 수행한다.

<a id="chapter-3"></a>

## 3. 주요 파일별 역할

아래 입력·출력은 파일뿐 아니라 함수 인자와 tensor도 구분한다. 표에서 `main`은 명령 실행 진입점이다. Legacy 파일은 17장에서 별도로 설명한다.

| 파일 경로 | 역할 | 주요 함수 / 클래스 | 입력 | 출력 | 다음 단계와의 관계 |
| --- | --- | --- | --- | --- | --- |
| `salience/model.py` | 중요도 신경망 정의 | `SalienceModel`, `forward` | token tensor, 두 mask | `[B,S]` logits | train·predict·inspect가 공유 |
| `salience/predict.py` | P1 문장 중요도 예측 | `get_device`, `load_article`, `main` | 기사 JSON, 모델 가중치 | `sentence_scores.json` | P2의 입력 |
| `training/prepare_data.py` | 라벨 학습 데이터 준비 | `flatten_sentences`, `convert_document`, `convert_file`, `main` | 원본 train/valid JSON | 가공 train/valid JSONL | Dataset이 읽음 |
| `training/dataset.py` | 기사 로딩 및 배치 구성 | `SalienceDataset`, `create_collate_fn` | JSONL, tokenizer, 기사 batch | ids·mask·labels tensor | train의 DataLoader에 사용 |
| `training/train.py` | 학습·검증·가중치 저장 | `get_device`, `main`; 내부 `calculate_pos_weight`, `validate` | 가공 train/valid | `models/salience.pt`, 콘솔 지표 | P1·inspect가 로딩 |
| `training/inspect_predictions.py` | 검증 기사 한 건의 예측 점검 | `get_device`, `load_article`, `main` | valid JSONL, 가중치 | 콘솔 점수·Top-3·정답 | 필수 추론 단계 아님 |
| `selection/mmr.py` | SBERT·MMR 문장 선택 | `load_salience_result`, `get_embeddings`, `select_mmr`, `save_selection`, `main` | P1 결과 | `selected_sentences.json` | P3의 입력 |
| `podcast/prompt.py` | 선택 문장을 프롬프트로 구성 | `load_selection`, `build_prompt`, `main` | P2 결과 | 문자열; 직접 실행 시 콘솔 | generate가 import |
| `podcast/generate.py` | Gemini 호출·검증·저장 | `create_client`, `generate_script`, `parse_script`, `validate_script`, `save_script`, `main` | 선택 결과, 환경변수 | `podcast_script.json` | 현재 최종 산출물 |

P1과 P2는 다음 Python 모듈을 자동 호출하지 않는다. 파일 생산자와 소비자의 관계로 연결된다. `generate.py`만 `prompt.py`의 로딩·프롬프트 함수를 직접 호출한다.

<a id="chapter-4"></a>

## 4. 전체 시스템 흐름

### 4.1 학습 파이프라인

```text
data/training/raw/train_original.json
data/training/raw/valid_original.json
                ↓
       training.prepare_data
                ↓
data/training/processed/train.jsonl
data/training/processed/valid.jsonl
                ↓
training.dataset.SalienceDataset
        + create_collate_fn
        + DataLoader
                ↓
         training.train
   salience.model.SalienceModel
                ↓
      models/salience.pt
```

전처리는 두 가공 파일을 생성 또는 덮어쓴다. 학습은 train 데이터로 역전파하고 valid 데이터로 지표를 계산한다. 매 epoch 후 F1이 실행 중 최고값을 넘으면 동일 모델 경로를 갱신한다. Dataset 자체는 파일을 생성하지 않는다.

`training.inspect_predictions`는 저장된 가중치와 valid의 지정 기사 한 건을 읽어 사람이 확인할 수 있게 출력한다. 전체 validation 지표는 `training.train` 내부에서 계산한다.

### 4.2 추론 파이프라인

```text
data/input/article.json
          ↓
P1  salience.predict
    ├─ klue/bert-base tokenizer
    ├─ SalienceModel + models/salience.pt
    └─ 문장 ID + importance_score
          ↓
outputs/sentence_scores.json
          ↓
P2  selection.mmr
    ├─ 중요도 상위 최대 8문장
    ├─ SBERT 임베딩
    └─ MMR 최대 5문장 선택
          ↓
outputs/selected_sentences.json
          ↓
P3  podcast.generate
    ├─ podcast.prompt.build_prompt
    ├─ Gemini generate_content
    └─ JSON parsing + validate_script
          ↓
outputs/podcast_script.json
```

P1·P2는 로컬 모델 연산이다. 모델 자산이 캐시에 없으면 외부 모델 저장소 접근이 필요할 수 있다. P3는 외부 API이다. 최종 출력까지 한 번에 연결하는 실행기는 없으므로 각 명령이 성공한 뒤 다음 단계를 실행해야 한다.

<a id="chapter-5"></a>

## 5. 학습 데이터 전처리

### 5.1 원본 데이터 구조

`training.prepare_data`는 최상위 객체의 `documents` 배열을 읽는다. 확인한 원본에는 데이터 이름·전달 일시 등 메타데이터도 있다. 기사에는 `id`, `title`, `text`, `extractive`, `abstractive` 및 매체·분류·품질 관련 필드가 있다. 현재 변환은 그중 `id`, `title`, `text`, `extractive`를 사용한다.

`text`는 문단 배열이고, 각 문단은 문장 객체 배열이다. 각 문장 객체의 `index`와 `sentence`를 사용한다. 원본의 문단·문장 구조를 펼칠 뿐, 기사 본문 문자열을 새로 문장 분리하는 알고리즘은 없다.

아래는 실제 첫 학습 기사에서 사용 필드만 발췌한 구조이다.

```json
{
  "documents": [
    {
      "id": "290741778",
      "title": "논 타작물 재배, 2월 말까지 신청하세요",
      "text": [
        [
          {
            "index": 0,
            "sentence": "ha당 조사료 400만원…작물별 차등 지원",
            "highlight_indices": ""
          }
        ],
        [
          {
            "index": 1,
            "sentence": "이성훈 sinawi@hanmail.net",
            "highlight_indices": ""
          }
        ],
        [
          {
            "index": 2,
            "sentence": "전라남도가 쌀 과잉문제를 근본적으로 해결하기 위해 올해부터 시행하는 쌀 생산조정제를 적극 추진키로 했다.",
            "highlight_indices": ""
          }
        ],
        [
          {
            "index": 3,
            "sentence": "쌀 생산조정제는 벼를 심었던 논에 벼 대신 사료작물이나 콩 등 다른 작물을 심으면 벼와의 일정 소득차를 보전해주는 제도다.",
            "highlight_indices": "35,37"
          }
        ],
        [
          {
            "index": 4,
            "sentence": "올해 전남의 논 다른 작물 재배 계획면적은 전국 5만ha의 약 21%인 1만 698ha로, 세부시행지침을 확정, 시군에 통보했다.",
            "highlight_indices": "9,11;33,34"
          },
          {
            "index": 5,
            "sentence": "지원사업 대상은 2017년산 쌀 변동직불금을 받은 농지에 10a(300평) 이상 벼 이외 다른 작물을 재배한 농업인이다.",
            "highlight_indices": "50,52"
          }
        ],
        [
          {
            "index": 6,
            "sentence": "지원 대상 작물은 1년생을 포함한 다년생의 모든 작물이 해당되나 재배 면적 확대 시 수급과잉이 우려되는 고추, 무, 배추, 인삼, 대파 등 수급 불안 품목은 제외된다.",
            "highlight_indices": "24,26"
          }
        ],
        [
          {
            "index": 7,
            "sentence": "농지의 경우도 이미 다른 작물 재배 의무가 부여된 간척지, 정부매입비축농지, 농진청 시범사업, 경관보전 직불금 수령 농지 등은 제외될 예정이다.",
            "highlight_indices": "8,10;11,13"
          }
        ],
        [
          {
            "index": 8,
            "sentence": "ha(3000평)당 지원 단가는 평균 340만원으로 사료작물 400만원, 일반작물은 340만원, 콩·팥 등 두류작물은 280만원 등이다.",
            "highlight_indices": ""
          },
          {
            "index": 9,
            "sentence": "벼와 소득차와 영농 편이성을 감안해 작물별로 차등 지원된다.",
            "highlight_indices": ""
          }
        ],
        [
          {
            "index": 10,
            "sentence": "논에 다른 작물 재배를 바라는 농가는 오는 22일부터 2월 28일까지 농지 소재지 읍면동사무소에 신청해야 한다.",
            "highlight_indices": "3,5"
          }
        ],
        [
          {
            "index": 11,
            "sentence": "전남도는 도와 시군에 관련 기관과 농가 등이 참여하는‘논 타작물 지원사업 추진협의회’를 구성, 지역 특성에 맞는 작목 선정 및 사업 심의 등을 본격 추진할 방침이다.",
            "highlight_indices": "32,33;69,70"
          }
        ],
        [
          {
            "index": 12,
            "sentence": "최향철 전라남도 친환경농업과장은 “최근 쌀값이 다소 상승추세에 있으나 매년 공급과잉에 따른 가격 하락으로 쌀농가에 어려움이 있었다”며“쌀 공급과잉을 구조적으로 해결하도록 논 타작물 재배 지원사업에 많이 참여해주길 바란다”고 말했다.",
            "highlight_indices": "26,28;39,41;97,98;110,112"
          }
        ]
      ],
      "extractive": [
        2,
        3,
        10
      ]
    }
  ]
}
```

원본 데이터의 배포 기관·정확한 라이선스·라벨 작성 프로세스는 현재 코드에서 확인되지 않음. 데이터 헤더나 기사 내용만으로 해당 사항을 추정하지 않는다.

### 5.2 문장 평탄화와 라벨 생성

1. `flatten_sentences(text)`가 문단 순서, 문단 내부 문장 순서대로 순회한다.
2. `sentence`를 읽어 양끝 공백을 제거한다. 없으면 빈 문자열로 취급하며, 빈 문장은 건너뛴다.
3. 원본 `index`를 정수로 변환하고 `index`·`text` 쌍을 만든다. 인덱스 숫자로 새로 정렬하는 코드는 없다.
4. `convert_document()`는 `extractive`의 `None`을 제외하고 정수 집합으로 변환한다. 중복 인덱스는 집합에서 합쳐진다.
5. 각 문장의 원본 인덱스가 집합에 있으면 `labels`에 1, 없으면 0을 추가한다.
6. 문장과 라벨은 같은 반복문에서 한 개씩 추가되어 길이가 맞춰진다.
7. `sum(labels) != len(extractive)`이면 문서를 제외한다. 정답 인덱스가 보존된 문장에 모두 대응하는지 확인하는 조건이다.

### 5.3 제외 조건과 제한

| 조건 / 설정 | 현재 동작 |
| --- | --- |
| 평탄화 후 문장이 없음 | 문서 제외 |
| 유효 extractive 집합이 비어 있음 | 문서 제외 |
| 양성 라벨 수와 extractive 집합 크기 불일치 | 문서 제외 |
| 잘못된 타입·정수 변환 불가 | 포괄적으로 건너뛰는 처리는 없음; 예외 가능 |
| `TRAIN_LIMIT` | 1000 |
| `VALID_LIMIT` | 200 |
| limit 적용 | 제외되지 않고 기록된 기사 수를 기준으로 중단 |
| 원본 로딩 | limit과 무관하게 먼저 `json.load()`로 원본 전체 로딩 |

변환 결과는 `id`를 문자열로 만들고 `title`, `sentences`, `labels`를 저장한다. 원본의 기타 메타데이터는 가공 JSONL에 저장하지 않는다. 추론의 `article_id`와 학습 데이터의 `id`는 서로 다른 입력 계약이다.

### 5.4 가공 데이터 예시와 현재 수량

JSONL은 한 줄이 기사 객체 하나인 형식이다. 아래는 실제 첫 train 레코드를 읽기 쉽게 펼친 것이다. 실제 파일에서는 이 객체를 한 줄로 기록하고 다음 기사 앞에 줄바꿈을 넣는다.

```json
{
  "id": "290741778",
  "title": "논 타작물 재배, 2월 말까지 신청하세요",
  "sentences": [
    "ha당 조사료 400만원…작물별 차등 지원",
    "이성훈 sinawi@hanmail.net",
    "전라남도가 쌀 과잉문제를 근본적으로 해결하기 위해 올해부터 시행하는 쌀 생산조정제를 적극 추진키로 했다.",
    "쌀 생산조정제는 벼를 심었던 논에 벼 대신 사료작물이나 콩 등 다른 작물을 심으면 벼와의 일정 소득차를 보전해주는 제도다.",
    "올해 전남의 논 다른 작물 재배 계획면적은 전국 5만ha의 약 21%인 1만 698ha로, 세부시행지침을 확정, 시군에 통보했다.",
    "지원사업 대상은 2017년산 쌀 변동직불금을 받은 농지에 10a(300평) 이상 벼 이외 다른 작물을 재배한 농업인이다.",
    "지원 대상 작물은 1년생을 포함한 다년생의 모든 작물이 해당되나 재배 면적 확대 시 수급과잉이 우려되는 고추, 무, 배추, 인삼, 대파 등 수급 불안 품목은 제외된다.",
    "농지의 경우도 이미 다른 작물 재배 의무가 부여된 간척지, 정부매입비축농지, 농진청 시범사업, 경관보전 직불금 수령 농지 등은 제외될 예정이다.",
    "ha(3000평)당 지원 단가는 평균 340만원으로 사료작물 400만원, 일반작물은 340만원, 콩·팥 등 두류작물은 280만원 등이다.",
    "벼와 소득차와 영농 편이성을 감안해 작물별로 차등 지원된다.",
    "논에 다른 작물 재배를 바라는 농가는 오는 22일부터 2월 28일까지 농지 소재지 읍면동사무소에 신청해야 한다.",
    "전남도는 도와 시군에 관련 기관과 농가 등이 참여하는‘논 타작물 지원사업 추진협의회’를 구성, 지역 특성에 맞는 작목 선정 및 사업 심의 등을 본격 추진할 방침이다.",
    "최향철 전라남도 친환경농업과장은 “최근 쌀값이 다소 상승추세에 있으나 매년 공급과잉에 따른 가격 하락으로 쌀농가에 어려움이 있었다”며“쌀 공급과잉을 구조적으로 해결하도록 논 타작물 재배 지원사업에 많이 참여해주길 바란다”고 말했다."
  ],
  "labels": [
    0,
    0,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0
  ]
}
```

| 확인 항목 | train.jsonl | valid.jsonl |
| --- | --- | --- |
| 현재 기사 수 | 1,000 | 200 |
| 기사별 문장 수 범위 | 6~46 | 5~39 |
| 문장·labels 길이 불일치 | 0 | 0 |
| 0/1 외 라벨 | 0 | 0 |
| 128문장 초과 기사 | 0 | 0 |

현재 가공 데이터 1,200건의 구조를 검사했다. 현재 원본에서 전체 변환을 다시 실행한 것은 아니므로 전체 원본의 제외 기사 수는 현재 코드에서 확인되지 않음.

<a id="chapter-6"></a>

## 6. Dataset 및 배치 구성

### 6.1 기사 단위 로딩

`SalienceDataset(path)`는 JSONL의 각 줄을 파싱하여 `self.data`에 모두 보관한다. `__len__()`은 기사 수를 반환하고, `__getitem__()`은 `id`, `title`, `sentences`, `labels`를 반환한다. 문장 하나를 독립 샘플로 쓰는 Dataset이 아니라 기사 하나를 샘플로 쓰는 Dataset이다.

### 6.2 Collate 함수

`create_collate_fn(tokenizer, max_token_length=128)`는 내부 `collate_fn(batch)`를 반환한다. DataLoader는 기사 목록을 이 함수에 전달한다. batch에서 가장 긴 기사의 문장 수가 `max_sentences`가 된다.

기사별로 tokenizer에 해당 기사의 문장 배열을 전달하며 다음 인자를 사용한다.

```python
padding="max_length"
truncation=True
max_length=max_token_length
return_tensors="pt"
```

각 문장은 T개 토큰 길이로 맞춰진다. 기사 문장 수가 배치 최댓값보다 작으면 부족한 문장 행을 0으로 추가한다. `input_ids`와 `attention_mask`의 추가 행은 `torch.long` 0 tensor이다. 실제 문장 위치의 `sentence_mask`는 1, 추가 문장 위치는 0이다. labels도 추가 문장 위치에 0을 붙여 길이를 맞춘다.

### 6.3 최종 Shape 계약

B는 batch size, S는 해당 batch의 최대 문장 수, T는 token length이다. 현재 train에서 B=2, T=128을 전달한다. 마지막 batch는 데이터 수에 따라 더 작을 수 있다.

| 반환 필드 | Shape | 자료형 / 의미 |
| --- | --- | --- |
| `input_ids` | `[B,S,T]` | 정수 token ID |
| `attention_mask` | `[B,S,T]` | token 사용 위치. 추가 문장은 전부 0 |
| `sentence_mask` | `[B,S]` | float. 실제 문장 1, 패딩 문장 0 |
| `labels` | `[B,S]` | float. 원본 라벨과 패딩 0 |

```text
기사 1: 문장 S1개 → [S1,T]
기사 2: 문장 S2개 → [S2,T]
S = max(S1,S2)
각 기사를 [S,T]로 문장 패딩
stack → [B,S,T]
```

기사 ID와 제목은 Dataset이 반환하지만 collate 결과에는 포함하지 않는다. 학습 손실과 지표 계산에는 문장 mask를 사용해 패딩 위치를 제외한다. 입력 JSONL 자체에 대한 별도의 스키마 validator는 없다.

<a id="chapter-7"></a>

## 7. SalienceModel 구조

### 7.1 Encoder와 문장 representation

`SalienceModel`의 기본 encoder는 `klue/bert-base`이다. 학습·추론·점검 코드도 같은 모델명을 전달한다. `AutoModel.from_pretrained(encoder_name, attn_implementation="eager")`로 생성하고 hidden size H는 `self.encoder.config.hidden_size`에서 읽는다. H를 코드에 직접 숫자로 고정하지 않는다.

모델은 `[B,S,T]`를 `[B×S,T]`로 펼쳐 각 문장을 BERT 입력 시퀀스로 처리한다. 출력 전체 토큰 중 `outputs.last_hidden_state[:,0,:]`를 문장 representation으로 사용한다. 이것이 현재 구현에서 사용하는 CLS 위치 표현이다. 문장 단어 벡터의 평균 pooling은 사용하지 않는다.

### 7.2 문장 위치와 문장 간 Transformer

| 설정 | 현재 값 / 방식 |
| --- | --- |
| 문장 위치 임베딩 | `nn.Embedding(max_sentence_positions, hidden_size)` |
| `max_sentence_positions` | 128 |
| 문장 위치 | `torch.arange(num_sentences).unsqueeze(0)` |
| 위치 반영 | `[B,S,H]` 문장 벡터에 위치 임베딩 더하기 |
| Encoder layer | `nn.TransformerEncoderLayer` |
| `d_model` | H |
| `nhead` | 8 |
| `dim_feedforward` | H × 4 |
| `dropout` | 0.1 |
| `activation` | `gelu` |
| `batch_first` | True |
| Transformer stack | `nn.TransformerEncoder` |
| `num_layers` | 2 |
| `enable_nested_tensor` | False |
| classifier | `nn.Linear(H,1)` |

위 값은 클래스 기본값이며 현재 호출자는 `encoder_name`만 지정하므로 나머지 기본값이 적용된다. BERT 내부 구조 전체나 외부 config의 각 수치는 이 문서에서 일반론으로 추정하지 않는다.

### 7.3 Mask와 최종 출력

`sentence_mask.bool()`을 반전한 `padding_mask`를 만들고 문장 간 Transformer의 `src_key_padding_mask`로 전달한다. token별 `attention_mask`는 BERT에 전달한다. 두 mask는 서로 다른 차원의 패딩을 다룬다.

```text
input_ids / attention_mask     [B,S,T]
                ↓ reshape
BERT 입력                       [B×S,T]
                ↓ last_hidden_state의 첫 token
문장 representation             [B×S,H]
                ↓ reshape
기사 문장 벡터                   [B,S,H]
                ↓ 위치 임베딩 더하기
Inter-Sentence Transformer      [B,S,H]
                ↓ Linear(H,1)
분류 출력                        [B,S,1]
                ↓ squeeze(-1)
logits                          [B,S]
```

모델 자체는 sigmoid를 적용하지 않는다. 학습에서는 logits를 loss에 전달하고, 추론·지표 계산에서 sigmoid를 적용한다. 문장 위치 임베딩은 최대 128문장이므로 token 길이 128 제한과 별도로 관리해야 한다.

<a id="chapter-8"></a>

## 8. 모델 학습

### 8.1 실행 순서

`training.train`의 학습 실행부는 `main()` 안에 있으며 `if __name__ == "__main__": main()`으로 시작한다. import만으로 tokenizer 생성, 데이터 로딩, 모델 학습, checkpoint 저장이 실행되지 않는다.

실행 순서는 device 선택 → tokenizer → train/valid Dataset → collate → train/valid DataLoader → positive weight → 모델 → optimizer → loss → epoch 반복이다. `calculate_pos_weight()`와 `validate()`는 main 내부 함수이며 현재 학습 상태를 사용한다.

### 8.2 하이퍼파라미터

| 항목 | 코드의 값 |
| --- | --- |
| `MODEL_NAME` | `klue/bert-base` |
| `BATCH_SIZE` | 2 |
| `EPOCHS` | 1 |
| `MAX_TOKEN_LENGTH` | 128 |
| `ENCODER_LR` | `2e-5` |
| `HEAD_LR` | `1e-4` |
| `THRESHOLD` | 0.5 |
| optimizer | `torch.optim.AdamW` |
| loss | `BCEWithLogitsLoss(pos_weight=..., reduction="none")` |
| gradient clipping | `max_norm=1.0` |
| train shuffle | True |
| valid shuffle | False |
| 최고 F1 초기값 | -1 |
| random seed | 설정 없음 |

AdamW의 다른 인자나 DataLoader의 worker 관련 인자는 이 소스에서 명시하지 않으므로 설치 라이브러리 기본값에 의존한다. 별도의 scheduler 설정은 현재 코드에서 확인되지 않음.

### 8.3 Device와 optimizer 그룹

device는 MPS 사용 가능 여부, CUDA 사용 가능 여부, CPU 순서로 결정한다. tokenizer는 `AutoTokenizer.from_pretrained(MODEL_NAME)`으로 만든다.

optimizer에는 네 parameter group을 전달한다. BERT encoder는 `ENCODER_LR`, `position_embedding`, `sentence_encoder`, `classifier`는 각각 `HEAD_LR`을 사용한다. encoder를 freeze하는 코드는 없으며 encoder도 optimizer에 포함된다.

### 8.4 Positive weight와 masked loss

학습 Dataset 전체에서 label 합계를 positive, 문장 수에서 label 합계를 뺀 합계를 negative로 계산한다.

```text
pos_weight = negative / positive
losses = BCEWithLogitsLoss(logits, labels)   # [B,S]
loss = sum(losses × sentence_mask) / sum(sentence_mask)
```

패딩 labels도 0이지만 mask를 곱해 loss에서 제외한다. 데이터가 비거나 positive가 0인 경우를 위한 별도 선행 검증은 없다. 현재 검사된 가공 데이터에는 그런 기사가 없고 전체 positive도 존재한다.

배치마다 `optimizer.zero_grad()` → forward → loss → `backward()` → gradient clipping → `optimizer.step()`을 수행한다. 10 step마다 Epoch·Step·Loss를 출력한다.

### 8.5 Validation 지표

검증은 `model.eval()`과 `torch.no_grad()` 상태에서 수행한다. `sigmoid(logits) >= 0.5`를 양성 예측으로 보고 실제 문장 위치에서만 TP·FP·FN을 누적한다.

| 지표 | 현재 계산 |
| --- | --- |
| Precision | TP / (TP + FP), 분모 0이면 0 |
| Recall | TP / (TP + FN), 분모 0이면 0 |
| F1 | 2 × Precision × Recall / (Precision + Recall), 분모 0이면 0 |
| Top-3 Recall | 기사별 상위 min(3, 실제 문장 수)에 포함된 양성 수의 합 / 전체 양성 수 |
| validation loss | 배치별 masked 평균 loss의 합 / valid loader의 배치 수 |

Top-3 Recall은 기사별 recall의 단순 평균이 아니라 hits와 positive를 전체 누적한 비율이다. 출력되는 평균 loss는 배치 평균들의 평균이므로 전체 문장을 동일 가중으로 한 번에 평균한 값과 다를 수 있다.

### 8.6 Checkpoint 및 재현성

epoch 종료 후 `metrics["f1"] > best_f1`일 때 `torch.save(model.state_dict(), MODEL_PATH)`로 `models/salience.pt`를 덮어쓴다. 전체 모델 객체가 아닌 parameter state dictionary를 저장한다. optimizer 상태, 데이터 버전, seed, epoch, 검증 지표를 checkpoint에 함께 넣는 코드는 없다.

현재 가중치 파일은 499,657,787 bytes이다. 이 파일을 생성한 정확한 학습 환경·데이터 범위·실제 best F1은 현재 코드에서 확인되지 않음. 파일 존재와 저장 코드는 학습 이력의 증명이 아니다. seed와 외부 모델 revision 고정이 없어 학습 결과의 동일 재현을 보장하지 않는다.

`training.inspect_predictions`는 `ARTICLE_INDEX=0`인 valid 기사를 로딩한다. 문장별 점수·정답 표시, Top-3, 정답 문장을 콘솔로 출력하며 파일은 생성하지 않는다.

<a id="chapter-9"></a>

## 9. P1 - 중요 문장 예측

### 9.1 입력과 모델 실행

입력은 `data/input/article.json`, 모델은 `models/salience.pt`, 출력은 `outputs/sentence_scores.json`이다. 입력의 `article_id`는 이 모듈에서 만들지 않는다. 이미 입력 JSON에 있는 값을 사용한다.

현재 입력 예시의 처음 두 문장 발췌:

```json
{
  "article_id": "20260915_001",
  "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”",
  "sentences": [
    "정부가 해외에서 확보한 요소수 물량이 차량용, 산업용, 농업용 등 분야별로 최소 6개월 분 이상으로 나타나 요소수 수급에 문제가 없음을 재확인했다.",
    "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다."
  ]
}
```

`get_device()`로 MPS → CUDA → CPU 순서로 선택하고, `klue/bert-base` tokenizer에 `MAX_TOKEN_LENGTH=128`, 고정 패딩, truncation을 적용한다. 결과 `[S,128]`에 batch 차원을 더해 `[1,S,128]`로 만든다. `sentence_mask`는 `[1,S]`의 float 1 tensor이다.

`SalienceModel` 생성 후 `torch.load(MODEL_PATH, map_location="cpu")`와 `model.load_state_dict(state_dict)`를 수행한다. 모델을 device로 이동하고 `eval()`을 적용한다. `torch.no_grad()`에서 logits를 계산하고 `torch.sigmoid(logits)[0].cpu()`로 문장별 값을 얻는다.

### 9.2 importance_score와 ID

각 입력 문장을 순서대로 순회하며 다음 값을 저장한다.

- `sentence_id`: `f"SRC{index + 1:03d}"`
- `text`: 입력 원문 문자열
- `importance_score`: `round(score.item(), 4)`

P1은 모든 입력 문장에 점수를 부여한다. 0.5 threshold로 문장을 제거하는 단계가 아니다. sigmoid 값은 현재 모델의 점수이며 별도 calibration의 존재는 현재 코드에서 확인되지 않음.

원문 순서는 `sentence_id`로 표현하며 현재 P1은 `source_index` 필드를 생성하거나 사용하지 않는다.

현재 출력의 처음 두 문장 발췌:

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "sentences": [
    {
      "sentence_id": "SRC001",
      "text": "정부가 해외에서 확보한 요소수 물량이 차량용, 산업용, 농업용 등 분야별로 최소 6개월 분 이상으로 나타나 요소수 수급에 문제가 없음을 재확인했다.",
      "importance_score": 0.5952
    },
    {
      "sentence_id": "SRC002",
      "text": "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다.",
      "importance_score": 0.9626
    }
  ]
}
```

### 9.3 현재 결과

현재 파일에는 `SRC001`~`SRC011`이 있고 입력 문장 11개와 text가 일치한다. `article.article_id`는 `20260915_001`이다. 가장 높은 저장 점수는 `SRC002`의 0.9626이다. 점수를 저장할 때 이미 소수점 4자리로 반올림하므로 P2는 이 저장값을 사용한다.

<a id="chapter-10"></a>

## 10. P2 - SBERT + MMR 문장 선택

### 10.1 후보와 임베딩

`outputs/sentence_scores.json`의 `sentences`를 중요도 내림차순으로 정렬하고 상위 `min(CANDIDATE_COUNT, 전체 문장 수)`개를 후보로 삼는다. 입력은 P1 출력과 동일한 계약이다.

P2 입력에서 두 문장을 발췌한 예시:

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "sentences": [
    {
      "sentence_id": "SRC002",
      "text": "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다.",
      "importance_score": 0.9626
    },
    {
      "sentence_id": "SRC006",
      "text": "5대 주요 요소수 생산업체 생산량만으로도 하루 평균 소비량을 웃도는 것으로 확인됐다.",
      "importance_score": 0.728
    }
  ]
}
```

| 상수 / 설정 | 현재 값 |
| --- | --- |
| `CANDIDATE_COUNT` | 8 |
| `SELECT_COUNT` | 5 |
| `MMR_LAMBDA` | 0.6 |
| `EMBEDDING_MODEL_NAME` | `jhgan/ko-sroberta-multitask` |
| 임베딩 생성 | `SentenceTransformer(...).encode(...)` |
| `convert_to_tensor` | True |
| `normalize_embeddings` | True |
| 임베딩 후 처리 | `.cpu()` |

SBERT 모델은 `get_embeddings()` 호출 시 생성한다. 현재 main에서는 한 번 호출한다. device 인자는 직접 전달하지 않고 설치된 SentenceTransformer의 선택 동작에 맡기며, 반환 임베딩은 CPU로 옮겨 MMR에 사용한다.

### 10.2 선택 알고리즘

첫 번째 문장은 중요도가 가장 높은 후보이다. 해당 문장을 선택 목록에 넣고 나머지 후보에서 제거한다.

두 번째 선택부터 각 남은 후보에 대해 이미 선택된 모든 문장과 `F.cosine_similarity()`를 계산한다. 각 유사도에 `max(0.0, similarity)`를 적용한다. 코드 주석의 규칙대로 음수 유사도는 중복으로 취급하지 않으며, 음수 값이 가산 보상처럼 작동하지 않게 한다.

```text
redundancy(s) = max over selected t of max(0, cosine(s,t))
MMR(s) = λ × importance_score(s) - (1 - λ) × redundancy(s)
λ = 0.6
```

가장 큰 MMR 점수를 가진 후보를 선택하고 반복한다. 남은 후보가 없거나 선택 수가 `min(SELECT_COUNT, candidate_count)`에 도달하면 종료한다. 동점에서 새로운 후보로 갱신하는 비교는 `>`이므로 순회 중 먼저 만난 후보가 유지된다.

### 10.3 저장 점수와 원문 순서

첫 문장은 MMR 식을 적용하지 않으며 `importance_score` 자체를 `mmr_score`로 저장한다. 이후 문장은 선택된 당시의 MMR 값을 저장한다. 모든 선택 문장을 마지막 집합 기준으로 다시 채점하지 않는다.

선택 후 `sentence_id` 순서로 정렬한다. 현재 고정 자릿수 ID 범위에서는 원문 순서와 맞는다. main과 `save_selection()`에서 정렬이 각각 수행된다. 각 문장의 원문·ID·importance_score를 유지하고 mmr_score를 소수점 4자리로 저장한다.

현재 결과 중 첫 선택 문장 발췌:

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "selected_sentences": [
    {
      "sentence_id": "SRC002",
      "text": "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다.",
      "importance_score": 0.9626,
      "mmr_score": 0.9626
    }
  ]
}
```

| 최종 원문 순서 | importance_score | mmr_score |
| --- | --- | --- |
| SRC002 | 0.9626 | 0.9626 |
| SRC003 | 0.6204 | 0.1562 |
| SRC005 | 0.5521 | 0.1751 |
| SRC006 | 0.7280 | 0.2828 |
| SRC009 | 0.4789 | 0.1263 |

이 표의 순서는 MMR이 선택한 시간 순서가 아니라 저장된 원문 순서이다. 최종 JSON 경로는 `outputs/selected_sentences.json`이다.

<a id="chapter-11"></a>

## 11. P3 - Gemini 대본 생성

### 11.1 prompt.py의 입력과 source block

`load_selection()`이 `outputs/selected_sentences.json`을 읽는다. `build_prompt(data)`는 `article`, `selected_sentences`를 사용한다. 각 문장의 ID와 원문을 다음 모양의 source block으로 만든다.

```text
[SRC002]
text: 선택된 원문 문장

[SRC003]
text: 다음 선택된 원문 문장
```

위 텍스트는 형식 설명이며 실제 프롬프트에는 선택 JSON의 원문 전체가 들어간다. sentence order는 선택 배열의 ID를 화살표로 연결한다. 현재는 `SRC002 → SRC003 → SRC005 → SRC006 → SRC009`이다. 점수는 source block에 포함되지 않는다.

P3 입력의 한 문장 발췌:

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "selected_sentences": [
    {
      "sentence_id": "SRC002",
      "text": "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다.",
      "importance_score": 0.9626,
      "mmr_score": 0.9626
    }
  ]
}
```

### 11.2 프롬프트 계약

프롬프트는 한국어 뉴스 팟캐스트 대본 작성 역할을 부여하고 다음 규칙을 요청한다.

- 제공된 선택 원문 문장만 사실 근거로 사용하고, 없는 사실·추측을 추가하지 않는다.
- 원문 순서의 흐름을 기본으로 따른다.
- A는 화제 제시·질문, B는 근거에 따른 설명을 주로 담당한다.
- 자연스러운 한국어 구어체로 연결하며 수치·날짜·기관명·인명은 바꾸지 않는다.
- 원문 의미를 과장·축소하지 않는다.
- 정확히 6발화, A → B → A → B → A → B로 구성한다.
- 여러 원문 문장을 한 발화에 함께 사용할 수 있다.
- 근거는 `source_sentence_ids`에 기록한다. 사실을 포함하지 않는 연결 질문은 빈 배열을 허용한다.
- 별도 인트로·아웃트로 없이 처음과 마지막부터 기사 내용을 다룬다.
- JSON 외의 설명이나 Markdown은 출력하지 않는다.

현재 프롬프트의 JSON 형식 예시는 2발화와 고정 `SRC001`을 보여주지만 규칙은 6발화와 실제 제공 ID만 요구한다. 현재 선택 목록에는 `SRC001`이 없다. 이는 예시와 규칙 사이의 혼동 가능성으로 남아 있으며, 문서에서 예시를 실제 출력 계약으로 오해하지 않아야 한다. 프롬프트 자체는 이번 작업에서 변경하지 않았다.

### 11.3 generate.py 실행

모듈 import 시 `load_dotenv()`를 호출하고 `GEMINI_MODEL`을 `MODEL_NAME`에 읽는다. `create_client()`는 `GEMINI_API_KEY`를 확인한 뒤 `genai.Client(api_key=...)`를 만든다. 키가 없으면 명시적 `ValueError`를 낸다.

`generate_script(client, prompt)`는 모델 설정을 확인하고 `client.models.generate_content()`를 호출한다.

| 설정 | 현재 값 |
| --- | --- |
| model | 환경변수 `GEMINI_MODEL`에서 읽은 `MODEL_NAME` |
| contents | build_prompt가 반환한 문자열 |
| temperature | 0.2 |
| response_mime_type | `application/json` |
| 빈 응답 | `ValueError` |
| 응답 문자열 | `response.text.strip()` |
| JSON 파싱 | `json.loads()` |

구조화된 response schema 객체를 API에 전달하는 코드는 없다. JSON MIME type을 요청하고 로컬 validator로 확인한다.

### 11.4 Validator의 모든 명시적 검사

| 순서 | 검사 |
| --- | --- |
| 1 | 최상위에 `article` 필드 존재 |
| 2 | 최상위에 `script` 필드 존재 |
| 3 | `article`은 dict |
| 4 | `script`는 list |
| 5 | `article.article_id`가 선택 결과와 동일 |
| 6 | `article.title`이 선택 결과와 동일 |
| 7 | script 길이가 정확히 6 |
| 8 | 순서별 `turn_id`가 T001~T006 |
| 9 | 순서별 `speaker`가 A/B/A/B/A/B |
| 10 | 각 `text`가 문자열이고 공백 제거 후 비어 있지 않음 |
| 11 | 각 `source_sentence_ids`가 list |
| 12 | 근거 배열의 모든 ID가 P2 선택 문장 ID 집합에 존재 |

최상위 data 자체, 각 발화 원소, 근거 ID 원소에 대한 선행 타입 검사는 완전하지 않다. 잘못된 타입은 TypeError·AttributeError로 실패할 수 있다. 중복 근거 ID나 추가 필드, 모든 근거 배열이 빈 경우를 거부하는 조건도 없다.

validator는 의미적 사실성, 질문의 사실 포함 여부, 문장 순서의 의미적 준수, 자연스러움, 인트로·아웃트로 유무까지 보장하지 않는다. 이 항목들은 프롬프트의 요청이며 코드의 강제 검증과 구분해야 한다.

### 11.5 저장 및 오류 처리

main은 API 응답을 받은 다음 JSON 파싱과 검증을 try 블록에서 실행한다. 실패하면 원문 응답을 콘솔에 출력하고 예외를 다시 발생시킨다. 성공한 경우에만 `save_script()`가 `outputs/podcast_script.json`에 UTF-8, `ensure_ascii=False`, `indent=2`로 저장한다.

API 호출 자체는 이 try 블록 밖에 있다. 애플리케이션 수준의 명시적 재시도·timeout·대체 응답 로직은 없다. SDK 내부 정책은 별개이며 현재 코드에서 확인되지 않음.

현재 출력 중 T002 발췌이다. 전체 6발화는 13.6에 있다.

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "script": [
    {
      "turn_id": "T002",
      "speaker": "B",
      "text": "네, 지난 3일 이억원 기획재정부 1차관 주재로 '요소수 수급 관련 범부처 합동 대응 회의'가 열렸습니다. 이 자리에서 정부는 국내 생산과 유통 상황, 그리고 해외 물량 반입 계약 등 전반적인 수급 현황을 점검했습니다.",
      "source_sentence_ids": [
        "SRC002"
      ]
    }
  ]
}
```

<a id="chapter-12"></a>

## 12. ID 설계 및 추적 구조

| ID / 필드 | 생성 주체·시점 | 유지 범위 | 역할 |
| --- | --- | --- | --- |
| `article_id` | 입력 JSON에 이미 존재. 자동 생성 코드 없음 | 입력 → P1 → P2 → P3 | 기사 식별 |
| `sentence_id` | P1이 입력 순서대로 SRC001부터 생성 | P1 → P2 → P3 근거 목록 | 원문 문장 식별 |
| `turn_id` | Gemini 응답에 생성되도록 요청. validator가 순서 검사 | P3 결과 | 발화 식별 |
| `source_sentence_ids` | Gemini가 근거 ID를 응답에 기록. validator가 소속 검사 | P3 결과에서 P2/P1로 연결 | 발화별 원문 역추적 |

현재 `article_id` 예시는 `20260915_001`이다. 형식이 날짜처럼 보여도 생성 규칙·실제 발행일 의미는 현재 코드에서 확인되지 않음. 입력 작성자가 제공한 문자열을 그대로 사용한다.

`sentence_id`와 `turn_id`는 기사마다 다시 시작하므로 여러 기사를 합칠 때 전역 유일 ID로 볼 수 없다. 현재 추적은 기사 정보와 문장 ID를 함께 사용해야 한다.

### 12.1 실제 저장 결과의 추적

```text
input.sentences[1]의 원문
        ↓ P1에서 ID 부여
SRC002 + importance_score 0.9626
        ↓ P2 선택, text·ID 유지
SRC002 + mmr_score 0.9626
        ↓ P3 응답
T002 / speaker B
source_sentence_ids = ["SRC002"]
```

| 실제 발화 | 현재 근거 |
| --- | --- |
| T001 | 빈 배열 |
| T002 | SRC002 |
| T003 | 빈 배열 |
| T004 | SRC003 |
| T005 | 빈 배열 |
| T006 | SRC005, SRC006, SRC009 |

역추적은 최종 발화의 source_sentence_ids → 선택 결과의 동일 sentence_id → P1의 동일 sentence_id → 원문 text 순서로 수행할 수 있다. 최종 JSON에는 원문 전체가 중복 저장되지 않으므로 관련 중간 산출물을 함께 보관해야 한다. 빈 근거 배열인 발화는 개별 원문 문장에 대한 직접 링크가 없다.

<a id="chapter-13"></a>

## 13. 단계별 데이터 스키마

이 장의 6개 JSON 예시는 작성 시점 파일의 전체 내용을 사용한다. P2 Input은 P1 Output과 동일 파일이며, P3 Input은 P2 Output과 동일 파일이다. 동일한 JSON을 각각 싣는 이유는 단계별 계약을 독립적으로 읽을 수 있게 하기 위해서이다.

필드 표의 필수 여부는 현재 생산·소비 코드의 계약을 뜻한다. 모든 입력에 대해 별도 JSON Schema 검증기가 구현되어 있다는 뜻은 아니다. `number`는 JSON 숫자이며 Python의 float 저장 결과가 주로 해당한다.

### 13.1 P1 Input

경로: `data/input/article.json`

```json
{
  "article_id": "20260915_001",
  "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”",
  "sentences": [
    "정부가 해외에서 확보한 요소수 물량이 차량용, 산업용, 농업용 등 분야별로 최소 6개월 분 이상으로 나타나 요소수 수급에 문제가 없음을 재확인했다.",
    "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다.",
    "이 차관은 “요소·요소수 물량을 차량·산업·농업용 등 세부 분야별로 최소 6개월분 이상 확보돼 총량 뿐만 아니라 분야별로도 요소수 수급에 문제가 없다”고 밝혔다.",
    "이 차관은 “특히 농업용 요소는 현재 재고와 도입된 원자재만으로도 내년 2월 사용분까지 확보됐으며 추가 도입 예정분을 고려하면 내년 6월 중순까지의 사용량이 확보됐다”고 밝혔다.",
    "원자재 수급이 원활해지면서 국내 생산량도 안정세에 접어들었다.",
    "5대 주요 요소수 생산업체 생산량만으로도 하루 평균 소비량을 웃도는 것으로 확인됐다.",
    "차량용 요소수 생산량은 지난달 30일 79만리터, 이달 1일 72만리터, 2일 61만리터 등으로 하루 소비량인 60만리터를 계속해서 웃돌고 있다.",
    "국내 최대 생산업체인 L사는 해외에서 요소가 대규모로 수입되는 점을 고려해 그동안 생산을 하지 않았던 주말에도 요소수 생산 공정을 가동할 계획이다.",
    "정부는 현재 130여개인 요소수 재고 정보공개 대상 주유소를 단계적으로 2300여개까지 확대하기 위해 QR코드를 이용한 재고 입력 시스템을 구축하고 있다.",
    "환경부 등 관계부처 단속반은 요소수 매점매석, 제조기준 위반, 긴급수급조정조치 위반 사례를 각 1건씩 추가로 확인했다.",
    "아울러 환경부 등 관계부처 단속반 31개조를 가동해 매점매석 사례 등 3건을 추가 확인하고, 총 15건 위반사례 가운데 10건에 대해 고발 조치했다."
  ]
}
```

| 필드 | 자료형 | 필수 여부 | 생성 단계 | 의미 |
| --- | --- | --- | --- | --- |
| `article_id` | string | 필수 | 외부 입력 | 기사 식별자 |
| `title` | string | 필수 | 외부 입력 | 기사 제목 |
| `sentences` | array[string] | 필수 | 외부 입력 | 순서가 있는 원문 문장 목록 |

소스는 필드를 직접 조회한다. 이 입력 단계에서 article 객체로 감싸지 않는다. 빈 배열·빈 문자열·128문장 초과에 대한 명시적 선행 검사는 없다.

### 13.2 P1 Output

경로: `outputs/sentence_scores.json`

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "sentences": [
    {
      "sentence_id": "SRC001",
      "text": "정부가 해외에서 확보한 요소수 물량이 차량용, 산업용, 농업용 등 분야별로 최소 6개월 분 이상으로 나타나 요소수 수급에 문제가 없음을 재확인했다.",
      "importance_score": 0.5952
    },
    {
      "sentence_id": "SRC002",
      "text": "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다.",
      "importance_score": 0.9626
    },
    {
      "sentence_id": "SRC003",
      "text": "이 차관은 “요소·요소수 물량을 차량·산업·농업용 등 세부 분야별로 최소 6개월분 이상 확보돼 총량 뿐만 아니라 분야별로도 요소수 수급에 문제가 없다”고 밝혔다.",
      "importance_score": 0.6204
    },
    {
      "sentence_id": "SRC004",
      "text": "이 차관은 “특히 농업용 요소는 현재 재고와 도입된 원자재만으로도 내년 2월 사용분까지 확보됐으며 추가 도입 예정분을 고려하면 내년 6월 중순까지의 사용량이 확보됐다”고 밝혔다.",
      "importance_score": 0.4927
    },
    {
      "sentence_id": "SRC005",
      "text": "원자재 수급이 원활해지면서 국내 생산량도 안정세에 접어들었다.",
      "importance_score": 0.5521
    },
    {
      "sentence_id": "SRC006",
      "text": "5대 주요 요소수 생산업체 생산량만으로도 하루 평균 소비량을 웃도는 것으로 확인됐다.",
      "importance_score": 0.728
    },
    {
      "sentence_id": "SRC007",
      "text": "차량용 요소수 생산량은 지난달 30일 79만리터, 이달 1일 72만리터, 2일 61만리터 등으로 하루 소비량인 60만리터를 계속해서 웃돌고 있다.",
      "importance_score": 0.2852
    },
    {
      "sentence_id": "SRC008",
      "text": "국내 최대 생산업체인 L사는 해외에서 요소가 대규모로 수입되는 점을 고려해 그동안 생산을 하지 않았던 주말에도 요소수 생산 공정을 가동할 계획이다.",
      "importance_score": 0.3103
    },
    {
      "sentence_id": "SRC009",
      "text": "정부는 현재 130여개인 요소수 재고 정보공개 대상 주유소를 단계적으로 2300여개까지 확대하기 위해 QR코드를 이용한 재고 입력 시스템을 구축하고 있다.",
      "importance_score": 0.4789
    },
    {
      "sentence_id": "SRC010",
      "text": "환경부 등 관계부처 단속반은 요소수 매점매석, 제조기준 위반, 긴급수급조정조치 위반 사례를 각 1건씩 추가로 확인했다.",
      "importance_score": 0.1393
    },
    {
      "sentence_id": "SRC011",
      "text": "아울러 환경부 등 관계부처 단속반 31개조를 가동해 매점매석 사례 등 3건을 추가 확인하고, 총 15건 위반사례 가운데 10건에 대해 고발 조치했다.",
      "importance_score": 0.0601
    }
  ]
}
```

| 필드 | 자료형 | 필수 여부 | 생성 단계 | 의미 |
| --- | --- | --- | --- | --- |
| `article` | object | 필수 | P1 | 기사 정보 |
| `article.article_id` | string | 필수 | 입력값 보존 | 기사 식별자 |
| `article.title` | string | 필수 | 입력값 보존 | 기사 제목 |
| `sentences` | array[object] | 필수 | P1 | 모든 원문 문장과 점수 |
| `sentences[].sentence_id` | string | 필수 | P1 | SRC 순차 ID |
| `sentences[].text` | string | 필수 | 입력값 보존 | 원문 문장 |
| `sentences[].importance_score` | number | 필수 | P1 | sigmoid 후 4자리 반올림 점수 |

### 13.3 P2 Input

경로: `outputs/sentence_scores.json`. P1 Output을 그대로 읽는다.

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "sentences": [
    {
      "sentence_id": "SRC001",
      "text": "정부가 해외에서 확보한 요소수 물량이 차량용, 산업용, 농업용 등 분야별로 최소 6개월 분 이상으로 나타나 요소수 수급에 문제가 없음을 재확인했다.",
      "importance_score": 0.5952
    },
    {
      "sentence_id": "SRC002",
      "text": "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다.",
      "importance_score": 0.9626
    },
    {
      "sentence_id": "SRC003",
      "text": "이 차관은 “요소·요소수 물량을 차량·산업·농업용 등 세부 분야별로 최소 6개월분 이상 확보돼 총량 뿐만 아니라 분야별로도 요소수 수급에 문제가 없다”고 밝혔다.",
      "importance_score": 0.6204
    },
    {
      "sentence_id": "SRC004",
      "text": "이 차관은 “특히 농업용 요소는 현재 재고와 도입된 원자재만으로도 내년 2월 사용분까지 확보됐으며 추가 도입 예정분을 고려하면 내년 6월 중순까지의 사용량이 확보됐다”고 밝혔다.",
      "importance_score": 0.4927
    },
    {
      "sentence_id": "SRC005",
      "text": "원자재 수급이 원활해지면서 국내 생산량도 안정세에 접어들었다.",
      "importance_score": 0.5521
    },
    {
      "sentence_id": "SRC006",
      "text": "5대 주요 요소수 생산업체 생산량만으로도 하루 평균 소비량을 웃도는 것으로 확인됐다.",
      "importance_score": 0.728
    },
    {
      "sentence_id": "SRC007",
      "text": "차량용 요소수 생산량은 지난달 30일 79만리터, 이달 1일 72만리터, 2일 61만리터 등으로 하루 소비량인 60만리터를 계속해서 웃돌고 있다.",
      "importance_score": 0.2852
    },
    {
      "sentence_id": "SRC008",
      "text": "국내 최대 생산업체인 L사는 해외에서 요소가 대규모로 수입되는 점을 고려해 그동안 생산을 하지 않았던 주말에도 요소수 생산 공정을 가동할 계획이다.",
      "importance_score": 0.3103
    },
    {
      "sentence_id": "SRC009",
      "text": "정부는 현재 130여개인 요소수 재고 정보공개 대상 주유소를 단계적으로 2300여개까지 확대하기 위해 QR코드를 이용한 재고 입력 시스템을 구축하고 있다.",
      "importance_score": 0.4789
    },
    {
      "sentence_id": "SRC010",
      "text": "환경부 등 관계부처 단속반은 요소수 매점매석, 제조기준 위반, 긴급수급조정조치 위반 사례를 각 1건씩 추가로 확인했다.",
      "importance_score": 0.1393
    },
    {
      "sentence_id": "SRC011",
      "text": "아울러 환경부 등 관계부처 단속반 31개조를 가동해 매점매석 사례 등 3건을 추가 확인하고, 총 15건 위반사례 가운데 10건에 대해 고발 조치했다.",
      "importance_score": 0.0601
    }
  ]
}
```

| 필드 | 자료형 | 필수 여부 | 생성 단계 | 의미 |
| --- | --- | --- | --- | --- |
| `article` | object | 필수 | P1 | 기사 정보 |
| `article.article_id` | string | 필수 | 입력 → P1 | 출력에 보존할 기사 ID |
| `article.title` | string | 필수 | 입력 → P1 | 제목·콘솔 표시 |
| `sentences` | array[object] | 필수 | P1 | 후보를 추릴 전체 목록 |
| `sentences[].sentence_id` | string | 필수 | P1 | 원문 순서·연결 ID |
| `sentences[].text` | string | 필수 | 입력 → P1 | SBERT 입력 |
| `sentences[].importance_score` | number | 필수 | P1 | 후보 순위와 MMR 입력 |

P2는 원래 P1 JSON의 score가 0~1인지 또는 ID가 유일한지 별도로 검사하지 않는다. 현재 생산자인 P1의 출력을 전제로 한다.

### 13.4 P2 Output

경로: `outputs/selected_sentences.json`

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "selected_sentences": [
    {
      "sentence_id": "SRC002",
      "text": "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다.",
      "importance_score": 0.9626,
      "mmr_score": 0.9626
    },
    {
      "sentence_id": "SRC003",
      "text": "이 차관은 “요소·요소수 물량을 차량·산업·농업용 등 세부 분야별로 최소 6개월분 이상 확보돼 총량 뿐만 아니라 분야별로도 요소수 수급에 문제가 없다”고 밝혔다.",
      "importance_score": 0.6204,
      "mmr_score": 0.1562
    },
    {
      "sentence_id": "SRC005",
      "text": "원자재 수급이 원활해지면서 국내 생산량도 안정세에 접어들었다.",
      "importance_score": 0.5521,
      "mmr_score": 0.1751
    },
    {
      "sentence_id": "SRC006",
      "text": "5대 주요 요소수 생산업체 생산량만으로도 하루 평균 소비량을 웃도는 것으로 확인됐다.",
      "importance_score": 0.728,
      "mmr_score": 0.2828
    },
    {
      "sentence_id": "SRC009",
      "text": "정부는 현재 130여개인 요소수 재고 정보공개 대상 주유소를 단계적으로 2300여개까지 확대하기 위해 QR코드를 이용한 재고 입력 시스템을 구축하고 있다.",
      "importance_score": 0.4789,
      "mmr_score": 0.1263
    }
  ]
}
```

| 필드 | 자료형 | 필수 여부 | 생성 단계 | 의미 |
| --- | --- | --- | --- | --- |
| `article` | object | 필수 | P1 → P2 | 기사 정보 |
| `article.article_id` | string | 필수 | 입력값 보존 | 기사 식별자 |
| `article.title` | string | 필수 | 입력값 보존 | 기사 제목 |
| `selected_sentences` | array[object] | 필수 | P2 | 원문 순서의 선택 문장 |
| `selected_sentences[].sentence_id` | string | 필수 | P1에서 보존 | 원문 ID |
| `selected_sentences[].text` | string | 필수 | 원문 보존 | 대본 작성 근거 |
| `selected_sentences[].importance_score` | number | 필수 | P1에서 보존 | 중요도 |
| `selected_sentences[].mmr_score` | number | 필수 | P2 | 선택 당시 점수. 첫 문장은 중요도 자체 |

### 13.5 P3 Input

경로: `outputs/selected_sentences.json`. P2 Output을 그대로 읽는다.

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "selected_sentences": [
    {
      "sentence_id": "SRC002",
      "text": "정부는 3일 정부서울청사에서 이억원 기획재정부 1차관 주재로 ‘요소수 수급 관련 범부처 합동 대응 회의’를 열어 요소수 국내 생산·유통·분배 등 물량 수급 상황과 해외물량 반입·계약 등 진행 상황을 점검하고 이 같이 밝혔다.",
      "importance_score": 0.9626,
      "mmr_score": 0.9626
    },
    {
      "sentence_id": "SRC003",
      "text": "이 차관은 “요소·요소수 물량을 차량·산업·농업용 등 세부 분야별로 최소 6개월분 이상 확보돼 총량 뿐만 아니라 분야별로도 요소수 수급에 문제가 없다”고 밝혔다.",
      "importance_score": 0.6204,
      "mmr_score": 0.1562
    },
    {
      "sentence_id": "SRC005",
      "text": "원자재 수급이 원활해지면서 국내 생산량도 안정세에 접어들었다.",
      "importance_score": 0.5521,
      "mmr_score": 0.1751
    },
    {
      "sentence_id": "SRC006",
      "text": "5대 주요 요소수 생산업체 생산량만으로도 하루 평균 소비량을 웃도는 것으로 확인됐다.",
      "importance_score": 0.728,
      "mmr_score": 0.2828
    },
    {
      "sentence_id": "SRC009",
      "text": "정부는 현재 130여개인 요소수 재고 정보공개 대상 주유소를 단계적으로 2300여개까지 확대하기 위해 QR코드를 이용한 재고 입력 시스템을 구축하고 있다.",
      "importance_score": 0.4789,
      "mmr_score": 0.1263
    }
  ]
}
```

| 필드 | 자료형 | 필수 여부 | 생성 단계 | 의미 |
| --- | --- | --- | --- | --- |
| `article` | object | 필수 | P1 → P2 | 프롬프트·검증용 기사 정보 |
| `article.article_id` | string | 필수 | 입력값 보존 | 응답 일치 검사 |
| `article.title` | string | 필수 | 입력값 보존 | 프롬프트 및 응답 일치 검사 |
| `selected_sentences` | array[object] | 필수 | P2 | 사용 가능한 근거 |
| `selected_sentences[].sentence_id` | string | 필수 | P1 → P2 | 프롬프트 ID·허용 ID 집합 |
| `selected_sentences[].text` | string | 필수 | 원문 보존 | 프롬프트의 사실 근거 |
| `selected_sentences[].importance_score` | number | P2 출력 필수; P3 미사용 | P1 | 파일에는 있으나 프롬프트에 미전달 |
| `selected_sentences[].mmr_score` | number | P2 출력 필수; P3 미사용 | P2 | 파일에는 있으나 프롬프트에 미전달 |

### 13.6 P3 Output

경로: `outputs/podcast_script.json`. 아래는 현재 저장된 6발화 전체이며 이번 문서 작성 중 재생성하지 않았다.

```json
{
  "article": {
    "article_id": "20260915_001",
    "title": "정부 “차량·산업·농업용 요소·요소수 6개월분 이상 확보”"
  },
  "script": [
    {
      "turn_id": "T001",
      "speaker": "A",
      "text": "최근 요소수 수급 상황이 궁금한데요, 정부가 관련해서 회의를 열었다고 들었습니다.",
      "source_sentence_ids": []
    },
    {
      "turn_id": "T002",
      "speaker": "B",
      "text": "네, 지난 3일 이억원 기획재정부 1차관 주재로 '요소수 수급 관련 범부처 합동 대응 회의'가 열렸습니다. 이 자리에서 정부는 국내 생산과 유통 상황, 그리고 해외 물량 반입 계약 등 전반적인 수급 현황을 점검했습니다.",
      "source_sentence_ids": [
        "SRC002"
      ]
    },
    {
      "turn_id": "T003",
      "speaker": "A",
      "text": "그렇다면 앞으로 요소수 부족 사태가 다시 발생할 걱정은 안 해도 되는 건가요?",
      "source_sentence_ids": []
    },
    {
      "turn_id": "T004",
      "speaker": "B",
      "text": "이 차관은 차량용은 물론 산업용과 농업용까지 분야별로 최소 6개월분 이상의 물량을 확보했다고 밝혔습니다. 총량뿐만 아니라 각 분야별로도 수급에 문제가 없는 상황입니다.",
      "source_sentence_ids": [
        "SRC003"
      ]
    },
    {
      "turn_id": "T005",
      "speaker": "A",
      "text": "국내 생산 상황은 어떤가요? 원자재 수급은 원활하게 이루어지고 있나요?",
      "source_sentence_ids": []
    },
    {
      "turn_id": "T006",
      "speaker": "B",
      "text": "원자재 수급이 원활해지면서 국내 생산도 안정세입니다. 5대 주요 생산업체의 생산량만으로도 하루 평균 소비량을 웃돌고 있죠. 정부는 현재 130여 개인 재고 정보공개 대상 주유소를 QR코드 시스템을 통해 2,300여 개까지 단계적으로 확대할 계획입니다.",
      "source_sentence_ids": [
        "SRC005",
        "SRC006",
        "SRC009"
      ]
    }
  ]
}
```

| 필드 | 자료형 | 필수 여부 | 생성 단계 | 의미 |
| --- | --- | --- | --- | --- |
| `article` | object | 필수 | P3 응답·검증 | 입력 기사 정보 유지 |
| `article.article_id` | string | 필수 | 입력값을 응답에 복사 | 선택 결과와 일치해야 함 |
| `article.title` | string | 필수 | 입력값을 응답에 복사 | 선택 결과와 일치해야 함 |
| `script` | array[object] | 필수 | P3 | 정확히 6개 발화 |
| `script[].turn_id` | string | 필수 | Gemini 응답 | T001~T006 |
| `script[].speaker` | string | 필수 | Gemini 응답 | A/B 교대 |
| `script[].text` | string | 필수 | Gemini 응답 | 비어 있지 않은 대본 발화 |
| `script[].source_sentence_ids` | array[string] | 필수, 빈 배열 허용 | Gemini 응답 | 선택 문장에 대한 근거 ID 목록 |

P3는 validator 통과 뒤 응답 객체 자체를 저장한다. 알려진 필드만 새로 조립하지 않으므로 validator가 금지하지 않는 추가 필드는 남을 수 있다. 근거 ID 원소가 string인지에 대한 명시적 타입 검사는 없지만 선택 ID 집합 소속은 검사한다.

<a id="chapter-14"></a>

## 14. 실제 실행 방법

### 14.1 공통 전제

아래 명령은 프로젝트 루트인 `backend/`에서 실행한다. `python`은 필요한 라이브러리가 설치된 환경의 Python이어야 한다. 현재 로컬 확인 환경은 `venv/`이다. 필요한 원본·가공 데이터, 모델 가중치, 모델 캐시 및 출력 폴더가 준비되어 있어야 한다.

```bash
source venv/bin/activate
```

현재 requirements 명세는 실제 확인 환경과 달라 새 환경의 설치 성공을 이 문서에서 보장하지 않는다. 버전 차이는 15장을 참조한다. 소스는 파일 위치를 기준으로 경로를 계산하지만 모듈 탐색을 위해 루트에서 `python -m` 실행을 사용한다.

### 14.2 학습

```bash
python -m training.prepare_data
python -m training.train
python -m training.inspect_predictions
```

| 명령 | 읽는 파일 | 생성 / 갱신 |
| --- | --- | --- |
| `python -m training.prepare_data` | `data/training/raw/train_original.json`, `valid_original.json` | `data/training/processed/train.jsonl`, `valid.jsonl` |
| `python -m training.train` | 가공 train/valid JSONL, 외부 BERT 자산 | F1 갱신 조건에서 `models/salience.pt` |
| `python -m training.inspect_predictions` | 가공 valid JSONL, `models/salience.pt` | 파일 없음. 콘솔만 출력 |

학습은 현재 모델 파일을 갱신할 수 있다. 단순한 실행 확인을 위해 재학습할 필요는 없다. `inspect_predictions`의 인덱스는 코드 상수 0이며 CLI 인자 처리 기능은 없다.

### 14.3 추론

```bash
python -m salience.predict
python -m selection.mmr
python -m podcast.generate
```

| 명령 | 입력 | 생성 / 갱신 |
| --- | --- | --- |
| `python -m salience.predict` | `data/input/article.json`, `models/salience.pt` | `outputs/sentence_scores.json` |
| `python -m selection.mmr` | `outputs/sentence_scores.json` | `outputs/selected_sentences.json` |
| `python -m podcast.generate` | `outputs/selected_sentences.json`, 환경변수 | 검증 성공 시 `outputs/podcast_script.json` |

Gemini 호출 없이 실제 프롬프트를 확인하려면 다음 기존 진입점을 사용할 수 있다.

```bash
python -m podcast.prompt
```

프롬프트를 콘솔에 출력하며 결과 파일은 만들지 않는다. `podcast.generate`에는 dry-run 옵션이 없다. 정상 명령을 실행하면 실제 API 요청이 발생한다.

### 14.4 검증 기록의 범위

이전 작업에서 P1·P2의 실제 실행이 성공했고 기존 결과와 바이트 단위로 같음을 확인했다. P3는 입력 로딩·프롬프트 생성 후 실제 클라이언트 생성 전에 중단하여 경로를 확인했다. 이번에는 현재 저장 파일을 다시 읽고 기사·문장 연결 및 대본 validator를 확인했다. 현 모델의 전체 학습 재현 및 API 응답 생성 재현은 확인하지 않았다.

<a id="chapter-15"></a>

## 15. 외부 모델 및 라이브러리

### 15.1 역할

| 항목 | 사용 위치 / 목적 |
| --- | --- |
| Python | 모든 전처리·학습·추론 명령 실행 |
| PyTorch | tensor, Dataset/DataLoader, 모델·optimizer·loss·가중치 저장, cosine |
| transformers | `AutoTokenizer`, `AutoModel` |
| KLUE-BERT | `klue/bert-base` 문장 token encoder와 tokenizer |
| sentence-transformers | P2의 `SentenceTransformer` |
| SBERT 외부 모델 | `jhgan/ko-sroberta-multitask` 후보 문장 임베딩 |
| google-genai | `google.genai.Client`, `GenerateContentConfig` |
| python-dotenv | `.env`의 환경변수를 프로세스에 로딩 |

현재 직접 의존성은 torch, transformers, sentence-transformers, google-genai, python-dotenv이다. `json`, `pathlib`, `os`는 Python 표준 라이브러리이다. 외부 모델을 새로 내려받는 경로는 라이브러리 캐시 정책에 따르며 repository의 `models/`에 SBERT를 따로 저장하는 코드는 없다.

### 15.2 명세와 실제 환경

| 패키지 | requirements.txt | 실제 venv |
| --- | --- | --- |
| `torch` | 2.3.0 | 2.13.0 |
| `transformers` | 4.40.1 | 5.15.1 |
| `sentence-transformers` | 2.7.0 | 6.0.0 |
| `google-genai` | 2.23.0 | 2.19.0 |
| `python-dotenv` | 1.2.1 | 1.2.3 |
| `huggingface-hub` | 0.36.2 | 1.28.0 |
| `tokenizers` | 0.19.1 | 0.22.2 |

Python 실제 확인 버전은 3.12.12이다. `requirements.txt`는 Python interpreter 버전을 지정하지 않는다. 버전 표는 최신 권장 버전 표가 아니라 현재 파일과 환경의 관찰 결과이다.

명세에는 Django·FastAPI·DB 드라이버·Whisper·gTTS 등 현재 소스에서 사용하지 않는 패키지도 포함되어 있다. 이 패키지들을 현재 파이프라인 기능으로 해석하면 안 된다. 설치 파일로 새 환경을 만들었을 때의 동작은 현재 코드에서 확인되지 않음. 기존 venv에서 성공한 결과를 서로 다른 requirements 조합의 검증 결과로 간주하지 않는다.

모델 revision, tokenizer revision, SBERT revision은 코드에서 고정하지 않는다. `models/salience.pt` 외에도 encoder 구성·tokenizer 등 외부 자산 의존성이 있다.

<a id="chapter-16"></a>

## 16. 환경변수

실제 비밀 값은 문서에 포함하지 않는다. 애플리케이션 코드가 읽는 이름은 다음 두 개이다.

| 변수 | 사용 위치 | 역할 / 누락 시 동작 |
| --- | --- | --- |
| `GEMINI_API_KEY` | `create_client()` | Gemini 인증 키. 없으면 ValueError |
| `GEMINI_MODEL` | 모듈 import 시 `MODEL_NAME`; `generate_script()`에서 확인 | 요청 모델 식별자. 없으면 ValueError |

`load_dotenv()`는 인자 없이 호출되므로 `.env` 경로를 직접 지정하지 않는다. 기존 프로세스 환경변수와 dotenv의 로딩 규칙에 영향을 받는다. 특히 모델명은 import 시 읽으므로 import 후 환경변수 변경이 그 상수에 자동 반영되지는 않는다.

현재 `.gitignore`는 `.env`, `venv/`, `.venv/`, `__pycache__/`, `*.pyc`, `.DS_Store`를 제외한다. 모델·데이터·출력 전체를 제외하는 규칙은 현재 없다. 문서에는 어떤 환경변수의 실제 값도 기록하지 않는다.

<a id="chapter-17"></a>

## 17. Legacy

이 장은 비활성 보관 코드만 설명한다. 현재 학습·추론의 어떤 단계도 여기에 의존하지 않는다.

| 파일 | 이전 역할 | 현재 상태 |
| --- | --- | --- |
| `legacy/outline/build.py` | `facts`를 순서대로 `beats`에 대응시키는 변환 | 활성 코드에서 호출·import하지 않음 |
| `legacy/outline/outline.json` | 이전 변환 결과 | 현행 대본 생성에서 읽지 않음 |

이전 코드는 최상위 `id`, `title`, `facts`와 각 원소의 `fact_id`, `source_index`, `text`를 요구한다. 결과에는 `article.id`와 `beats`가 있고 각 beat에 `beat_id`, `fact_id`, `source_index`, `fact`를 넣는다.

보관 코드의 `INPUT_PATH`는 현재 `outputs/selected_sentences.json`을 가리키지만 입력 스키마가 맞지 않는다. 현재 파일을 전달하면 필요한 `facts`가 없어 실패한다. 경로 문자열이 남아 있다는 사실은 활성 파이프라인에 연결되어 있다는 의미가 아니다. 참고·보관 대상으로만 취급하고 현재 실행 순서에 포함하지 않는다.

저장된 이전 결과의 기사 ID는 `test_urea_001`이다. 생성 시점·이전 파이프라인의 전체 이력은 현재 코드에서 확인되지 않음. 현재 활성 스키마의 명칭으로 혼용하지 않는다.

<a id="chapter-18"></a>

## 18. 현재 설계의 특징

### 18.1 Extractive 선택과 생성의 결합

P1·P2는 원문 문장을 유지한 채 점수와 선택 여부를 결정하는 extractive 과정이다. 최종 P3는 선택 원문을 자연어 발화로 바꾸는 생성 과정이다. 따라서 시스템 전체가 단순한 원문 복사만 수행하는 것은 아니다.

### 18.2 세 종류 모델의 역할 분담

BERT와 문장 간 Transformer는 기사 내 문장의 중요도를 계산한다. SBERT는 후보 문장 사이 의미 유사도를 표현한다. Gemini는 선택된 원문을 사용해 대화형 대본을 작성한다. 학습 모델과 SBERT가 같은 가중치를 공유한다는 구현은 없다.

### 18.3 근거 연결과 단계별 계약

원문 ID를 보존하므로 최종 발화에서 선택 근거로 돌아갈 수 있다. 중요도·MMR 점수도 중간 JSON에 남아 선택 과정을 확인할 수 있다. 다만 JSON에는 실행 ID·생성 시각·모델 버전이 없어 서로 다른 실행 산출물을 자동으로 구분하는 기능은 없다.

### 18.4 학습과 실제 추론의 분리

학습 관련 도구는 `training/`, 공용 모델과 P1은 `salience/`, P2·P3는 각각 `selection/`·`podcast/`에 있다. 추론은 기존 체크포인트를 사용하며 학습 데이터 파일을 읽지 않는다. 현재는 CLI 추론 프로그램이고 HTTP 서버나 서비스 배포 계층은 현재 코드에서 확인되지 않음.

<a id="chapter-19"></a>

## 19. 현재 한계

다음은 코드 또는 현재 파일에서 확인된 제한이다. 실제 발생을 확인하지 않은 장애를 발생 사실처럼 기록하지 않는다.

| 한계 | 실제 근거 / 영향 |
| --- | --- |
| 단일 기사 입력 | 입력 객체 하나와 고정 article.json만 읽음 |
| 고정 파일 경로 | CLI 경로 인자나 다중 실행 디렉터리 없음 |
| 출력 덮어쓰기 | JSON과 checkpoint를 고정 경로의 쓰기 모드로 저장 |
| 원문 분리 자동화 없음 | 입력은 이미 문장 배열이어야 함 |
| 문장 수 제한 | 위치 임베딩 128; 129개 이상에 대한 선행 검사 없음 |
| 토큰 잘림 | 문장 token 길이를 128로 truncation |
| 빈 기사·입력 타입 검사 부족 | 소비 코드가 키를 직접 조회; tokenizer나 tensor 단계에서 실패 가능 |
| 학습 재현성 | seed·결정론 옵션·모델 revision·학습 메타데이터 없음 |
| 대용량 원본 로딩 | 약 1.16GB train 원본을 제한 적용 전에 전체 json.load |
| 가공 데이터 메모리 로딩 | Dataset이 모든 기사를 self.data에 보관 |
| P3 의미 검증 없음 | 구조·기사·ID만 검사; 사실성·자연스러움은 강제 확인하지 않음 |
| 이전 output 재사용 가능성 | 앞 단계 실패 후 개별 다음 명령이 이전 파일을 읽을 수 있음 |
| API 오류 처리 범위 | 명시적 애플리케이션 재시도·timeout 정책 없음 |
| 환경 정합성 | requirements와 실제 venv 버전 차이 |
| 출력 폴더 준비 | 부모 디렉터리를 생성하는 코드 없음 |

추가로 P2의 원문 순서 정렬은 현재 SRC 고정 자릿수 형식을 전제로 한다. `select_mmr()`를 비어 있지 않은 입력과 `select_count=0`으로 직접 호출하면 첫 문장 하나가 선택되지만 현재 상수·main 호출에서는 해당 조합을 만들지 않는다.

P3는 잘못된 최상위 타입·발화 원소 타입에서 TypeError나 AttributeError가 날 수 있다. 모든 `source_sentence_ids`가 빈 배열이어도 구조 검증은 통과할 수 있다. JSON 파싱·검증 실패 시 신규 결과는 저장하지 않지만 과거 파일은 남는다.

성능 수치를 계측한 벤치마크, GPU/MPS별 동일성 실험, 최종 대본 품질 평가 수치는 현재 코드에서 확인되지 않음. 현재 후보 8개 규모의 반복 cosine 계산은 대규모 최적화를 요구하는 근거가 아니다.

<a id="chapter-20"></a>

## 20. 향후 개선 방향

아래 표는 현재 구현 기능이 아니라 향후 검토할 항목이다. 현재 모델 구조와 알고리즘을 유지하면서도 먼저 적용할 수 있는 개선을 우선한다.

| 개선 방향 | 현재 상태 | 개선 목적 / 범위 |
| --- | --- | --- |
| requirements 정리 | 파일 존재, 환경과 불일치 | 실제 검증 조합과 설치 명세 정합성 확보 |
| 입력 validation | 명시적 통합 검사 없음 | 빈 입력·필수 필드·타입·128문장 제한을 명확한 오류로 안내 |
| P3 타입 검사 | 부분 구현 | 비정상 응답에 일관된 검증 오류 제공 |
| 최소 테스트 | 테스트 파일 없음 | 전처리·mask·MMR·validator·import 회귀 확인 |
| random seed·메타데이터 | 미구현 | 학습 조건 기록과 재현성 향상 |
| streaming preprocessing | 미구현 | 원본 전체 메모리 로딩 완화, 변환 규칙 유지 |
| pipeline runner | 미구현 | 단계 성공 여부를 확인하고 순서대로 실행 |
| Git 자산 정책 | 기본 .gitignore 존재 | 모델·원본 데이터·출력의 배포 및 추적 정책 추가 검토 |
| factuality judge | 미구현 | 생성 발화와 원문 근거의 의미적 일치 평가 |
| naturalness judge | 미구현 | 대화 연결·질문·구어체 품질 평가 |
| multi-article processing | 미구현 | 기사별 입출력 분리와 ID 범위 관리 |

factuality judge·naturalness judge·다중 기사 처리는 새로운 기능이며 현재 설계의 보장으로 설명하지 않는다. 추가 모델이나 API 사용이 필요할 수 있으므로 별도 설계·평가 대상이다. 현 구조에서 경로 파일이나 범용 서비스 계층을 먼저 추가해야 할 필수 근거는 없다.

<a id="chapter-21"></a>

## 21. 최종 요약

이 프로젝트는 이미 문장으로 나뉜 한국어 기사 한 건을 받아 중요한 원문 문장을 선택하고 2인 뉴스 팟캐스트 대본을 만든다. 오디오 생성이 아닌 JSON 대본 생성까지가 현재 구현 범위이다.

학습은 `training.prepare_data`로 원본의 정답 문장 인덱스를 이진 라벨 JSONL로 바꾸고, `training.train`으로 KLUE-BERT·문장 위치 임베딩·2층 문장 간 Transformer·분류 head를 학습하여 `models/salience.pt`를 저장한다. `training.inspect_predictions`는 검증 기사 한 건의 수동 점검 도구이다.

추론은 프로젝트 루트에서 다음 순서로 실행한다.

```text
python -m salience.predict
  → 모든 원문 문장의 ID·importance_score
  → outputs/sentence_scores.json

python -m selection.mmr
  → 중요도 상위 8개에서 MMR 최대 5개
  → outputs/selected_sentences.json

python -m podcast.generate
  → 선택 원문만 근거로 Gemini 대본 생성
  → 6발화·기사·화자·근거 ID 검증
  → outputs/podcast_script.json
```

최종 대본의 `source_sentence_ids`는 P2와 P1의 `sentence_id`를 가리킨다. 현재 예시에서 T002는 SRC002, T004는 SRC003, T006은 SRC005·SRC006·SRC009를 근거로 표시한다. 이 연결은 원문 조회를 가능하게 하지만 발화의 의미적 사실성까지 증명하지는 않는다.

현재 활성 흐름에는 Legacy outline 단계가 없다. 설치 환경 불일치, 입력 검증 범위, seed 부재, 고정 파일 운영과 API 실패 처리의 한계를 함께 이해해야 한다. 현재 가중치의 실제 학습 이력과 최종 API 생성 이력은 현재 코드에서 확인되지 않음.

### 문서 검토 기준

- 주요 소스 10개와 현재 파일 경로를 대조했다.
- 상수·하이퍼파라미터·함수 이름은 현재 소스 기준으로 작성했다.
- 활성 JSON의 ID와 점수는 현재 산출물에서 가져왔다.
- 학습 데이터는 train 1,000건·valid 200건을 확인했다.
- 현재 대본은 validator를 통과했으며 API를 새로 호출하지 않았다.
- Legacy를 현행 실행 순서와 분리했다.
- 소스 코드·환경변수 파일·기존 산출물은 문서 작성 과정에서 변경하지 않았다.

작성 기준: 현재 repository 구현
