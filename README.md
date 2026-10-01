# 둥실둥실 (ax-podcast-pipeline)

한국어 뉴스 기사를 **앵커–리포터 대담 형식의 방송용 팟캐스트**로 자동 변환하는 파이프라인.

## 이 프로젝트의 본체

뉴스→오디오 변환이 아니라 **다단계 검증 시스템**이다.

기사를 읽고 대본을 쓰는 건 LLM 몇 번 호출하면 된다. 실제 문제는
**"그 대본이 원문에 없는 걸 지어내지 않았다는 걸 어떻게 증명하느냐"** 이고,
학술적 기여점도 거기 있다 — LLM Judge의 판정이 사람 평가자와 얼마나 일치하는지를
측정하는 캘리브레이션. "우리 Judge가 잘 걸러냅니다"가 아니라
**"우리 Judge와 사람의 일치도가 얼마입니다"** 로 말할 수 있게 만드는 것.


## 파이프라인

```
P0  자료 정제            붙여넣은 기사 → 헤더·오염 제거 → 문장 분할
P1a 문장 중요도          BERT salience. P2 선택의 입력
P1b 사실 추출            팩트카드 (FACT/OPINION × 인용 여부) + 날짜 절대화
P2a 결정론적 코드 필터
P2b LLM 아웃라인 생성
P2c 커버리지 검증        집합 비교 (카드 → 대본, recall)
P3  대본 생성            팩트카드만 보고 씀
    코드 검증            길이 · 화자 교대 · 문자셋
J1  사실성 Judge         ← 기사 단위 하드 게이트 (Q1/Q2/Q3)
P4a 코드 병합
P4b LLM 브릿지 생성
P4c 코드 조립
J2  통합 검증            ← 브릿지 하드 게이트
P5  TTS 정규화           P5a 코드 + P5b LLM(구두점만)
    → TTS                Qwen3-TTS 음성 복제
```

J3는 폐기하고 P5 내부 assert로 대체했다. J4는 상시 게이트에서 빼고
P5 규칙 개발용 일회성 측정 도구로 뒀다. **Judge는 둘이고 나머지는 코드다.**

## 설계를 관통하는 원칙

> **검증으로 잡기보다 생성을 제약한다.**

검증이 어려우면 검증기를 똑똑하게 만들 게 아니라 생성을 제약한다.
변환이 일어나지 않으면 변환을 검증할 일도 없다. 적용 사례:

| 제약 | 그래서 가능해진 것 |
|---|---|
| 인용문 원문 복사 강제 | QUOTE_ALTERED 문자열 대조 |
| P4b에 다음 기사 본문 미제공 | 기사 간 종합·없던 수치가 구조적으로 불가능 |
| topic_label을 제목 단어로 제한 | 포함검사 한 줄로 검증 |
| 상대 날짜를 코드가 계산 | "상대 표현이 틀렸는가"를 검증할 일이 없음 |
| P5b가 구두점만 변경 | 값 보존이 `strip_punct(a) == strip_punct(b)` |
| **길이를 팩트 밀도에서 유도** | 길이를 채우려는 hallucination 압력 자체가 없음 |

## 구조

이 레포는 **파이프라인 하나**다. 서비스와 웹은 별도 레포다.

```
src/ax_podcast/
  contracts/           pydantic 계약 — 단일 출처
  stages/              P0~P5
  judges/              J1 · J2
  text/                결정론 유틸 (길이예산 · 날짜 · 검사)
  providers/           모델 추상 + assert_distinct()
  presets/default.yaml 단계별 모델 배치 · 임계값
schemas/               계약에서 생성. 다른 두 레포가 소비하는 발행물
docs/                  설계 문서
evals/                 캘리브레이션 자산 (발표 산출물)
legacy/                구 파이프라인 (BERT salience + SBERT/MMR)
```

| 레포 | 역할 |
|---|---|
| **ax-podcast-ai** (여기) | 파이프라인 라이브러리 + CLI. 웹을 모른다 |
| ax-podcast-api | FastAPI + SQLite. 이 패키지를 pip로 받아 호출만 한다 |
| ax-podcast-web | Vite + React. `schemas/` 에서 타입을 뽑는다 |

**파이프라인이 웹을 모르는 것이 중요하다.** 캘리브레이션 숫자는 수백 번 돌려야
나오는데, 그때마다 서버를 띄워야 하면 실험 속도가 죽는다. 레포를 가른 것은
이 경계를 약속이 아니라 구조로 만들기 위해서다 — 여기서 FastAPI를 import하는
코드는 애초에 컴파일되지 않는다.

## 시작하기

```bash
pip install -e ".[dev]"

# 에피소드 길이 예상
ax-podcast estimate --sources 4
ax-podcast estimate --facts 6 5 7 6

# 계약에서 JSON Schema 생성 — 바뀌면 커밋한다 (다른 두 레포가 읽는다)
ax-podcast schema --out schemas/

pytest
```

## 문서

[docs/README.md](docs/README.md) — 설계 문서 인덱스와 현재 미결 사항.
