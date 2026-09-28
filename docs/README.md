# 설계 문서

## ⚠️ P 단계 번호 — 정본은 이것이다

구 파이프라인(`legacy/`)과 신설계가 같은 이름을 다르게 쓴다. **아래가 정본이다.**

| | 신설계 (정본) | 구현체 (`legacy/`, 구 번호) |
|---|---|---|
| P0 | 자료 수집·정규화 (PDF/URL → 기사) | — |
| P1 | **사실 추출** (FACT/QUOTE/OPINION) | BERT 회귀 중요문장 예측 |
| P2 | 아웃라인 (a 필터 / b 생성 / c 커버리지) | SBERT + MMR 문장 선택 |
| P3 | 대본 생성 | Gemini 대본 생성 (거의 일치) |

`docs/legacy/pipeline_design_v0.md`의 P1/P2는 **구 번호**다.
BERT salience는 버리는 게 아니라 신설계 P2a(후보 필터) 자리로 내려보내는 것을 검토 중.
체크포인트(477MB)는 git에 없다 — `각단계정보/AI/models/salience.pt`.

## 문서

| 파일 | 내용 | 상태 |
|---|---|---|
| [architecture.md](architecture.md) | 시스템 구조 · 왜 이렇게 나눴는가 | v1 |
| [roadmap.md](roadmap.md) | 미결 사항과 실행 순서 | v1 |
| [pipeline/j1_factuality.md](pipeline/j1_factuality.md) | J1 사실성 Judge (Q1/Q2/Q3, 프롬프트 전문) | v3 |
| [pipeline/j2_integration.md](pipeline/j2_integration.md) | J2 통합 검증 · J3 폐기 · J4 격하 | v1.0 |
| [pipeline/p4_merge.md](pipeline/p4_merge.md) | P4 병합·브릿지·조립 | v1.0 |
| [pipeline/p5_normalize_prompt_draft.md](pipeline/p5_normalize_prompt_draft.md) | P5 정규화 규칙 초안 | ⚠️ 아래 참고 |
| [reference/](reference/) | 마이 모닝 브리핑 레퍼런스 | 원본 투입 필요 |

## 문서 간 알려진 불일치

작성 시점이 달라(9/11 → 9/18 → 9/27 → 9/29) 뒤 문서가 앞 문서의 근거를 무효화한 자리가 있다.
코드는 **아래 결론을 따른다.**

### 1. P5는 코드 + LLM 분리 (해결)

`j2_integration.md` 8장은 J3를 폐기하며 "P5는 코드"라고 적었으나,
`p5_normalize_prompt_draft.md`는 LLM 프롬프트다. 규칙 1·2(숫자·약어)는 코드로 가능하지만
규칙 3·4(억양·호흡)는 본질적으로 판단이다.

**결론 — 분리한다.**

```
P5a [코드]  숫자·단위·약어 한글화    → assert 대상
P5b [LLM]   구두점만 삽입·교체       → strip_punct(out) == strip_punct(in)
```

P5b의 자유도를 구두점으로 자르면 값 보존 검증이 한 줄이 된다.
한글 수사 파서(`extract_values`)를 만들 필요가 없어진다.
`stages/p5_normalize.py` 참고. J3 폐기 근거도 이 형태로 유지된다.

### 2. 에피소드 길이 — 7~10분, 팩트 밀도에서 유도 (해결)

`j2_integration.md` 6장의 "기사당 75초"는 5분 제품을 전제한 값이었고,
`p4_merge.md` 10장의 "P2 선택 수를 올려라"는 27분 레퍼런스를 전제한 값이었다. 둘 다 폐기.

**결론** — 목표 7~10분. 단, 길이를 위에서 주지 않는다. 두 제약을 비대칭으로 건다.

```
팩트 밀도     → 쌍 수의 상한.  넘으면 지어낸다 (FABRICATION, J1이 잡음)
에피소드 예산 → 그 안에서 축소. 줄이면 누락일 뿐이다 (P2c가 recall로 잡음)
```

**위로 늘리는 건 위험하고 아래로 줄이는 건 안전하다.** 그래서 둘 중 작은 쪽을 쓰고,
줄였으면 사용자에게 알린다. 목표 창은 하드 게이트가 아니라 리포트 기준이다.

실제 VOU 기사로 재본 결과(`tests/test_real_articles.py`):

| 자료 | 꼭지당 상한 |
|---|---|
| 3건 | 4쌍 |
| 4건 | 3쌍 |
| 5~6건 | 2쌍 |

`text/budget.py` 참고.

### 3. BRIDGE_Q — 턴은 하나, part별로 생성 주체 분리 (해결)

`p4_merge.md` 3장은 ③도입+질문을 P3로 뺐고, 레퍼런스는 4파트가 한 턴이다.

**결론 — 둘 다 지킨다.**

| part | 생성 | 검증 | 입력 |
|---|---|---|---|
| recap | P4b | J2 | 직전 기자 답변 |
| bridge | P4b | J2 | topic_label |
| headline | **P3** | **J1** | 그 기사 팩트카드 |
| question | **P3** | **J1** | 그 기사 팩트카드 |

`text`는 코드가 parts를 이어 붙인다. `contracts/script.py` 참고.

### 4. ANSWER_LEAK — 코드 판정 (해결)

`j1_factuality.md` 2장은 J2로 넘겼고 `j2_integration.md` 12장은 보류했다.
현재 설계대로면 아무도 안 잡는다.

**결론** — LLM 게이트를 만들지 않는다.
`premise_fact_ids ∩ asks_about ≠ ∅` 이면 위반. 코드가 판정한다.
앵커가 사실을 말하는 것 자체는 위반이 아니다(레퍼런스 질문의 26%가 숫자를 담는다).
자기가 묻는 바로 그 사실을 이미 말했을 때만 위반이다. `contracts/script.py::Turn.leaks_answer`.

### 5. 팩트카드 타입 — 두 축으로 직교화 (해결)

설계 문서는 `FACT / QUOTE / OPINION` 세 타입으로 썼으나, 실제 VOU 기사에
**직접 인용이면서 의견인** 문장이 있다.

> 황인성 한국사립대학총장협의회 사무총장은 "…정부의 직접적인 재정 투자가 필요하다"며

세 타입으로는 이 카드를 표현할 수 없다. 두 축이 직교한다.

| | 판정 |
|---|---|
| `type: FACT \| OPINION` | Q3 UNATTRIBUTED — 귀속이 필요한가 |
| `quote: str \| None` | Q3 QUOTE_ALTERED — 문자열 대조 대상인가 |

문서의 로직 자체는 원래 이 두 축이었다. `contracts/fact.py` 참고.

## 입력 — 붙여넣기 (2026-09-29 확정)

방송국 담당자가 기사 본문을 붙여넣고 제목·발행일을 입력한다.
붙여넣기 하나가 기사 하나다. 자세한 것은 [roadmap.md](roadmap.md).

실제 기사 2건 측정 (`tests/fixtures/articles/`):

```
본문 1,354 ~ 1,407자   문단 9~10   문장 15~18   낭독 177~182초
```

- **원문이 최대 꼭지 예산보다 길다.** 확장이 아니라 압축 문제다
- 문체가 이미 방송체(합쇼체)다 → P3는 문체 변환이 아니라 **1인 서술 → 2인 대담 분해**
- 붙여넣기 오염이 없다 → 정제 필터는 안전망일 뿐
- `지난 8월 21일` — 기사 작성일 기준 상대 표현이 실재한다. **발행일 입력이 필수**
- 숫자 밀도 편차가 크다 (14개 vs 1개) → 팩트카드는 수치 외에 조치·정의도 담아야 한다

## 미해결

- **P1 팩트카드 자체가 검증되지 않는다.** 닫힌 세계 원칙의 구조적 대가.
  P1이 원문을 잘못 읽으면 J1은 통과시킨다. 향후 과제.
- **이종 provider 배관 미구현.** J2 착수의 선행 조건. `providers/` 참고.
- **P0 설계 없음.** 교내 매거진 PDF 한 건에 기사 여러 건 / 다단 레이아웃.
  실물 파싱 테스트가 먼저.
