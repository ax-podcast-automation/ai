# 2인 대담 경로 (아카이브)

main 은 2026-11-26 부터 **아나운서 1인 낭독 전용**이다
([docs/pipeline/monologue_and_coverage.md](../../docs/pipeline/monologue_and_coverage.md)).
앵커–리포터 대담 경로는 지운 것이 아니라 아래 두 곳으로 옮겼다. 이 폴더에는 코드가 없다.

| 위치 | 커밋 | 용도 |
|---|---|---|
| 태그 `dialogue-v1` | 35ffa97 (PR #4 머지) | 대담 경로의 마지막 버전. 읽기·재현용 |
| 브랜치 `archive/dialogue` | 같은 커밋에서 시작 | 대담 쪽을 손볼 일이 생기면 여기서 작업 |

```bash
git checkout dialogue-v1          # 또는 git worktree add ../ai-dialogue dialogue-v1
pip install -e .
pytest                            # 2026-11-26 기준 583 passed
```

`refs/anchor.wav`·`refs/reporter.wav` 는 gitignore 대상이다. 없으면
`test_voices_root_is_separate_from_the_manifest_root` 하나가 실패한다 — 코드 문제가 아니다.

---

## main 에서 빠진 것

### 모듈

| 파일 | 내용 |
|---|---|
| `src/ax_podcast/judges/j2_integration.py` | J2 — 브릿지 사실성 게이트 + 자연스러움 점수 |
| `src/ax_podcast/stages/p4_merge.py` 의 P4b | 기사 사이 브릿지 생성(LLM) — `make_bridge(s)`, `check_bridge`, `fallback_slot`, `compose_bridge_text`, `BridgeSlot` |
| `src/ax_podcast/stages/p4_merge.py` 의 대담 상수 | `OPEN_ANCHOR`, `OPEN_REPORTER`, `LEAD_FIRST`, `LEAD_LAST`, `CLOSE_ANCHOR_1/2`, `CLOSE_REPORTER` |
| `src/ax_podcast/stages/p4_merge.py` 의 대담 검사 | `_check_alternation`, `ASSEMBLED_BANDS` |
| `src/ax_podcast/stages/p3_script.py` 의 대담 부분 | 질문–답변 쌍 `build_segment`, `drop_unanswerable_pairs`, 질문 종류·리액션 반복 검사, Q/A 길이 밴드 |
| `src/ax_podcast/stages/p2_outline.py` 의 질문 축 | beat 의 `asks_about`, 쌍 수 맞추기 |
| `src/ax_podcast/pipeline.py` | `_salvage`(쌍 덜어내기), `DISTINCT_PAIRS` 의 `("p4b", "j2")` |
| `src/ax_podcast/contracts/script.py` | `BridgeParts`, `Turn.premise_fact_ids`, `Turn.asks_about`, `leaks_answer()`, `Segment.qa_pairs`, 화자 `ANCHOR`/`REPORTER`, 역할 `LEAD_Q`/`BRIDGE_Q`/`FOLLOWUP_Q`/`ANSWER` |

### 코드 검사 코드

`ANSWER_LEAK`, `SPEAKER_ORDER`, `PAIR_COUNT`, `QUESTION_WITHOUT_OPINION`,
리액션·긍정어·질문 종류 반복, Q/A 길이 밴드.

### 프롬프트

`p3_script.txt`, `p3_rewrite.txt`, `p4b_bridge.txt`, `j2_gate.txt`, `j2_naturalness.txt`.
`p2_outline.txt` 는 낭독용으로 교체됐다 — 대담판은 태그에 있다.

### 테스트

| 파일 | 상태 |
|---|---|
| `tests/test_j2_integration.py` | 통째로 빠짐 |
| `tests/test_rewrite_loop.py` | 통째로 빠짐 (낭독 폴백 사다리 테스트로 대체) |
| `tests/test_p3_script.py`, `tests/test_p4_merge.py` | 대담 케이스 빠짐, 낭독 케이스로 다시 씀 |
| `tests/test_p2_outline.py`, `tests/test_pipeline.py`, `tests/test_contracts.py` | 질문 축·브릿지·화자 관련 케이스만 빠짐 |

### 툴

`tools/build_manual_episode.py` (수기 대담 대본 → P5 산출물), `tools/ab_render.sbatch` (대담 A/B 렌더).

정확한 목록은 `git diff dialogue-v1 83c349d` (2단계 커밋)가 정본이다.

---

## 발표 수치 — 어디에 있나

**2026-11-26 현재, 발표에 쓸 수 있는 J2 수치는 아직 없다.**

| 수치 | 상태 | 근거 |
|---|---|---|
| J2 주입 위반 검출률 (정상 20 + 주입 20) | **미측정.** `evals/j2_injection/` 없음 | `evals/README.md`, `docs/pipeline/j2_integration.md` §7.2 |
| J1 Cohen's Kappa | 미측정. `evals/j1_calibration/` 없음. J1 은 main 에 그대로 남으므로 측정은 main 에서 해도 된다 | `evals/README.md` |
| 실기사 3건 실모델 실행 (교육교부금·직무발명·트로이카) | 배관 확인용. **생성·심판이 모두 Gemini 라 검출률로 쓸 수 없다** | `docs/runs/2026-10-03-first-real-model-run.md` |
| 대학주보 5건 `r_20261030T0124_a01e` | 기사 2/5 · 재작성 6회 · 브릿지 1개 PASS · 자연스러움 3/5 · 3분 4초. 이것도 Gemini 단독 | `runs/` 는 gitignore — 레포에 없고 작업 머신에만 있다 |

J2 검출률을 측정하려면 **`dialogue-v1` 기준으로**, 심판을 다른 벤더(Claude)로 옮긴 배치에서 해야 한다.
발표 자료에는 "대담 경로(`dialogue-v1`) 기준 수치"라고 명시한다.

---

## 알려진 버그 — 고치지 않고 남겨 둔다

**재작성 때 후속 질문(`FOLLOWUP_Q`)이 사라진다.** `r_20261030T0124_a01e` 에서 5건 중 3건이 드롭된 주원인이다.

- **원인:** `p3_rewrite.txt` 의 출력 스키마는 `answer → followup` 순서이고, 초안 프롬프트에 있는
  "`pairs[0].followup` 은 null" 안내가 없다. `build_segment` 는 `pairs[i].followup` 을
  "답변 i **앞의** 질문"으로 읽고 `i=0` 은 버린다. 모델이 직전 대본 순서대로
  `pairs[0] = {T002 답, T003 질문}` 을 내면 고친 질문은 버려지고, T003 은 빈 문자열이 된다.
- **증상:** 재작성 6회 중 6회 `EMPTY_TEXT`(T003), 초안에서는 0회. 같은 자리가 반복되니 stuck 이 되고,
  `_salvage` 는 `min_pairs=2` 때문에 2쌍 꼭지를 살리지 못해 드롭된다.
- **확인 방법:** 그 형태의 응답을 `build_segment` 에 넣으면 2회차 아티팩트와 턴 텍스트가 글자까지 일치한다.
  원 응답은 저장되지 않았다.
- **고친다면:** `p3_rewrite.txt` 에 초안과 같은 "`pairs[0].followup` 은 null" 안내를 넣거나,
  `build_segment` 가 위치가 아니라 `beat_id` 로 질문을 맞추게 한다. `archive/dialogue` 에서 할 것.
- **영향:** `dialogue-v1` 로 재작성 경로를 거치는 수치(기사 생존율, 재작성 횟수)를 내면 이 버그가 섞인다.
  J2 검출률은 재작성 경로와 무관하다.
