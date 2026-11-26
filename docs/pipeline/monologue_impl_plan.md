# 1인 낭독 전환 — 구현 계획 (설계안 v2.1 §4 1~6단계)

작성 2026-11-26 · 상태: **승인 (2026-11-26, P1~P7 추천안 확정)** · 설계 정본: [monologue_and_coverage.md](monologue_and_coverage.md)

각 단계 = 커밋 1개, 끝에 `pytest` 전체 통과. `schemas/` 가 바뀌는 커밋은 메시지에 "schema 변경".

---

## 0. 승인받을 결정 7개

| # | 결정 | 추천 | 왜 |
|---|---|---|---|
| P1 | 2단계 이후 파이프라인을 어떻게 초록으로 유지하나 | **파이프라인을 단계별로 다시 키운다.** 2단계에서 대담 경로를 걷어내면 `run_episode` 는 P2 까지만 돌고, 3단계(P3·J1) → 4단계(사다리) → 5단계(P4·P5) → 6단계(TTS) 순으로 다시 늘린다. end-to-end 테스트도 그 순서로 돌아온다 | §4 순서 그대로는 2단계 직후 P3 가 없어 `run_episode` 가 돌 수 없다. skip 으로 덮는 것보다 "어디까지 도는지"가 커밋마다 정직하다 |
| P2 | `현재` (D5) | 맨 `현재` 는 목록에서 빼되 **`현재 N일` (날짜 기준점)은 계속 금지** | `dates.py` 가 금지 근거로 든 레퍼런스 EP04 사고가 "현재 26일"이다. 실기사의 `현재` 4건(종말시계 "현재 자정 85초 전"·"현재 상황을", 대학주보 2건)은 전부 날짜가 아니다 |
| P3 | L2 뒤 J1 재판정 | **잘린 문단만 J1 재판정.** 실패하면 L3 | J1 은 문항당 span 을 하나만 낸다. 같은 문항 위반이 한 문단에 둘이면 L2 가 하나만 지운다. 설계안 표의 "J1 통과분만 남음"을 보장하려면 재판정이 필요하다. 비용은 잘린 문단 수만큼 |
| P4 | L2 통과 조건 | **리드 문단에 1문장 이상 남고, 빈 문단은 뺀다** (설계안: "리드 + 1문단 이상") | 5건 에피소드는 기사당 1문단(§2-5)이라 "리드 + 1문단"을 영원히 못 채운다 |
| P5 | L3 의 상대 날짜 | 원문 문장 중 **금지 상대 표현이 남거나, `지난/오는 N일`·`지난달`·`올해`·`지난해` 가 방송일 기준으로 다른 날을 가리키게 되는 문장은 제외** (`이날 ` 삭제 자동 수정은 L3 에도 적용) | L3 는 P1 의 날짜 절대화를 거치지 않은 원문이다. 기사 10월 8일·방송 11월 2일이면 "지난 8일"은 11월 8일로 들린다. 고쳐 쓰지 않고 빼기만 하므로 §6 "다듬지 않는다"와 맞는다 |
| P6 | LLM 경로가 아예 실패할 때 | **P1 카드 0장 · ProviderError · JSON 파싱 실패 → 곧바로 L3.** 드롭은 본문 문장 0건일 때만 | L3 는 P0 문장만 쓰므로 P1 이후가 죽어도 기사는 나간다. 지금은 "팩트카드가 없습니다"가 드롭 사유다 |
| P7 | 방송국 오프닝·클로징 원문 위치 | `presets/default.yaml` 에는 `{program}` 자리표시가 든 **일반 문구**, VOU 실제 멘트(아나운서 실명 포함)는 **레포 밖** `private_assets/stations/vou.yaml` 에 두고 `AX_CONFIG` 로 덮어쓴다 | 레포는 발표 전 공개된다(메모). 실명이 든 멘트를 커밋하면 공개 레포에 남는다. 테스트는 임시 yaml 로 "원문 그대로"를 검증한다 |

부수 사항 — 메모에 "`contracts/`·`text/`·`run/store.py`·`providers/base.py` 는 완성품이라 건드리지 않는다"가 있다.
이번 설계는 `contracts/`·`text/` 변경을 요구하므로 그 규칙의 예외로 본다. `store.py` 는 메서드 1개 추가,
`providers/base.py` 는 손대지 않는다.

---

## 1단계 — 게이트 재분류 + 자동 수정 (대담 경로 위에서)

대담 코드가 아직 있는 상태에서 한다. 자동 수정 함수는 `text/` 에 두므로 2단계 이후에도 그대로 쓴다.

| 파일 | 변경 |
|---|---|
| `src/ax_podcast/text/dates.py` | `FORBIDDEN_RELATIVE` 에서 맨 `현재` 제거, `현재\s*\d+일` 추가 (P2). 모듈 docstring 갱신 |
| `src/ax_podcast/text/autofix.py` **(새)** | `autofix(text) -> tuple[str, list[str]]` — 큰따옴표(`"` `“` `”`)→`'`, 인용 밖 `이날 `·`이날, ` 삭제. 적용한 수정 코드 목록을 돌려준다. **글자를 더하지 않는다** (삭제와 따옴표 교체만) |
| `src/ax_podcast/stages/p1_facts.py` | `normalize_quote_style` 을 `text/autofix.py` 의 것으로 교체 (중복 제거) |
| `src/ax_podcast/stages/p3_script.py` | `build_segment` 직후 각 텍스트에 `autofix` 적용 → **J1 이 고친 텍스트를 판정**한다 (P4 의 `P3_TEXT_MUTATED` 와 충돌 없음). 적용 사실은 soft finding `AUTOFIX_QUOTE_STYLE` / `AUTOFIX_INAL` 로 checks json 에 남는다. `QUOTE_STYLE` 은 hard 로 남겨 autofix 회귀 감시용. `INSTRUCTIONS["FORBIDDEN_RELATIVE_DATE"]` 문구에서 `이날`·`현재` 제거 |

테스트

| 파일 | 테스트 |
|---|---|
| `tests/test_autofix.py` **(새)** | `test_double_quotes_become_single` · `test_curly_quotes_become_single` · `test_inal_is_removed_outside_quotes` · `test_inal_inside_a_quote_is_kept` · `test_autofix_only_deletes_or_swaps_quotes` (실기사 4건 전 문장에 대해 성질 검사) · `test_autofix_is_idempotent` |
| `tests/test_dates.py` | 추가 `test_bare_hyeonjae_is_allowed` (픽스처 종말시계 두 문장) · 이름 변경 `test_forbidden_relative_detected` → `test_hyeonjae_with_a_day_is_still_forbidden` (EP04 "현재 26일" 유지) |
| `tests/test_p3_script.py` | `test_double_quote_is_hard` → `test_double_quote_is_fixed_not_rewritten` · 추가 `test_inal_is_fixed_before_the_checks` · `test_hyeonjae_alone_does_not_trigger_a_rewrite` |
| `tests/test_real_articles.py` | `test_field_report_uses_forbidden_relative_expressions` — `"현재" in hits` 를 `"이날" in hits` 와 `"현재" not in hits` 로 |

---

## 2단계 — 계약 변경 + 대담 전용 제거 + `schemas/` 재생성 — **schema 변경**

### 2-1. 계약 (`src/ax_podcast/contracts/`)

| 위치 | 변경 |
|---|---|
| `common.py` `Speaker` | `Literal["ANNOUNCER"]` |
| `common.py` `TurnRole` | `Literal["OPENING", "TRANSITION", "NEWS", "CLOSING"]` |
| `common.py` `Origin` | `"P4b"` 제거 → `"P0" "P1" "P2" "P3" "template" "human"` |
| `common.py` `VerifiedBy` | `"J2"` 제거 → `"J1" "code" "human" \| None` |
| `common.py` `BridgeRelation` | 제거 |
| `common.py` `Level` **(새)** | `Literal["L0", "L1", "L2", "L3"]` |
| `script.py` `Part`, `BridgeParts` | 제거 |
| `script.py` `Turn` | 제거: `parts`, `premise_fact_ids`, `asks_about`, `render_group`, `leaks_answer()`. **추가: `source_unit_ids: list[str] = []`** — L3 문단이 복사한 P0 문장. 나중에 원문 대조를 다시 돌릴 수 있고, 들어보다 "이 문장 어디서 왔나"에 바로 답한다 |
| `script.py` turn_uid 규칙 | 기사 문단 `A01.P01`, 전환 `X.TR.A01`, 오프닝 `X.OPEN.1`, 클로징 `X.CLOSE.1`. 문단 id 가 L1 의 키다 |
| `script.py` `Segment` | 제거: `qa_pairs`. **추가: `level: Level = "L0"`**. `topic_label` 은 유지 (frontend 가 꼭지 제목으로 쓸 수 있고 P2b 가 계속 만든다) — description 만 "꼭지 이름. 제목 단어만"으로 |
| `script.py` `EpisodeScript` | docstring 의 J2 언급 제거. `unverified()` 유지 ("남아 있으면 안 되는 턴") |
| `run.py` `StageVersions` | `p4b_model`, `j2_model` 제거 |
| `__init__.py` | 위 제거·추가 반영 |

`schemas/episode_script.schema.json`, `schemas/run_meta.schema.json` 재생성 (`python -m ax_podcast schema --out schemas/`).
나머지 4개는 바뀌지 않아야 한다 — diff 로 확인.

### 2-2. 지우는 파일

| 파일 | 비고 |
|---|---|
| `src/ax_podcast/judges/j2_integration.py` | |
| `src/ax_podcast/prompts/p4b_bridge.txt` `j2_gate.txt` `j2_naturalness.txt` `p3_script.txt` `p3_rewrite.txt` | 낭독 프롬프트는 3·4단계에서 새 이름으로 |
| `tests/test_j2_integration.py` `tests/test_rewrite_loop.py` | |
| `tools/build_manual_episode.py` `tools/ab_render.sbatch` | 대담 A/B 전용 (`BridgeParts`, `compose_bridge_text` 사용) |

`docs/pipeline/j2_integration.md`, `p4_merge.md` 는 지우지 않고 맨 위에 "대담 경로(`dialogue-v1`) 문서" 배너만 단다.

### 2-3. 줄이는 파일 (대담 부분만 걷어냄)

| 파일 | 걷어내는 것 | 남는 것 |
|---|---|---|
| `stages/p3_script.py` | `build_segment`(쌍), `drop_unanswerable_pairs`, `question_kind`, `REACTIONS`, `QUESTION_KINDS`, `OPINION_DEPENDENT`, `AFFIRMATIVE_*`, `STATEMENT_QUESTION`, `TURN_CHAR_BANDS`/`ASSEMBLED_CHAR_BANDS`, `_check_structure`, `headline_rule`, `render_plan`(쌍), `draft`/`rewrite`, `ANSWER_LEAK`·`SPEAKER_ORDER`·`PAIR_COUNT`·`QUESTION_WITHOUT_OPINION` | `ScriptReport`, `HARD_CODES`(남는 것), `INSTRUCTIONS`, `render_cards`, `opinion_rule`, `_check_attribution`, `_speaker_present`, `quoted_spans`, `_check_quotes`, OUTLET 검사 |
| `stages/p4_merge.py` | P4b 전체(`BridgeSlot`, `make_bridge(s)`, `check_bridge`, `fallback_slot`, `bridge_cache_key`, `bridge_uid`, `compose_bridge_text`, `last_reporter_text`), 대담 상수, `_check_alternation`, `ASSEMBLED_BANDS`, `render_groups`, `assemble` | `merge`, `MergeReport`, `_p3_texts`→`_news_texts`, `_check_integrity` |
| `text/checks.py` | `check_bridge_not_question`, `check_no_causal_bridge` | 나머지. **`Finding` 에 `span: str \| None = None` 추가** (L2 가 문장을 찾는 데 쓴다) |
| `text/budget.py` | 쌍 기반 전부 | 4단계 전까지는 비워 두지 않고 3단계에서 문단 기반으로 교체 (아래) |
| `judges/j1_factuality.py` | `parts` 분기 (`judged_text`, `declared_ids`, `mark_verified`) | 문항·tier·프롬프트·`INSTRUCTIONS` 그대로. `SKIP_ROLES` 에 `"TRANSITION"` 추가. `INTRO_ROLES` 는 남기되 낭독에는 해당 역할이 없다는 주석 — 모든 문단 critical, 현재 프리셋의 `intro_strict: true` 와 동작 같음 |
| `stages/p5_normalize.py` | `parts` 처리 | 나머지 |
| `providers/rehearsal.py` | `p4b`, `j2_*`, 대담 `p3`/`p3_rewrite` 핸들러 | 3단계에서 낭독 핸들러 추가 |
| `pipeline.py` | `_script_loop`, `_salvage`, `_bridge_loop`, `_fatal`, J2 호출, `DISTINCT_PAIRS` 의 `("p4b","j2")`. `run_episode` 는 **P0→P1→P2 까지만** (P1 참고) | `ArticleRun.salvaged` 제거, `RunReport.j2_report`·`bridge_retries` 제거 |
| `config.py` | `RetryConfig.j2_bridge` | |
| `presets/default.yaml`, `gemini_only.yaml` | `models.p4b`, `models.j2` | |
| `cli.py` | J2·브릿지 출력 | |

### 2-4. 테스트 (대담 케이스 삭제 — 아카이브에 남음)

| 파일 | 삭제 | 유지·수정 |
|---|---|---|
| `test_contracts.py` | `test_answer_leak_detected_by_code` `test_bridge_headline_needs_grounding` `test_bridge_parts_carry_separate_origins` `test_unverified_turns_are_j2_scope` | 카드 5건 유지. 추가 `test_segment_level_defaults_to_l0` · `test_turn_roles_are_monologue_only` · `test_schemas_match_the_contracts` (생성 스키마 = 커밋된 `schemas/`) |
| `test_p3_script.py` | 대담 26건 (쌍·교대·질문 유형·리액션·긍정어·빈 후속질문·재작성) | 사실성 검사 14건은 3단계에서 문단 입력으로 다시 쓴다 — 2단계에서는 `verify` 단위 테스트만 남긴다 |
| `test_p4_merge.py` | 브릿지·교대·조립 31건 | `merge` 4건 유지 (`segments_follow_the_user_order`, `turn_uids_are_not_renumbered`, `dropped_article_is_excluded_and_recorded`, `dropping_everything_stops_the_episode`) |
| `test_j1_factuality.py` | `j1_sees_only_p3_parts_of_a_bridge_turn` `declared_ids_include_the_headline_part` `p3_parts_are_marked_but_p4b_parts_are_not` `intro_strict_*` 2건 `strict_reading_differs_from_the_gate` | 나머지 27건 유지 (턴 → 문단 입력만 교체). 추가 `test_every_paragraph_is_critical` |
| `test_p5_normalize.py` | `test_parts_keep_the_verified_original` | 40건 유지 |
| `test_pipeline.py` | P3 이후를 요구하는 것 전부 | P0~P2 테스트만 (`pasted_text_is_read_from_storage_key`, `user_order_is_kept`, `missing_sources_stops_without_crashing`, `generator_and_judge_must_differ`, `default_config_passes_the_distinctness_check`). 3~6단계에서 돌아온다 |
| `test_tts_plan.py` `test_tts_render.py` | 화자 교대·`render_groups` 의존 건 | 6단계에서 다시 씀. 2단계는 `ANCHOR`→`ANNOUNCER` 치환으로 통과시킬 수 있는 것만 남김 |

---

## 3단계 — P2/P3 낭독 (L0) + 길이 예산

| 파일 | 변경 |
|---|---|
| `text/budget.py` | 쌍 → 문단. `PARAGRAPH_CHARS = 205` (VOU 데모 6문단 169~239자 중앙값) · `TRANSITION_CHARS = 10` · `TEMPLATE_CHARS` 는 config 오프닝·클로징 실제 길이에서 계산 · `TARGET_SECONDS = (150, 210)` · `MIN_PARAGRAPHS, MAX_PARAGRAPHS = 1, 3` · `FACTS_PER_PARAGRAPH = 2.0` · `paragraphs_for_facts()` · `segment_chars(paragraphs)` · `max_paragraphs_for_episode(n)` (3건→2, 5건→1, §2-5 수치 재현) · `plan_episode` · `estimate_before_p1`. `CHARS_PER_SEC = 5.92` 유지 |
| `config.py` | `LengthConfig`: `target_seconds (150,210)`, `min_paragraphs 1`, `max_paragraphs 3`, `facts_per_paragraph 2.0` (`*_pairs` 제거). `RetryConfig.j1_rewrite` → `paragraph_fix: 2` |
| `stages/p2_outline.py` | `select(facts, article, paragraphs)`. `outline()` 출력 `{"topic_label", "paragraphs": [{"paragraph_id": "P01", "fact_ids": [...], "focus"}]}` — `intro`·`beats`·`asks_about` 제거. `_repair` → `_fit_paragraphs` (카드 한 번씩, 빈 문단 없음, 개수 고정). `coverage()` 는 문단 `fact_ids` 기준 |
| `prompts/p2_outline.txt` | **교체** — 문단 계획. 첫 문장 마커 유지 ("진행 순서를 설계합니다") |
| `prompts/p3_mono.txt` **(새)** | 1인 아나운서 낭독 원고. 카드만 본다. 출력 `{"paragraphs":[{"id":"A01.P01","text":"…","fact_ids":[…]}]}`. 첫 문단 = 리드. 인용 복사·귀속·날짜 규칙은 기존 p3_script 에서 옮김. 첫 문장 마커 "낭독 원고를 씁니다" |
| `stages/p3_script.py` | `render_plan(outline)` (문단), `build_segment(payload, …)` — **id 로 맞춘다**: 계획의 문단 id 순서대로, 응답에 없는 id 는 빈 문단(`EMPTY_TEXT`), 계획에 없는 id 는 `PHANTOM_PARAGRAPH` (hard). `draft()`. `verify()` 낭독판: hard = `PHANTOM_FACT_ID`, `PHANTOM_PARAGRAPH`, `CHARSET_HANJA`, `QUOTE_STYLE`, `FORBIDDEN_RELATIVE_DATE`, `QUOTE_NOT_COPIED`, `UNATTRIBUTED_OPINION`, `NAME_NOT_INTRODUCED`, `OUTLET_SELF_REFERENCE`, `EMPTY_TEXT` / soft = `LENGTH_OUT_OF_BAND`(문단 120~260자), `PARAGRAPH_COUNT`. 모든 finding 에 가능하면 `span` (문제 글자) |
| `providers/rehearsal.py` | 마커 `p3_mono` / 새 p2b 핸들러 — 계획의 카드 문장을 이어 붙여 문단을 만든다 |
| `pipeline.py` | `run_article`: P1 → P2a → P2b → P3 draft → 코드 검사 → J1 (L0만, 실패 시 지금처럼 드롭). 4단계에서 사다리로 교체 |

테스트 — `tests/test_p3_script.py` (다시 씀)
`test_paragraph_ids_come_from_the_plan` · `test_missing_paragraph_is_empty_text` · `test_unknown_paragraph_id_is_phantom` ·
`test_first_paragraph_is_the_lead` · `test_origin_is_p3_so_j1_knows_its_scope` · `test_prompt_does_not_contain_the_article_body` ·
`test_cards_are_the_cache_prefix` · `test_phantom_fact_id_is_hard` · `test_hanja_is_hard` · `test_forbidden_relative_date_is_hard` ·
`test_unattributed_opinion_is_hard` · `test_attributed_opinion_passes` · `test_altered_quote_is_hard` · `test_outlet_self_reference_is_hard` ·
`test_our_school_is_allowed` · `test_name_must_be_introduced_once` · `test_length_is_report_not_gate` · `test_findings_carry_a_span_when_locatable` ·
`test_report_records_model_and_prompt_version` · `test_speaker_detection_is_not_loose`

`tests/test_p2_outline.py`: 선택·라벨·커버리지 25건 유지, `beat`·`asks_about` 4건 → `test_paragraph_count_is_fixed_to_the_budget` · `test_overflowing_paragraphs_are_merged_not_dropped` · `test_every_selected_card_gets_placed` · `test_a_card_is_not_used_in_two_paragraphs`

`tests/test_budget.py` (다시 씀): `test_paragraphs_scale_with_facts` · `test_three_articles_get_two_paragraphs` · `test_five_articles_get_one_paragraph` · `test_three_article_episode_lands_in_150_to_210_seconds` · `test_vou_demo_length_is_reproduced` (데모 1,457자 ≈ 3분 30초 ±10%) · `test_template_chars_follow_the_config`

`tests/test_pipeline.py` 복귀: `test_three_real_articles_get_a_segment_each` · `test_j1_attempts_are_kept_per_attempt` · `test_check_findings_are_written_for_every_attempt`

---

## 4단계 — 폴백 사다리 L1·L2·L3

### 4-1. 모듈

| 파일 | 내용 |
|---|---|
| `prompts/p3_mono_fix.txt` **(새)** | L1. 지적된 문단 + 그 문단의 카드 + 앞뒤 문단(읽기 전용, "고치지 마십시오"). 출력 `{"paragraphs":[{"id","text","fact_ids"}]}` — **지적된 id 만**. 원칙("빼는 것이 첫 번째") 유지. 마커 "지적된 문단을 고칩니다" |
| `stages/p3_script.py` | `fix_paragraphs(segment, violations, facts, provider) -> Segment` — 지적된 id 만 받아들인다. 응답의 다른 id·모르는 id 는 버림. **나머지 문단은 원래 `Turn` 객체를 그대로** 끼운다 (바이트 동일, `verified_by="J1"` 유지 → J1 `targets()` 가 자동으로 건너뜀). 바뀐 문단은 `verified_by=None`, `origin="P3"` |
| `stages/fallback.py` **(새)** | L2 `cut(segment, findings_or_violations) -> Segment \| None`: span 이 든 **문장 전체** 삭제. 문장 분리는 `p0_ingest._split_line` 재사용 (따옴표·소수점·말줄임 처리가 이미 있다). span 을 못 찾는 finding(`UNATTRIBUTED_OPINION`, `NAME_NOT_INTRODUCED`, `PHANTOM_FACT_ID`)이 하나라도 있으면 `None`. 통과 조건 P4. L3 `excerpt(article, chars_budget, paragraphs, broadcast) -> Segment \| None` — §3-3 + P5. `is_verbatim(sentence, unit_text) -> bool` — 허용 변형(따옴표 교체·`이날 ` 삭제·허용 접속어 제거)만 되돌려 원문과 **완전 일치**. 상수 `CONNECTIVES = ("또", "또한", "이에", "그러나", "하지만", "따라서", "아울러", "한편")`, `DEMONSTRATIVES = ("이러한", "해당", "이같은", "이는")` |
| `text/dates.py` | `stale_relative(sentence, published, broadcast) -> bool` — `지난/오는 N일`·`지난달 N일`·`올해`·`지난해`·`내년` 을 기사일 기준으로 풀어 `relativize(…, broadcast)` 와 다르면 True. 기사일이 없으면(`assumed_broadcast`) False |
| `pipeline.py` | `_script_loop` 자리에 `_ladder(...)` → `(Segment, Level)` 또는 드롭. 순서: L0(초안·검사·J1) → L1 ×2 (같은 위반 반복이면 조기 중단) → L2 (+잘린 문단 J1 재판정, P3) → L3. P1 카드 0장 / `ProviderError` / 파싱 실패 → 곧바로 L3 (P6). 드롭은 `excerpt` 가 `None` 일 때만. `ArticleRun.level`. `RunReport.summary()` 첫 토막 = `기사 5/5건 (L0 2 · L1 1 · L2 1 · L3 1)`. `produce_segments(manifest, …) -> list[ArticleRun]` 로 P0~사다리를 떼어 낸다 (불변식 테스트의 대상) |
| `run/store.py` | `fallback(ref, level)` → `p3/fallback/{ref}/{L2,L3}.json` 1개 추가 |
| `providers/registry.py` | `StageProviders` 가 매핑 값으로 **provider 인스턴스**도 받는다 (테스트가 단계별로 가짜를 꽂는다). `assert_distinct` 는 인스턴스의 `name:model` 로 비교 |
| `providers/rehearsal.py` | `p3_mono_fix` 핸들러 |

### 4-2. 불변식 테스트 — `tests/test_coverage_invariant.py`

**대상**: `pipeline.produce_segments` (P0~사다리). P4 없이 "N건 입력 → N건 꼭지"를 본다. 5단계에서 에피소드 단위로 한 번 더.

**입력**: `tests/fixtures/articles/` 실기사 4건 (보도자료형 2·취재형 2). `N ∈ {1, 2, 3, 4}` parametrize. 합성 기사 없음.

**적대적 provider** — `tests/adversarial.py` (테스트 전용, 패키지에 넣지 않음)

| 클래스 | 단계 | 동작 | 왜 고정 응답이 아닌가 |
|---|---|---|---|
| `AlwaysObjectingJudge` | j1 | 프롬프트의 `발화:` 블록을 잘라 **첫 문장을 span 으로** Q1 VIOLATION. Q2·Q3 PASS. 호출 수·판정한 turn_uid 기록 | span 이 발화에 없으면 `verify_span` 이 REJECTED 로 바꿔 실패로 안 센다. 고정 응답으로는 "항상 위반"을 만들 수 없다 |
| `AlwaysAbstainingJudge` | j1 | 세 문항 모두 ABSTAIN (재샘플도 ABSTAIN) | 다른 실패 경로 |
| `HanjaWriter` | p3 | 리허설 응답의 **모든 문장 끝**에 `漢` 을 붙인다 (초안·L1 모두) | 코드 게이트가 매번 잡고, L2 가 모든 문장을 지워야 한다 |
| `FakeProvider(response="not json")` | p3 | 파싱 실패 | |
| `FakeProvider(fail_times=10**6)` | p1 또는 p3 | `ProviderError` | |
| `ScriptedJudge(schedule)` | j1 | 호출 순서별 PASS/위반 스케줄 | 사다리 각 단계에 정확히 멈추는지 |

**테스트 목록**

| 테스트 | 기대 |
|---|---|
| `test_judge_that_always_objects_still_yields_n_segments[N]` | `len(runs) == N` · 드롭 0 · 전부 `level == "L3"` · 모든 NEWS 문단 `origin="P0"`, `verified_by="code"` |
| `test_judge_that_always_abstains_still_yields_n_segments[N]` | 위와 같음 |
| `test_writer_that_always_breaks_the_code_gate_still_yields_n_segments[N]` | 전부 L3 · **J1 호출 0회** (코드 게이트가 먼저) |
| `test_unparseable_writer_still_yields_n_segments` | 전부 L3 |
| `test_writer_outage_still_yields_n_segments` | p3 `ProviderError` → 전부 L3 |
| `test_extractor_outage_still_yields_n_segments` | p1 `ProviderError` → 카드 0장 → 곧바로 L3, P3·J1 호출 0회 |
| `test_ladder_attempts_are_bounded` | `AlwaysObjectingJudge`: 기사당 P3 호출 ≤ 1 + 2, J1 은 **바뀐 문단만** 재판정 (기록된 turn_uid 로 확인) |
| `test_clean_draft_is_l0` / `test_fixed_paragraph_is_l1` / `test_cut_sentence_is_l2` | `ScriptedJudge` 로 각 단계에서 멈춤 |
| `test_only_an_article_without_body_sentences_is_dropped` | units 0 인 기사 1건 + 실기사 2건 → 드롭 1, 나머지 2 생존, 드롭 사유 기록 |
| `test_summary_line_counts_levels` | `기사 3/3건 (L3 3)` 형식 |

L3 성질 테스트 — `tests/test_fallback.py` (실기사 4건 parametrize)

`test_excerpt_is_verbatim` (모든 문장 `is_verbatim`) · `test_excerpt_never_adds_text` (출력 글자 집합 ⊆ 원문 + `'`) ·
`test_excerpt_starts_with_the_lead_sentence` · `test_excerpt_keeps_original_order` · `test_salience_picks_but_order_is_original` ·
`test_excerpt_without_salience_uses_document_order` · `test_excerpt_respects_the_budget` (예산 + 한 문장 이내) ·
`test_connective_is_dropped_only_when_the_previous_sentence_is_missing` · `test_connective_is_kept_when_the_previous_sentence_is_kept` ·
`test_demonstrative_opening_without_its_antecedent_is_excluded` · `test_double_quotes_become_single_in_excerpt` ·
`test_excerpt_has_no_forbidden_relative_dates` · `test_stale_relative_day_is_excluded` (방송일 = 기사일 + 45일) ·
`test_relative_day_in_the_same_month_is_kept` · `test_excerpt_of_an_empty_article_is_none` ·
L2: `test_cut_removes_the_whole_sentence_containing_the_span` · `test_cut_keeps_quotes_intact` ·
`test_cut_fails_when_the_lead_paragraph_empties` · `test_cut_drops_empty_paragraphs` · `test_cut_refuses_unlocatable_findings`

L1 테스트 — `tests/test_p3_script.py` 에 추가 (§1 ② 교훈)

`test_echoing_the_flagged_paragraph_changes_nothing` (직전 문단을 그대로 돌려주면 세그먼트 동일 — round-trip) ·
`test_paragraphs_are_matched_by_id_not_position` (응답 순서를 뒤집어도 같은 결과) ·
`test_unflagged_paragraphs_are_byte_identical_after_a_fix` · `test_fix_response_for_an_unflagged_id_is_ignored` ·
`test_unknown_id_in_a_fix_response_is_ignored` · `test_fix_prompt_shows_neighbours_as_read_only` ·
`test_only_changed_paragraphs_lose_their_verification`

`tests/test_dates.py` 추가: `test_stale_relative_day_detection` · `test_stale_relative_year_detection` · `test_unknown_publish_date_is_never_stale`

---

## 5단계 — P4 조립 (템플릿)

| 파일 | 변경 |
|---|---|
| `config.py` | `StationConfig(opening: str, closing: str, transitions: {first, middle, last})`. `{program}`·`{date}` 자리표시 허용 (없어도 됨). `Config.station` |
| `presets/default.yaml` | `station:` 일반 문구 (P7). `transitions: {first: "첫 번째 소식입니다.", middle: "다음 소식입니다.", last: "마지막 소식입니다."}` |
| `stages/p4_merge.py` | `opening_turns(station, program, date)` · `closing_turns(…)` · `transition_texts(n, station) -> list[str \| None]` (1건 → 없음, 2건 → first·last, n건 → first·middle×(n−2)·last) · `assemble(script, station, broadcast)` — 각 꼭지 맨 앞에 `TRANSITION` 턴(`origin="template"`, `verified_by="code"`, uid `X.TR.A01`). `P3_TEXT_MUTATED` 검사는 NEWS 턴 전체(L3 포함) 대상. FATAL = `P3_TEXT_MUTATED` `ARTICLE_NOT_FOUND` `TOO_FEW_SEGMENTS` `CHARSET_HANJA` |
| `pipeline.py` | `run_episode` = `produce_segments` → `merge` → `assemble` → P5 |

테스트 — `tests/test_p4_merge.py`
`test_opening_is_the_station_text_verbatim` · `test_closing_is_the_station_text_verbatim` (임시 yaml 의 멘트가 바이트 단위로 같은가) ·
`test_transitions_by_article_count[1,2,3,5]` · `test_transition_text_comes_from_config` · `test_transitions_are_template_and_verified_by_code` ·
`test_news_text_is_byte_identical_after_assembly` · `test_mutated_news_text_stops_the_build` · `test_l3_segments_are_assembled_like_any_other` ·
`test_episode_builds_at_every_size` + 2단계에서 남긴 `merge` 4건

`tests/test_pipeline.py` 복귀·추가: `test_three_real_articles_become_an_episode` · `test_announcer_is_the_only_speaker` ·
`test_everything_is_verified_or_template` · `test_every_article_reaches_the_episode_even_if_the_judge_always_objects` (에피소드 단위 불변식) ·
`test_episode_length_lands_near_the_target` (150~210초) · `test_every_stage_leaves_an_artifact` (bridges·j2 경로 제거, fallback 경로 추가) ·
`test_meta_records_models_and_prompt_versions` · `test_single_article_episode_works` · `test_numbers_are_normalized_for_tts`

---

## 6단계 — TTS plan (문단 = 클립)

| 파일 | 변경 |
|---|---|
| `tts/plan.py` | `build_plan(script, voices, pause)`: 클립 = OPENING 1 · **NEWS 문단마다 1** · CLOSING 1. `TRANSITION` 은 별도 클립이 아니라 **다음 문단 클립 앞에 붙인다** (데모 `02_a1_lead` = "첫 번째 소식입니다. 교과와…"). 클립 id `01_opening`, `02_a01_p01`, … `NN_closing`. 쉼 = `tools/render_single_anchor._pause_after` 이식: 오프닝 뒤 900 · 같은 기사 안 500 · 기사 경계 1000 · 클로징 앞 1000 · 마지막 0 (ms) |
| `config.py` / presets | `tts.pause_ms: {after_opening, within_article, between_articles, before_closing}` · `tts.voices: {ANNOUNCER: …}` · ICL `ref_texts` 키 `ANNOUNCER` |
| `tts/qwen.py` | 화자 키만 (`ANNOUNCER`) |
| `tools/render_single_anchor.py` | 그대로 둔다 (자체 script.json 용). `render_from_p5.py` 는 새 plan 으로 동작 |

테스트 — `tests/test_tts_plan.py` (다시 씀)
`test_one_clip_per_paragraph` · `test_multi_sentence_paragraph_stays_one_clip` · `test_transition_is_read_with_the_first_paragraph` ·
`test_opening_and_closing_are_their_own_clips` · `test_pause_depends_on_the_boundary[after_opening, within_article, between_articles, before_closing]` ·
`test_last_clip_has_no_trailing_silence` · `test_pause_is_configurable` · `test_clip_layout_matches_the_vou_demo` ·
경고 5건 유지 (`leftover_*`, `normalized_text_produces_no_warnings`, `missing_voice_is_warned`) · `test_duration_includes_pauses` · `test_plan_does_not_import_audio_libraries`

`test_clip_layout_matches_the_vou_demo` 는 `tests/fixtures/vou_demo_layout.json` (데모의 클립 id·kind·기사·쉼만, **본문 없음**)과 비교한다.
데모 `script.json` 은 레포 밖(`episodes/`, 추적 안 됨)이고 실명이 들어 있어 그대로 가져오지 않는다.

`tests/test_tts_render.py`: 화자 문자열만 `ANNOUNCER` 로. 15건 유지.

---

## 7단계 이후 (이번 계획 범위 밖)

실기사 VOU 3건 + 대학주보 5건 실호출은 aurora 에서 (메모의 실행 절차). 그 전에 `legacy/dialogue/README.md` 의
"main 에서 빠진 것" 목록을 2단계 실제 diff 로 맞춘다.
