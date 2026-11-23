# TTS 품질 개선 — 진행 기록

작성 2026-10-30 · 대상 `ax-podcast-automation/ai` · 브랜치 `feat/tts-quality`
선행 문서: [tts-handoff.md](tts-handoff.md). 이 문서의 `§` 번호는 전부 핸드오프 기준이다.

핸드오프는 "무엇을, 왜" 였다. 이 문서는 그 뒤에 **실제로 돌려서 나온 숫자**, 그 숫자를 보고
내린 판단, 그리고 **틀렸던 것**을 남긴다. 다시 돌리거나 발표 자료를 만들 때 이 문서만 보고
재현할 수 있게 쓴다.

---

## 0. 한눈에

| 축 (§0) | 결과 | 근거 |
|---|---|---|
| 잡음이 들림 | **해결** | 런 A 청취 — 배경음 사라짐. 원인은 참조 음성으로 확정 |
| 높낮이 이상 | 같은 조치 — 별도 판정 없음 | |
| 음색 합성티 | 1.7B 적용. **A(음색만)는 "너무 AI 같다"**, B(ICL)가 낫다 | 청취 |
| 음량 출렁임 | 클립 간 정렬은 됨. **최종 -21.7 / -22.1 LUFS — 목표 -19 미달** | §7-4 |
| 호흡·끊김 | 기자 문장 끝 쉼만 실험(D3). 코드 반영 전 | §8 |

**현재 후보 설정**: 앵커·기자 모두 ICL(`x_vector_only_mode: false`) + **기자만 후처리**
(템포 0.95 → 문장 끝 쉼 700 ms, "네." 뒤 350 ms). 사용자가 D3 로 들어보고 고른 조합이다.
앵커는 B 그대로 들었고 지적은 없었다 — 따로 평가한 것은 아니다.

---

## 1. 진행 순서

| # | 한 일 | 산출물 |
|---|---|---|
| 1 | 핸드오프 §1 패치 적용 | 커밋 `717dcc8` |
| 2 | 입력을 고정하는 TTS 전용 드라이버·sbatch | `3c34e39` |
| 3 | 새 에피소드(대학주보 5건)로 파이프라인 1회 실행 | `r_20261030T0124_a01e` — 2/5건만 생존 |
| 4 | 드롭된 3건을 수기 보정해 5건 대본 동결 | `r_20261030_manual5` |
| 5 | aurora 에서 A/B 실행 | job 117419 / 117420 |
| 6 | 청취 → 기자 속도 분석 → 변형 C·D1·D2·D3 | 사용자 선택 **D3** |

---

## 2. 패치 적용 (`717dcc8`)

### 2-1. 적용 전 확인 — 참조 wav 가 맞는 파일인가

받은 `REF_anchor.wav` / `REF_reporter1.wav` 를 §2 스펙과 부록 스크립트로 재측정했다.

| | 스펙 | 길이 | p1 | **p5** | min | §2 기대 p5 |
|---|---|---|---|---|---|---|
| anchor | 48 kHz 모노 `pcm_s16le` | 18.14 s | -75.2 | **-70.3 dB** | -78.7 | -70.3 |
| reporter | 48 kHz 모노 `pcm_s16le` | 17.97 s | -79.2 | **-73.8 dB** | -88.4 | -73.8 |

소수점까지 일치 → 같은 출처·같은 구간. `refs/anchor.wav`, `refs/reporter.wav` 로 배치했다
(`voices_root` 기본값이 `Path.cwd()` 라 `ai/` 기준으로 풀린다). **레포에는 넣지 않는다** (§13).

`Desktop/audio/*.webm` 3개는 자르기 전 유튜브 원본(Opus, **스테레오**)이고 쓰지 않았다.

### 2-2. 테스트 — 580 이 아니라 583

- 패치 전: **564 passed**, 0 failed
- 패치 후: 583 수집 → `pyloudnorm` 미설치로 loudness 테스트 7건 실패 → 설치 후 **583 passed**

핸드오프의 "580 passed + 실패 3건(`google.genai` 미설치)" 은 합계 583 이다. 이 머신에는
`google.genai` 가 있어 3건이 통과하므로 기대값이 583 이다. 패치가 더한 테스트는 19건
(loudness 13 + p5 회귀 6)이고 564 + 19 = 583 으로 맞는다.

`pip install -e '.[tts]'` 는 torch·qwen-tts 까지 수 GB 라, 게이트에 필요한 `pyloudnorm` 만
설치했다. 이 랩톱은 GPU 가 없다 (`torch 2.14.0+cpu`).

### 2-3. 브랜치 베이스

`feat/tts-quality` 는 `feat/pipeline-p1-to-tts`(`2a9016b`) 위에 있다. 작업 당시 로컬 main 은
그 브랜치보다 6커밋 뒤였고, 패치가 건드리는 `pipeline.py` 가 그 사이 102줄 달라졌다 — main 위로
rebase 하면 패치가 의존하는 코드가 없다. **rebase 하지 않기로 했다.**

나중에 확인해 보니 원격 main 에는 파이프라인 브랜치가 이미 PR #2(`231e9d2`)로 머지돼 있었다.
로컬 main 이 오래된 것이었다. 그래서 TTS PR 은 main 으로 보내도 TTS 커밋만 들어가고 충돌이 없다.

커밋할 때 `git add -A` 를 쓰지 않았다. `axsmoke/`(10-02 스모크 run 산출물 103개)가
untracked 로 있어 TTS 커밋에 섞이기 때문이다. 경로를 명시해 담았다.

---

## 3. 입력 고정 — 왜, 어떻게 (`3c34e39`)

### 3-1. manifest 를 다시 돌리면 안 된다

`run_episode` 에는 **재개 경로가 없다.** `--run-id` 는 run 디렉터리 이름만 물려받고, 스테이지
캐싱이 없어 매번 P1~P5 를 Gemini 로 다시 돌린다. 같은 기사를 넣어도 LLM 비결정성 때문에
대본이 달라지고, 그 상태로 A/B 를 하면 **음성이 바뀐 건지 텍스트가 바뀐 건지 구분할 수 없다.**

대신 §8 이 말한 경로가 실제로 성립한다: `p5/episode_normalized.json` 하나를 동결하면 대본이
바이트 단위로 같아지고 남는 변수는 TTS 설정뿐이다. 참조 run(`r_20261003T0011_22c2`)으로
재현을 검증했다 — **21회 · 2,031자 · 307.6 s · 21클립 · warnings 없음**, `meta.json` 과 일치.

### 3-2. `tools/render_from_p5.py`

`EpisodeScript.model_validate_json → build_plan → render` 를 잇는다.

- voices / ref_texts / cloner 는 config 에서 (`voices_from_config`, `cloner_from_config`)
- `target_lufs` / `peak_ceiling_db` 를 config 에서 읽어 **render 에 명시적으로 넘긴다.**
  `pipeline.py` 의 `with_audio` 블록을 우회하므로, 빠뜨리면 render 기본값으로 조용히 돈다
- `--x-vector-only true|false` 로 A/B 토글 (config 를 고치면 어느 설정으로 돈 run 인지 남지 않는다)
- `--run-id` 로 출력 분리, 결과를 `runs/{run_id}/ab_record.json` 에도 남긴다
- 합성이 건너뛰어지면 exit 1 (sbatch 로그를 안 읽고 성공으로 오해하지 않게)

### 3-3. `tools/ab_render.sbatch`

```bash
sbatch tools/ab_render.sbatch <true|false> <출력 run_id> <대본 run_id>
```

- **입력 md5 를 로그에 찍는다** — A/B 가 같은 대본인지 기계적으로 확인
- `nvidia-smi` 1초 샘플링 → VRAM 피크를 로그와 `ab_record.json` 양쪽에 기록
- `inspect.signature(Qwen3TTSModel.generate_voice_clone)` 출력 (§6-D)
- `qwen_tts` / `pyloudnorm` 이 없으면 GPU 노드에서 설치
- 입력 파일이 없으면 GPU 를 잡기 전에 종료
- `HF_HOME=/data/$USER/hf` 명시 (`/home` 은 저장 금지 구역)

---

## 4. 새 에피소드 — E20261030_khu5

### 4-1. 입력

경희대 대학주보 기사 5건 (`sources/s01~s05.txt`, `manifest.json` — **레포에 넣지 않는다**, §13).
방송일 2026-10-30, 발행일은 전부 2026-10-26 (**추정값**). P0 결과 총 **155 units** — 사용자가
검증한 155문장과 일치.

| ref | 제목 | units |
|---|---|---|
| A01 | 전국대학노조 방해금지가처분 | 37 |
| A02 | 2026 총장과의 대화 | 21 |
| A03 | 경영회계계열 통합 선발 | 44 |
| A04 | 대학가 원룸 관리비 | 31 |
| A05 | 중앙도서관 3층 보존서고 | 22 |

### 4-2. 실행 전 막힌 것

- `GEMINI_API_KEY` 미설정. 레포는 `.env` 를 읽지 않는다(dotenv 없음) — **환경변수만 된다.**
  사용자가 PowerShell 세션에만 올려서 직접 실행했다
- `default.yaml` 의 `gemini-2.5-pro` 가 **404** ("no longer available to new users")
- `default.yaml` 은 j1/j2 가 Anthropic 이라 키가 하나 더 필요하다 — 생성자·심판을 **벤더까지**
  분리하려는 설계라 건드리지 않았다
- 참조 run 은 전부 gemini 였다 → `gemini_only.yaml` 계열. 그런데 이 프리셋도
  ① 모델이 `2.5-flash` 로 낡았고 ② **`tts:` 블록이 패치 이전 상태**(0.6B, legacy mp3)였다.
  그대로 두면 이 프리셋으로 TTS 를 돌릴 때 조용히 옛 설정으로 되돌아간다

`gemini_only.yaml` 만 고쳤다 (`a0fe21b`). 모델은 참조 run 이 실제로 쓴 조합, tts 블록은
`default.yaml` 과 동일하게.

```
p1/p2b/p3 = gemini-3.1-pro-preview    j1 = gemini-3.8-flash
p4b/p5b   = gemini-3.8-flash          j2 = gemini-3.1-pro-preview
```

`DISTINCT_PAIRS = (p3, j1), (p4b, j2)` 둘 다 만족.

### 4-3. 결과 — `r_20261030T0124_a01e` (약 13분)

**5건 중 2건(A01, A05)만 생존.** 계획: 13회 · 1,215자 · 184.1 s(3분 4초) · warnings 없음.

| 기사 | 시도1 | 시도2 | 시도3 |
|---|---|---|---|
| A02 | `FORBIDDEN_RELATIVE_DATE` (T003 `이날`) | `EMPTY_TEXT` (T003) | `EMPTY_TEXT` (T003) |
| A03 | **P3 통과** → J1 이 T004 지적 | `EMPTY_TEXT` (T003) | `EMPTY_TEXT` (T003) |
| A04 | `FORBIDDEN_RELATIVE_DATE` (T002 `현재`) | `EMPTY_TEXT` (T003) | `EMPTY_TEXT` (T003) |

**재작성 경로의 버그다.** 재작성에 들어간 5번의 시도가 5번 다 `FOLLOWUP_Q`(T003)의
`"text": ""` 로 돌아왔다. A03 은 J1 이 **T004** 를 지적했는데 재작성이 **T003** 을 비웠다
(43자 → 0자). `rewrite()` 는 꼭지 전체를 다시 만들며 "지적받지 않은 문장은 유지하라" 고
요구하는데 모델이 지키지 않는다. J1 판정 자체("자동 배정 제도의 취지·효과에 대한 인과적
해석은 팩트카드에 없다")는 정확했다.

`EMPTY_TEXT` 게이트는 **풀면 안 된다** — 빈 턴이 통과하면 TTS 가 읽을 것이 없다.
고칠 대상은 재작성이다 (§11).

### 4-4. 날짜 — `relativize()` 가 호출되지 않는다

A01 의 원문 "지난 14일" 이 대본에서 **"이천이십육년 시월 십사일"** 로 나왔다. P1 은 발행일
기준으로 2026-10-14 로 정규화했는데(추정 발행일이 제대로 먹었다) 방송 표현으로 돌아오지 않았다.

`text/dates.py` 의 `relativize()` 는 docstring·doctest 에서만 참조되고 **실제 호출이 0건**이다.
같은 모듈의 `format_broadcast_date()` 는 `p4_merge.py:69` 에서 오프닝용으로 쓰인다. 그래서
`FORBIDDEN_RELATIVE_DATE` 게이트가 상대 표현을 막고 → P3 가 절대 날짜로 쓰고 → 그걸 방송
표현으로 바꿔줄 단계가 비어 있다. 설계 문서("대본에 나갈 상대 표현은 이 함수가 만든다")의
마지막 단계가 연결돼 있지 않다.

### 4-5. P5a 실전 확인

- 오프닝 "이천이십육년 **시월** 삼십일 금요일" — §3-② 월 이름 수정이 실제 기사에서 동작
- `PC` → 피씨, `3층` → 삼 층, `100석` → 백 석. `parts` 원문은 보존되고 `text` 만 변환(설계대로)
- 방송사명(JTBC/MBC/KBS)은 이번 기사에 없어 실전 확인 못 함

---

## 5. 수기 보정 대본 — `r_20261030_manual5`

### 5-1. 결정

사용자 결정: 파이프라인 수정(재작성 버그 + 날짜) 전에, 드롭된 3건을 손으로 보정해 5건으로
A/B 를 먼저 돌린다. **새로 쓰지 않고 1차 시도 출력에서 게이트가 지적한 지점만 고쳤다.**

| 턴 | 사유 | 수정 |
|---|---|---|
| A02.T003 | `FORBIDDEN_RELATIVE_DATE` | "그렇다면 **이날** 행사는…" → `이날` 삭제 |
| A04.T002 | `FORBIDDEN_RELATIVE_DATE` | "**현재** 서울캠 후문 근처에서…" → `현재` 삭제 |
| A03.T004 | J1 VIOLATION | 마지막 문장 "…배정해 주기 **때문에** …혼란을 줄이고 안정적으로 기초를 다질 수 있습니다" → "즉 신입생은 네 개 반 가운데 한 반에 속하게 되고, 그 반에 배정된 2과목을 해당 학기에 이수하게 됩니다" (F03·F04 재진술) |

추가로 손댄 것:
- A02~A04 의 recap/bridge (원래 P4b 담당, 드롭돼 생성되지 않음)
- A05 recap 교체 — 기존 recap 이 A01(임금교섭)을 받는 문장이라 앞에 A04 가 오면 맞지 않음
- A02 bridge 를 "이번에는 총장과의 대화를 살펴봅니다" 로 줄임 (헤드라인이 바로 행사명을 반복)
- A03.T004 "A부터 D까지" → **"에이부터 디까지"** — `plan.warnings` 가 `영문 남음 — A, D` 로
  잡았다. P5a 단위·약어 치환은 낱자 반 이름을 모른다

### 5-2. 출처 표기

손으로 쓰거나 고친 part 는 `origin: "human"`, `verified_by: "human"`. 스키마(`contracts/common.py`)가
이 값을 이미 갖고 있어 거짓 없이 기록된다. 변환기는 `tools/build_manual_episode.py`
(`a7f5e78`) — 지정한 치환이 일어나지 않으면 즉시 멈춘다.

**A02·A03·A04 본문과 모든 recap/bridge 는 J1·J2 를 거치지 않았다. 발표의 검증 수치에 쓰지 말 것.**

### 5-3. 결과

5건 · 25턴 · 계획 25회 · 2,699자 · 406.7 s · **warnings 없음** · md5 `876fe4e7796dd48eb8a0e1571fa9c2ab`

### 5-4. ⚠ 결함 — 첫 기사 앞 "네, 그럼 첫 번째 소식입니다." 누락

`p4_merge.py:438` 은 첫 꼭지(LEAD_Q) 텍스트 앞에 `LEAD_FIRST` 를 **접두 문자열**로 붙인다
(parts 에 없다). 변환기가 모든 꼭지의 머리 턴을 `compose_bridge_text()` 로 다시 조합하면서
A01 의 이 접두가 사라졌다. 지금 음성(A·B·C·D1~D3 전부)은 "바로 시작하겠습니다." 다음에
곧바로 "우리학교가…" 로 넘어간다.

A/B 비교에는 영향이 없다(양쪽 동일). 고치면 앵커 클립 1개(`003_anchor`)만 다시 만들면 된다.
입력 md5 가 바뀌므로 `manual5` 를 덮어쓰지 말고 새 run id 로 만든다 (§11).

---

## 6. aurora 실행

### 6-1. 실측 환경 (가정했던 것과 다름)

| | 처음 가정 | 실제 |
|---|---|---|
| 레포 | `/data/jwook2480/ax-podcast-automation/ai` | **`/data/jwook2480/ai`** |
| conda | `anaconda3` | **`/data/jwook2480/miniconda3`** |
| 환경 | `axtts` (새로 만듦) | **`ax`** — `qwen_tts` 기설치, torch `2.5.1+cu121` |
| HF 캐시 | — | `/data/jwook2480/hf` (0.6B 만 있었음, `HF_HOME` 미설정) |

`show-assoc`: account `ugrad`, qos `qos_jwook2480_2026_2` (동시 8잡 · 제출 16 · GPU 8 · MaxWall 6일 ·
high_perf GPU 0). 파티션 `debug_ugrad`(4시간 상한) / `batch_ugrad`(무제한), 노드 aurora-g[1-8]
RTX 3090 24 GB. sbatch 는 `batch_ugrad`, `-w` 는 지정하지 않는다.

`ax` 환경에 `pyloudnorm` 이 없었다 — sbatch 가 설치했다(0.2.0, 로컬과 같은 버전).

### 6-2. 전송 — git pull 이 안 된다

- aurora 레포의 remote 가 HTTPS 이고 **credential helper·GitHub SSH 키가 없다.** 비대화형 ssh 에서
  `git fetch` 가 `could not read Username` 으로 실패 → **git bundle** 로 우회
- `runs/` 는 `.gitignore:223` → 동결 입력은 git 으로 안 넘어간다 → 파일만 scp
- `.sbatch` 를 Windows 에서 scp 하면 안 된다. 로컬 `core.autocrlf=true` 라 체크아웃본이 CRLF 가
  되고 리눅스 bash 가 `\r` 로 죽는다. git(번들 포함)으로 넘기면 LF 로 저장된 blob 이 넘어간다

```powershell
# 로컬 (ai/ 에서)
git bundle create ..\ab.bundle 2004029..feat/tts-quality   # aurora HEAD 가 2004029 였다
scp ..\ab.bundle aurora:/data/jwook2480/
scp runs\r_20261030_manual5\p5\episode_normalized.json aurora:/data/jwook2480/
```

```bash
# aurora
cd /data/jwook2480/ai
git fetch /data/jwook2480/ab.bundle feat/tts-quality:feat/tts-quality && git checkout feat/tts-quality
mkdir -p runs/r_20261030_manual5/p5 && mv /data/jwook2480/episode_normalized.json runs/r_20261030_manual5/p5/
md5sum runs/r_20261030_manual5/p5/episode_normalized.json      # 876fe4e7…
mkdir -p logs
sbatch tools/ab_render.sbatch true  r_ab_A_xvec r_20261030_manual5
sbatch tools/ab_render.sbatch false r_ab_B_icl  r_20261030_manual5
```

PowerShell 에서 `ssh aurora '...'` 로 보낼 때는 **작은따옴표**를 쓴다. 큰따옴표면 PowerShell 이
`$USER` 등을 먼저 치환한다.

위 명령은 첫 A/B 때 기준이다. 그 뒤 브랜치 이력을 다시 썼으므로(§13) aurora 를 갱신할 때는
순서가 다르다. aurora 의 현재 브랜치는 `refs/` 를 추적하던 옛 이력이라, 새 이력으로 넘어가면
git 이 `refs/` 를 **지운다.** 먼저 옮겨 두고 되돌린다.

```bash
# 로컬: git bundle create ..\ab.bundle 2a9016b..feat/tts-quality  → scp
cd /data/jwook2480/ai
cp -r refs /data/jwook2480/refs_keep
git checkout --detach
git fetch /data/jwook2480/ab.bundle +feat/tts-quality:feat/tts-quality
git checkout feat/tts-quality
cp -rn /data/jwook2480/refs_keep/. refs/
md5sum refs/*.wav      # 로컬 ../private_assets/refs 와 같아야 한다
```

### 6-3. Seraph 규정

튜토리얼 5-1: master node 에서 **AI 에이전트 · 파이썬 실행 · 재귀 탐색(`find`/`rg`/`grep -R`) 금지**,
위반 시 1학기 정지. Claude 는 단발 ssh 로 **읽기 전용 조회**(`show-assoc`, `sinfo`, `ls`, `squeue`,
로그 `tail`)만 했다. 무거운 작업은 전부 sbatch 로 GPU 노드에서 돈다.

---

## 7. A/B 결과

### 7-1. 입력 동일성 ✓

양쪽 로그 모두 `입력 md5 : 876fe4e7796dd48eb8a0e1571fa9c2ab`. 계획값(25회 · 2,699자 · 406.7 s ·
25클립 · warnings 없음)과 생성 클립 수(25)도 일치. 두 job 은 동시에 돌았고 aurora-g8 의
서로 다른 GPU(23:00.0 / 24:00.0)를 잡았다.

### 7-2. 측정값

| | A — job 117419 | B — job 117420 |
|---|---|---|
| `x_vector_only_mode` | true (음색만) | false (ICL) |
| Slurm 경과 | 13:59 | 13:25 |
| TTS 벽시계 | 716.1 s | 691.6 s |
| **VRAM 피크** | **11,462 MiB** | **10,546 MiB** |
| 실제 길이 | 361.7 s (6:02) | 338.7 s (5:39) |
| 최종 음량 | -19.0 → **-21.7 LUFS** | -19.0 → **-22.1 LUFS** |
| episode.mp3 | 2,552,064 B | 2,472,648 B |

- **ICL 을 켜도 느려지지 않는다.** 6분 분량에 약 12분, 실시간의 약 2배
- **VRAM 11.5 GB → 24 GB 카드에 2개.** §6-B Best-of-N 병렬도는 카드당 2 로 잡으면 된다
  (QoS 동시 8잡이 실제 상한)
- 계획 길이(406.7 s)는 추정치이고 실제는 A·B 모두 더 짧다

### 7-3. §6-D — `generate_voice_clone()` 시그니처

```
(self, text, language=None, ref_audio=None, ref_text=None,
 x_vector_only_mode=False, voice_clone_prompt=None,
 non_streaming_mode=False, **kwargs) -> Tuple[List[ndarray], int]
```

- **temperature · top_p 가 명시적 파라미터로 없다.** `**kwargs` 만 열려 있다 — 내부 generate 로
  넘어가는지는 패키지 소스를 봐야 결론 난다 (미확인)
- 패키지 기본값은 `x_vector_only_mode=False`(ICL) 인데 우리 `QwenVoiceCloner` 기본값은 `True` 였다

경고 두 개는 무해하다: `flash-attn is not installed`(느려질 뿐, A/B 동일), `sox: not found`
(`qwen_tts` import 시 찾는 것. 우리 경로는 soundfile/soxr).

### 7-4. 음량 — 목표 -19 LUFS 를 못 맞췄다

`LoudnessReport.summary()` 의 `X → Y` 는 **정규화 전 측정값 → 최종값**이다. 클립 맞추기까지는
정확히 -19.0 에 들어왔고, `finalize()` 의 피크 제한에서 2.7~3.1 dB 가 빠졌다. 피크가 -1 dBFS 를
넘으면 **신호 전체에 같은 배율**을 곱해 내리므로 평균 음량도 같이 내려간다. 코드는 이를
숨기지 않고 보고값에 반영한다(`loudness.py:227`). 음성은 순간 피크가 평균보다 훨씬 높아 이
충돌이 구조적으로 생긴다. 방송 체인은 피크만 누르는 리미터를 쓴다.

A/B 비교에는 영향 없다(같은 방식, 차이 0.4 dB). **"-19 LUFS 기준을 지켰다" 고는 말할 수 없다.**

### 7-5. 청취 (사용자 판정)

- **A: 배경음이 사라져 깔끔하다** → §6-A "1번만으로 잡음이 사라져야 정상" 가설 성립.
  "잡음이 들린다" 의 원인은 구 참조 음성(노이즈 플로어 -35.7 dB)이었다
- **A 기자: 속도는 좋은데 말투·목소리가 너무 AI 같다**
- **B 기자: 말투·목소리는 좋은데 빠르다**

---

## 8. 기자 속도 — 분석과 조정

### 8-1. 빠르게 들리는 이유는 쉼이다

| (자/초 중앙값) | A 전체 | B 전체 | 차이 | A 말소리만 | B 말소리만 | 차이 |
|---|---|---|---|---|---|---|
| 앵커 | 6.07 | 6.47 | +6.6 % | 7.43 | 7.67 | +3.3 % |
| **기자** | 6.25 | 6.89 | **+10.2 %** | 7.92 | 8.16 | **+3.0 %** |

기자의 **말 자체는 3 %만 빨라졌다.** 나머지는 쉼이다 — A 기자 클립에는 0.6 s 이상 쉼이
12번, B 에는 0번. B 도 문장 끝에서 쉬긴 하지만 **0.3~0.5 s** 로 짧고, A 는 **0.6~0.9 s** 다.

**참조 음성 탓은 아니다.** 기자 참조 원본은 7.10 자/초(말소리만)로 A·B 보다 느리고, 18 s 중
약 4 s 가 쉼이다. B 는 그 쉼을 따라가지 않았다.

### 8-2. 변형 — 받아둔 클립으로 GPU 없이 조립

클립은 하나씩 독립 합성되므로(서로를 조건으로 보지 않는다) 섞거나 후처리해도 실제 그 설정으로
돌린 것과 같다. 조립·음량은 `render()` 와 같은 순서(클립 맞춤 → 화자 전환 자리 묵음 → 에피소드
정규화)로 했다.

| 파일 | 방법 | 기자 자/초 | 길이 | 최종 LUFS |
|---|---|---|---|---|
| C | 앵커 B + 기자 A | 6.25 | 5:50.5 | -20.0 |
| D1 | B + 기자 문장 끝 쉼 0.7 s | 6.22 | 5:48.2 | -20.1 |
| D2 | B + 기자 템포 0.95 | 6.55 | 5:48.3 | -20.0 |
| **D3** | **B + 기자 템포 0.95 → 문장 끝 0.7 s, "네." 0.35 s** | **6.23** | **5:55.9** | -20.0 |

사용자: D2 의 말 빠르기가 좋다 → 쉼을 더한 D3 로. **속도 조절은 ffmpeg 로 한다**(§8-4).

### 8-3. D3 알고리즘 (재구현용)

기자 클립에만 적용한다.

1. **템포** — `ffmpeg -filter:a atempo=0.95` (피치 유지). **반드시 먼저** 한다. 쉼을 먼저 넣으면
   넣은 무음까지 늘어나 0.70 s 가 0.74 s 가 된다
2. **쉼 후보** — 20 ms 프레임 RMS 가 -40 dB 아래로 5프레임(0.1 s) 이상 이어지는 구간
3. **문장 경계 위치 추정** — 텍스트를 `[.?!]` 뒤 공백에서 나누고, 경계까지의 글자 수(공백 제외)
   비율을 **발화 구간**(첫/마지막 -40 dB 초과 프레임 사이)에 대응시킨다
4. 추정 위치 ±0.9 s 안의 쉼 후보 중 **가장 긴 것**을 고르고, 그 중앙에 무음을 넣어 목표 길이로 늘린다
   - 문장 끝 **700 ms**
   - 그 문장이 `네.` / `예.` 뿐이면 **350 ms** (0.7 s 면 대답하다 멈춘 것처럼 들린다)
   - 이미 목표보다 길면 건드리지 않는다

이번 에피소드: 문장 끝 24곳 + "네." 4곳, 못 찾은 곳 0.

주의:
- 경계 위치는 **글자 수 비율 근사**다. 문장 중간에 삽입될 수 있고, 확인은 청취로만 했다
- B 클립에는 쉼표·받침 때문에 생기는 짧은 쉼도 많다(문장 경계 28곳에 후보 83곳). **아무 쉼이나
  늘리면 안 되고** 경계 근처 하나만 늘린다
- "문장마다 묵음을 따로 넣는" 방식(클립을 문장 단위로 쪼개 합성)은 쓰지 않는다 — `qwen.py`·
  `plan.py` 주석에 실측으로 "쪼개면 억양이 끊기고, 문장마다 묵음을 넣으면 더 끊긴다" 가 있다.
  D3 는 한 번에 합성한 클립 **안의 기존 쉼을 늘리는** 것이라 다르다

실험 스크립트: `ab_results/experiments/pacing_variants.py`, `d3.py` (레포 밖, 커밋 안 됨).

### 8-4. ffmpeg 의존

§4 의 기존 방침은 "ffmpeg 의존을 피한다" 였다. 템포는 ffmpeg `atempo` 로 만들었고, **사용자가
ffmpeg 사용으로 정했다** — 들은 D3 와 같은 소리가 보장된다. aurora `/usr/bin/ffmpeg`, 로컬
모두 있다. 코드에 넣을 때는 ffmpeg 가 없으면 템포를 건너뛰고 **리포트에 남긴다**(조용한 실패
금지). 쉼 넣기는 numpy 만 쓴다.

---

## 9. 측정 방법 (재현용)

| 무엇 | 방법 |
|---|---|
| 참조 노이즈 플로어 | 부록 스크립트 — 20 ms 프레임 RMS 의 p1/p5/min. p5 < -60 dB 면 깨끗 |
| 말 속도 (전체) | 공백 제외 글자 수 / 클립 길이 |
| 말 속도 (말소리만) | 공백 제외 글자 수 / (-45 dB 초과 20 ms 프레임 수 × 0.02) |
| 클립 안 긴 쉼 | 20 ms RMS < -60 dB 가 0.6 s 이상 |
| 에피소드 무음 | `ffmpeg -af silencedetect=noise=-60dB:d=0.6` |
| 음량 보고 읽기 | `summary()` 의 `X → Y` = 정규화 전 측정 → 최종(피크 제한 반영) |

numpy 는 user site-packages 에 있어 `python -I` 로는 import 되지 않는다. 받은 파일이 있는
디렉터리에서 파이썬을 돌리지 말고, 스크래치 디렉터리에서 절대 경로로 넘긴다.

---

## 10. 틀렸던 것

- **ICL 이 참조의 속도를 따라간다는 설명** — 틀렸다. 기자 참조는 A·B 보다 느리고 쉼이 많은데
  B 는 따라가지 않았다(§8-1)
- **FakeCloner 드라이런의 음량 수치** — `np.full` 로 DC 신호를 내보내 K-weighting 에 깎인 값이라
  의미 없다. 드라이런은 배선만 검증한다. 음량 수치는 loudness 테스트 13건이 담당한다
- **로컬 드라이런이 실제 모델 다운로드를 시작했다** — `soundfile`/`soxr` 가 이미 깔려 있어 의존성
  체크를 통과했다. 중단했고 로컬 HF 캐시에 1.7B `.incomplete` 511 MB 가 남아 있다(그대로 둠)
- **수기 대본에서 `LEAD_FIRST` 누락** (§5-4)
- **aurora 경로·환경 가정** (§6-1) — 조회 전에 sbatch 기본값으로 박았던 값이 전부 틀렸다
- **모델 목록 확인 one-liner** — `genai.Client()` 를 임시 객체로 써서 페이지네이션 중
  "client has been closed" 로 죽었다. 변수에 담아야 한다
- **"580 passed" 기준** — 다른 환경의 숫자였다. 이 머신은 583 (§2-2)
- (지시) main 위로 rebase — main 이 6커밋 뒤처진 것을 모르고 내린 지시였다. 조건 검사에서 멈췄다

---

## 11. 남은 작업

우선순위 순.

1. **D3 후처리를 코드에 넣는다** — 기자만, 설정으로 조절(템포 0.95 / 문장 끝 700 ms / "네." 350 ms),
   ffmpeg 사용, 없으면 건너뛰고 리포트에 기록, 테스트 포함. 이번 에피소드는 GPU 재실행 없이
   기존 B 클립에 적용할 수 있다
2. **`LEAD_FIRST` 누락 수정** — `build_manual_episode.py` 에서 첫 꼭지 앞에 붙이고 새 run id 로
   동결, aurora 에서 `003_anchor` 한 클립만 재합성
3. **P5a 과목 수사 버그** — `4과목` → "사과목", `2과목` → "이과목" 으로 읽는다. "네 과목 / 두 과목"
   이어야 한다(고유어 수사 + 단위). §3-② 월 이름 버그와 같은 계열
4. **`relativize()` 연결** (§4-4) — 연결되면 `FORBIDDEN_RELATIVE_DATE` 1차 실패도 줄어든다
5. **P3 재작성 `EMPTY_TEXT`** (§4-3) — 재작성이 빈 턴을 돌려주면 코드가 직전 문장을 유지한다.
   게이트는 그대로. 2·4·5 를 고친 뒤 파이프라인을 다시 돌리면 5건이 **검증을 통과한 상태로**
   나올 가능성이 높고, 그러면 수기 대본(verified_by=human)을 버린다
6. **음량 리미터** (§7-4) — 전체 배율 대신 피크만 누르는 방식으로 -19 LUFS 달성
7. **§6-D `**kwargs` 추적** — temperature 가 내부 generate 로 가는지
8. **Best-of-N + ASR selector** (§6-B) — VRAM 기준 카드당 2. 선택은 Whisper, 평가는 다른 ASR.
   **ASR 단독 선택은 안 된다** — VOU 데모에서 의심 구간이 전부 오탐이었다. 설계 수정안은 §14-4
9. **블라인드 선호도 A/B** (§6-E) — n=5~8
10. **호흡** (§6-C) — 턴 경계 종류별 무음(`docs/reference/` 실측 먼저), 클립 경계 수 ms 페이드
11. 앵커에도 쉼·속도 처리가 필요한지 평가 (B 앵커 +6.6 %)

대본에 남은 것 (TTS 와 무관, A·B 동일): "이천이십육 총장과의 대화" 가 2번 꼭지에 세 번 반복,
따옴표가 사라진 인용("모르겠어요라고")이 인용으로 들리지 않을 수 있음.

---

## 12. 색인

### 커밋 (`feat/tts-quality`, 푸시됨 — main 은 건드리지 않음)

| 커밋 | 내용 |
|---|---|
| `717dcc8` | feat(tts): 1.7B 모델, 음량 정규화, P5a 약어·월 버그 수정, ICL 참조 |
| `3c34e39` | tools: p5 출력에서 TTS만 재생성하는 드라이버와 A/B sbatch |
| `a0fe21b` | fix(preset): gemini_only 의 죽은 모델 ID 를 갈고 tts 블록을 default.yaml 과 맞춘다 |
| `2c2f968` | chore(sbatch): aurora 실측값 반영 |
| `a7f5e78` | tools: 수기 보정 5건 대본을 P5 산출물로 변환 (+ `draft_E20261030_khu5_5articles.md`) |
| `9c295ef` | docs: 이 문서 |

이력을 다시 썼다(§13). 처음 푸시했던 해시(`82e254a` … `84af258`)는 더 이상 브랜치에 없고,
`refs/`·`sources/`·`manifest.json` 만 추가하던 `b47f30e` 는 통째로 빠졌다. 이 노트북에는 옛 이력이
로컬 브랜치 `backup/tts-quality-before-rewrite` 로 남아 있다(푸시하지 않음).

`draft_E20261030_khu5_5articles.md` 는 `a7f5e78` 시점 초안이라 이후 수정(A02 bridge 축약,
"에이부터 디까지")이 빠져 있다. 실제 대본은 `runs/r_20261030_manual5/p5/episode_normalized.json`.

### run

| run id | 무엇 | 위치 |
|---|---|---|
| `r_20261003T0011_22c2` | "전" — 0.6B · 구 참조 · 음량 미보정. 21클립 · 5분 8초 | 로컬 `ax-podcast-clone/` (`episode.mp3`) |
| `r_20261030T0124_a01e` | 새 에피소드 파이프라인 1회 (2/5 생존) | 로컬 `ai/runs/` |
| `r_20261030_manual5` | **동결 입력** — 수기 보정 5건 · md5 `876fe4e7…` | 로컬 `ai/runs/`, aurora `/data/jwook2480/ai/runs/` |
| `r_ab_A_xvec` | 런 A (job 117419) | aurora `/data/jwook2480/ai/runs/` |
| `r_ab_B_icl` | 런 B (job 117420) | aurora `/data/jwook2480/ai/runs/` |

`runs/` 는 gitignore 라 위 run 은 레포에 없다.

### 로컬 결과 — `ai/ab_results/` (커밋 안 됨)

| 파일 | 내용 |
|---|---|
| `A.mp3` · `B.mp3` | 런 A / B |
| `C_앵커B_기자A.mp3`, `D1_…`, `D2_…`, **`D3_B_템포95_문장쉼.mp3`** | 변형 (§8-2) |
| `A.json` · `B.json` | `ab_record.json` |
| `A.out` · `B.out` | Slurm 전체 로그 (§6-D 출력 포함) |
| `clips_A/` · `clips_B/` | 클립 25개씩 |
| `timeline.json` | 클립별 시작·길이·자/초·내부 쉼 |
| `D3_script.json` | D3 의 턴별 텍스트 |
| `experiments/` | 변형 생성 스크립트 |

---

## 13. 레포에 넣지 않는 자료

공개 레포라 다음은 커밋하지 않는다. 전부 `.gitignore` 에 있다.

| 경로 | 무엇 | 왜 | 어디에 있나 |
|---|---|---|---|
| `refs/` | 참조 음성 wav 2개 | 실존 방송사 앵커·기자 목소리 (§2 출처) | 로컬 `ai/refs/`, 백업 `ax-podcast-clone/private_assets/refs/`, aurora `/data/jwook2480/ai/refs/` |
| `sources/`, `manifest.json` | 대학주보 기사 원문 5건, 그 입력 정의 | 외부 기사 원문 | 로컬 `ai/`, 백업 `private_assets/`, 원본 `Downloads/episode_sources.zip` |
| `ab_results/` | A/B·변형 음성, 클립 | 위 목소리로 만든 결과물 | 로컬만 |

새로 clone 하면:
- `refs/` 를 넣기 전까지 `test_voices_root_is_separate_from_the_manifest_root` 가 **실패한다.**
  설정한 음성이 실제로 있는지 검사하는 테스트라 의도된 동작이다 (핸드오프 §1)
- wav 는 레포 밖 경로로 받는다. 받은 뒤 §2-1 표의 길이·노이즈 플로어와 맞는지 확인한다

이력: 처음에는 커밋해서 `feat/tts-quality` 로 푸시했다. 공개 전 판단으로 브랜치 이력을 다시 써서
뺐다 — `git filter-branch --prune-empty --index-filter 'git rm -r --cached --ignore-unmatch refs sources manifest.json'`,
범위 `feat/tts-quality ^origin/main`. 원격에는 강제 푸시로 반영한다.

### 아직 레포에 남아 있는 관련 자료 (이번에 손대지 않음, 판단 필요)

- `legacy/tts/anchor_sample.mp3`, `legacy/tts/reporter2_sample.mp3` — 기존 참조 샘플. **main 에 이미 있다.** 출처 확인 필요
- `default.yaml`·`gemini_only.yaml` 의 `ref_texts`, `docs/tts-handoff.md` §2 — 참조 음성의 전사와 출처(유튜브 ID, 방송사·인물명)
- `draft_E20261030_khu5_5articles.md` 와 `tools/build_manual_episode.py` 의 일부 문자열 — 기사에서 나온 대본·인용

---

## 14. VOU 데모 — 후보(take) 선택과 자동 선택기 설계 메모 (2026-11-24)

방송국(VOU) 공유용 데모. 아나운서 1인 · 기사 3건 · 문단 단위 클립 8개 × 후보 2개.
작업 지시는 레포 밖 `ax-podcast-clone/HANDOFF_VOU_DEMO.md`. 대본(`episodes/vou_demo_3articles/`)은
기사 발췌라 커밋하지 않았다.

### 14-1. 실행

| 항목 | 값 |
|---|---|
| 코드 | `tools/render_single_anchor.py`, `tools/single_anchor.sbatch` — 커밋 `cd20bfb` (`feat/vou-single-anchor`, origin/main 에서 분기, 푸시 안 함) |
| 전송 | aurora 의 `ai/`·`hf/` 를 사용자가 정리한 상태였다 → 전체 bundle(`vou.bundle`) 을 `git clone`. 참조·대본은 scp, md5 대조 |
| 잡 | 125842 · aurora-g5 · 17분 18초 (합성 847 s, 첫 클립 193 s 는 모델 로드 포함, 이후 클립당 21~54 s) |
| 모델 | 1.7B Base, ICL. HF 캐시를 새로 받았는데 10 s 만에 끝났다 |
| 결과 | `runs/r_vou_demo3_v1/` — 전부 take1 조립 198.8 s, −22.1 LUFS (§7-4 와 같은 리미터 문제) |
| 납품본 | 조립 wav 에 `ffmpeg loudnorm` 2-pass (I −16 · TP −1.5 · LRA 11) → −16.5 LUFS · −1.9 dBTP. 입력 피크가 이미 −1.0 이라 dynamic 모드로 처리됐다. 24 kHz mp3 는 160 kbps 가 상한 |

### 14-2. take1 과 take2 는 무엇이 다른가

입력은 같다 — 같은 `tts_text`, 같은 참조, 같은 설정. Qwen3-TTS 는 자기회귀로 토큰을 샘플링하고
드라이버는 시드를 고정하지 않으므로(`qwen.py` 의 `generate_voice_clone` 에 모델 기본값) 매번 다르게
나온다. 차이는 억양·강세, 속도·쉼(같은 클립 길이 차 0.3~1.9 s), 그리고 가끔 생기는 누락·반복·어미
변경이다. 번호는 생성 순서일 뿐 우열이 없다. 이번 16개에서는 누락·반복이 하나도 없었다(청취 확인).

**현재 파이프라인(`render()`)은 클립마다 한 번만 생성하고 고르지 않는다.** 후보 생성·선택은 이
데모 드라이버에만 있다.

### 14-3. 측정 — ASR 대조와 속도·F0

- **ASR**: sherpa-onnx `zipformer-korean-2024-06-24` (fp32, `modified_beam_search`), 16 kHz 모노.
  글자 CER 은 한글만 남겨 계산. ASR 이 숫자·영문(`55년`, `DX`)으로 내보내므로 **ASR 출력에도 대본과
  같은 `reading_rules` + P5a 를 적용**한 값(`p5a`)을 기준으로 썼다. 기준선 — 실제 아나운서 녹음(참조
  19.4 s)도 CER 5.6 %(숫자 제거) / 2.8 %(p5a)
- **속도·F0**: librosa — 앞뒤 무음 제거 후 한글 글자 수 / 길이, `pyin` 유성 F0 중앙값(120~450 Hz).
  참조 녹음 5.71 자/s · 240 Hz
- 스크립트·결과는 `runs/r_vou_demo3_v1/asr/` (`transcribe.py`, `compare.py`, `locate.py`, `prosody.py`,
  `report.md`, `prosody.json`) — 커밋 안 함

| 클립 | CER p5a t1 / t2 | 속도 (참조 대비) t1 / t2 | F0 (반음) t1 / t2 | CER 최저 | 지표 후보 | 최종 |
|---|---|---|---|---|---|---|
| 01_opening | 7.5 / 8.8 % | +10.8 / +3.6 % | −0.7 / −1.3 | 1 | 2 | **1** (청취 후 되돌림) |
| 02_a1_lead | 5.1 / 6.7 | +2.4 / +7.0 | −0.9 / −1.1 | 1 | 1 | 1 |
| 03_a1_detail | 2.4 / 1.6 | −2.4 / +2.4 | −0.4 / 0.0 | 2 | 1 (박빙) | 1 |
| 04_a2_lead | 10.0 / 10.0 | +1.9 / +6.2 | −1.8 / −2.1 | 동률 | 1 | 1 |
| 05_a2_detail | 8.7 / 8.0 | −1.7 / −3.4 | −0.9 / −1.2 | 2 | 1 | 1 |
| 06_a3_lead | 5.3 / 7.0 | +1.2 / +6.7 | **−2.7 / −2.4** | 1 | 1 | 1 |
| 07_a3_detail | 7.9 / 6.1 | 0.0 / +3.9 | −1.2 / −1.7 | 2 | 1 | 1 |
| 08_closing | 6.9 / 5.6 | +7.5 / +9.9 | −0.5 / −1.1 | 2 | 1 | 1 |

지표 후보 규칙: 속도 편차가 작은 쪽, 비슷하면 F0 가 참조에 가까운 쪽. 06 은 두 take 모두 참조보다
약 2.5 반음 낮다 — take 로는 못 고치는 클립 단위 드리프트.

### 14-4. 결과와 해석

- **ASR 이 "한 take 에만" 있다고 짚은 의심 구간 15곳은 청취해 보니 전부 오탐**이었다(TTS 는 원고대로
  읽음). ASR 습관: 의↔에, 재↔제, 내↔네, 부↔보, 고유명사(서비스명·방송국명·인명)
- take 간 CER 차는 최대 1.6 %p — ASR 잡음(기준선 2.8 %)보다 작아 **선택 근거가 못 된다**.
  CER 최저 take 와 최종 선택의 일치는 3/7 (동률 1 제외)
- 지표 후보와 최종 선택은 7/8 일치. **단, 독립 판정이 아니다** — 사용자는 오프닝만 들어 보고
  바꿨고 나머지 7개는 지표 후보를 그대로 받았다. 지표의 타당성은 아직 검증되지 않았다

### 14-5. 자동 선택기 설계 수정안 (§11-8)

| 단계 | 기준 | 역할 |
|---|---|---|
| ① 걸러내기 | ASR 대조. 후보 간 **공통 차이는 무시**, 한 후보에만 있는 3자 이상 누락·반복만. ASR 출력에도 P5a 적용 | 치명적 후보 탈락 |
| ② 고르기 | 남은 후보 중 참조 대비 속도·F0 편차가 작은 쪽. 가능하면 화자 유사도(참조와 음색 임베딩 거리) 추가 | 자연스러움·일관성 |
| ③ 재생성 | 전부 ①에서 탈락하면 같은 설정으로 후보 추가 | 사람 개입 없이 복구 |

②는 검증 전이다. 자동화하기 전에 **지표 선택과 사람의 독립 블라인드 선택이 얼마나 일치하는지**를
몇 편 더 모은다 — 사람이 먼저 고르고, 지표는 그 뒤에 공개한다. 이번 표가 첫 데이터지만 위
이유로 일치율 계산에는 01 하나만 독립 판정으로 쓸 수 있다.
