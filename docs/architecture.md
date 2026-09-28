# 아키텍처

## 1. 경계 — 파이프라인은 웹을 모른다

```
packages/ax_podcast/          FastAPI·DB·HTTP를 import하지 않는다
packages/ax_podcast_service/  ax_podcast를 호출만 한다
apps/web/
```

캘리브레이션 숫자(Kappa·검출률·오탐률)는 웹 없이 수백 번 돌려야 나온다.
서버를 띄워야 실험이 되면 실험 속도가 죽고, 발표 숫자가 안 나온다.

```bash
python -m ax_podcast run --manifest manifest.json   # 서버 없이
```

부수 효과로 파이프라인 테스트에 DB가 필요 없어진다.

## 2. 계약이 단일 출처다

`contracts/`의 pydantic 모델이 정본이고, JSON Schema는 거기서 생성한다.
손으로 쓴 스키마 파일과 코드가 어긋나는 상황을 만들지 않는다.

```bash
ax-podcast schema --out schemas/    # → 프론트 타입 생성 소스
```

계약이 동결되면 파이프라인이 안 돌아도 프론트를 목업 데이터로 만들 수 있다.

## 3. origin / verified_by 가 검증 범위 전체를 정의한다

이 두 필드가 없으면 J2는 전부 검사해서 J1과 같은 문장에 다른 판정을 내리거나
(캘리브레이션 오염) 아무것도 검사하지 않는다.

| origin | verified_by | J1 | J2 |
|---|---|---|---|
| P3 | J1 | 판정 | 건너뜀 |
| P4b | null | 건너뜀 | **하드 게이트** |
| template | code | 건너뜀 | 건너뜀 |
| human | human | 건너뜀 | 건너뜀 |

**BRIDGE_Q에서는 이 두 필드가 턴이 아니라 part 단위로 붙는다.**
한 턴 안에서 recap은 J2가, headline은 J1이 본다.

## 4. 아티팩트 — 단계별 재실행이 설계의 심장

```
runs/{run_id}/
  manifest.json
  p0/articles/{ref}.json
  p1/facts/{ref}.json
  p3/script/{ref}.json      p3/attempts/{ref}/{n}.json
  j1/{ref}/attempt_{n}.json         ← 캘리브레이션 라벨링 대상
  p4/episode_merged.json    p4/bridges/{turn_uid}.json
  j2/gate.json  j2/report.json
  p5/episode_normalized.json
  tts/episode.mp3
  meta.json                          ← 모델 id · 프롬프트 해시 · 코드 버전
```

이 구조가 있어야

- 사람이 대본을 고친 뒤 P5부터 다시 돌릴 수 있고
- 9/4 결과와 before/after 비교가 되고
- **"이 사람 라벨이 어느 실행, 어느 프롬프트 버전의 출력에 붙었는가"** 를 답할 수 있다

마지막이 없으면 측정한 숫자를 나중에 못 쓴다.

`turn_uid`는 영구 불변이고 순서는 파생값이다. 재정렬하면 J2가 FAIL시킨 브릿지가
재생성 후 다른 ID를 갖게 되어 재시도 이력·사람 라벨·캘리브레이션 로그가 전부 어긋난다.
브릿지 ID를 기사쌍(`X.BR.A01-A03`)으로 키잉하므로, 순서가 바뀌면 ID가 자동으로 달라져
잘못된 캐시 재사용이 구조적으로 발생하지 않는다.

## 5. 모델 배치 — 생성자와 심판을 분리한다

```yaml
models:
  p3:  gemini:…          # 생성
  p4b: friendli:exaone…  # 생성
  j1:  bedrock:claude…   # 심판
  j2:  bedrock:claude…   # 심판
```

같으면 self-enhancement bias로 검출률이 "판정이 정확하다"가 아니라
"자기편을 들었다"를 재는 숫자가 된다. `StageProviders.assert_distinct()`가 부팅 때 확인한다.
모델 이름은 코드 어디에도 박히지 않는다.

## 6. 서비스 — 의도적으로 얇다

본체는 파이프라인이고, 서비스는 방송국에서 잘 돌아가게만 해주면 된다.

| | 선택 | 이유 |
|---|---|---|
| DB | SQLite 한 파일 | 운영 인력이 없다 |
| 큐 | jobs 테이블 + 스레드 | Redis/Celery를 얹을 규모가 아니다. 재시작 시 DB에서 복구 |
| 산출물 | DB 아님, `runs/` 파일 | 스키마가 자주 바뀐다. DB에 넣으면 마이그레이션이 계속 붙고 CLI가 깨진다 |
| 진행 표시 | 3~5초 폴링 | 잡이 분 단위다. SSE에 복잡도를 쓸 이유가 없다 |

DB에는 잡 상태와 메타데이터만 넣는다.

## 7. 길이 — 목표가 아니라 결과값

```
팩트카드 수 → 꼭지당 Q&A 쌍(2~4) → 꼭지 길이 → 에피소드 길이(예상)
```

목표 길이를 위에서 주면 팩트가 부족한 기사에서 LLM이 채우려고 지어낸다.
J1이 그걸 잡지만, 잡을수록 재작성 루프가 돌고 파이프라인이 멈춘다.

목표 창 7~10분은 **하드 게이트가 아니라 리포트 기준**이다.
창 밖이면 막지 않고 사용자에게 알린다 —
"자료가 담은 내용이 적어 예상보다 짧습니다."

제품 메시지도 이쪽이 정직하다. "AI가 5분 채워드립니다"가 아니라
**"자료가 담은 만큼만 말합니다"**. 방송국 고객에게는 후자가 설득력이 있다.
