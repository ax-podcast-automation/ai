"""방송국이 쓸 웹 API.

의도적으로 얇다. 이 프로젝트의 본체는 파이프라인이고, 서비스는
방송국에서 잘 돌아가게만 해주면 된다. 그래서

  - DB는 SQLite 한 파일 (운영 인력이 없다)
  - 큐는 DB 테이블 + 백그라운드 스레드 (Redis/Celery를 얹지 않는다)
  - 파이프라인 산출물은 DB가 아니라 runs/ 디렉터리에 (스키마 마이그레이션 회피)

DB에는 잡 상태와 메타데이터만 넣는다.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ax_podcast.config import Config
from ax_podcast.text import budget

from . import jobs, models

app = FastAPI(title="둥실둥실", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

config = Config.load()


@app.on_event("startup")
def _startup() -> None:
    models.init_db()
    jobs.start_worker(config)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "version": app.version}


@app.post("/api/episodes")
def create_episode(title: str, broadcast_date: str) -> dict:
    return models.create_episode(title=title, broadcast_date=broadcast_date)


@app.get("/api/episodes")
def list_episodes(limit: int = 20) -> list[dict]:
    return models.list_episodes(limit)


@app.get("/api/episodes/{episode_id}")
def get_episode(episode_id: str) -> dict:
    ep = models.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "없는 에피소드")
    return ep


@app.post("/api/episodes/{episode_id}/sources")
def add_source(episode_id: str, kind: str, filename: str | None = None, uri: str | None = None) -> dict:
    """PDF 업로드 / URL 추가. 실제 파일 저장은 구현 시 multipart로 바꾼다."""
    return models.add_source(episode_id, kind=kind, filename=filename, uri=uri)


@app.patch("/api/episodes/{episode_id}/sources/order")
def reorder_sources(episode_id: str, order: list[str]) -> dict:
    """순서 설정 화면의 드래그 결과."""
    models.reorder_sources(episode_id, order)
    return {"ok": True}


@app.get("/api/episodes/{episode_id}/estimate")
def estimate(episode_id: str) -> dict:
    """예상 길이. 업로드 화면에서 '약 7분'을 보여주기 위한 것.

    P1 전이므로 팩트카드 수를 모른다. 자료 수로 범위만 낸다.
    """
    n = len(models.list_sources(episode_id))
    lo, hi = budget.estimate_before_p1(n)
    return {
        "sources": n,
        "seconds_min": round(lo),
        "seconds_max": round(hi),
        "label": f"약 {round(lo / 60)}~{round(hi / 60)}분",
    }


@app.post("/api/episodes/{episode_id}/generate", status_code=202)
def generate(episode_id: str) -> dict:
    """파이프라인 잡을 큐에 넣는다. 수 분 걸리므로 기다리게 하지 않는다."""
    return jobs.enqueue(episode_id)


@app.get("/api/episodes/{episode_id}/script")
def get_script(episode_id: str) -> dict:
    """대본 + 문장별 근거. 검토 화면이 쓴다."""
    ep = models.get_episode(episode_id)
    if not ep or not ep.get("run_id"):
        raise HTTPException(404, "아직 생성되지 않음")
    p = Path(config.runs_dir) / ep["run_id"] / "p4" / "episode_merged.json"
    if not p.exists():
        raise HTTPException(409, "대본이 아직 준비되지 않음")
    return {"run_id": ep["run_id"], "script": p.read_text(encoding="utf-8")}
