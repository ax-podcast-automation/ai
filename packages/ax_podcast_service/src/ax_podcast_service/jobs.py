"""잡 실행.

파이프라인이 수 분 걸린다 (J1 재작성 최대 3회 x J2 재생성 최대 3회).
사용자를 기다리게 할 수 없으므로 비동기로 돌리고, 프론트가 폴링한다.

Celery/Redis를 쓰지 않는다. 방송국에 운영 인력이 없고, 이 규모에
인프라를 하나 더 얹을 이유가 없다. DB 테이블을 큐로 쓰고 스레드가 집어간다.
프로세스가 죽어도 잡이 DB에 남아 있어 부팅 때 복구할 수 있다.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone

from ax_podcast.config import Config
from ax_podcast.contracts import new_run_id

from . import models

log = logging.getLogger(__name__)

_POLL_SECONDS = 2.0
_stop = threading.Event()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def enqueue(episode_id: str, stage: str = "full") -> dict:
    jid = models._id("job")
    with models.conn() as c:
        c.execute(
            "INSERT INTO jobs (id, episode_id, stage, created_at, updated_at) VALUES (?,?,?,?,?)",
            (jid, episode_id, stage, _now(), _now()),
        )
    models.set_status(episode_id, "queued")
    return {"job_id": jid, "status": "queued"}


def _claim_one() -> dict | None:
    """queued 잡 하나를 running으로 바꿔 집어온다."""
    with models.conn() as c:
        row = c.execute(
            "SELECT * FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        if not row:
            return None
        c.execute(
            "UPDATE jobs SET status='running', updated_at=? WHERE id=? AND status='queued'",
            (_now(), row["id"]),
        )
        if c.total_changes == 0:
            return None
    return dict(row)


def _progress(job_id: str, stage: str) -> None:
    with models.conn() as c:
        c.execute(
            "UPDATE jobs SET progress=?, updated_at=? WHERE id=?",
            (stage, _now(), job_id),
        )


def _run(job: dict, config: Config) -> None:
    from ax_podcast.pipeline import run_episode  # 지연 import

    episode_id = job["episode_id"]
    run_id = new_run_id()
    models.set_status(episode_id, "running", run_id=run_id)
    try:
        _progress(job["id"], "ingesting")
        run_episode(...)  # type: ignore[arg-type]  # 파이프라인 미구현
    except NotImplementedError as e:
        _fail(job["id"], episode_id, f"미구현: {e}")
    except Exception as e:  # noqa: BLE001
        log.exception("잡 실패")
        _fail(job["id"], episode_id, str(e))
    else:
        with models.conn() as c:
            c.execute(
                "UPDATE jobs SET status='done', updated_at=? WHERE id=?",
                (_now(), job["id"]),
            )
        models.set_status(episode_id, "done", run_id=run_id)


def _fail(job_id: str, episode_id: str, error: str) -> None:
    with models.conn() as c:
        c.execute(
            "UPDATE jobs SET status='failed', error=?, updated_at=? WHERE id=?",
            (error, _now(), job_id),
        )
    models.set_status(episode_id, "failed")


def _loop(config: Config) -> None:
    while not _stop.is_set():
        job = _claim_one()
        if job is None:
            time.sleep(_POLL_SECONDS)
            continue
        _run(job, config)


def start_worker(config: Config) -> None:
    """부팅 시 고아 잡을 정리하고 워커 스레드를 띄운다."""
    with models.conn() as c:
        c.execute(
            "UPDATE jobs SET status='failed', error='서버 재시작으로 중단됨' "
            "WHERE status='running'"
        )
    t = threading.Thread(target=_loop, args=(config,), daemon=True, name="ax-worker")
    t.start()
    log.info("워커 시작")
