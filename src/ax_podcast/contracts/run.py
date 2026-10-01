"""실행 메타데이터.

캘리브레이션에서 "이 사람 라벨이 어느 실행, 어느 프롬프트 버전의 출력에 붙었는가"를
답할 수 있어야 한다. 그게 안 되면 측정한 숫자를 나중에 못 쓴다.
j1_factuality.md 11장 참고.
"""

from __future__ import annotations

import secrets
from datetime import datetime, timezone

from pydantic import BaseModel, Field


def new_run_id(now: datetime | None = None) -> str:
    """r_20260929T1240_3f9a — 시간순 정렬이 되면서 충돌하지 않는다."""
    now = now or datetime.now(timezone.utc).astimezone()
    return f"r_{now:%Y%m%dT%H%M}_{secrets.token_hex(2)}"


class StageVersions(BaseModel):
    """어떤 모델·프롬프트로 돌렸는가. 프롬프트는 파일 해시로 박는다."""

    p1_model: str | None = None
    p2_model: str | None = None
    p3_model: str | None = None
    p4b_model: str | None = None
    j1_model: str | None = None
    j2_model: str | None = None
    prompt_hashes: dict[str, str] = Field(default_factory=dict)
    code_version: str | None = None


class RunMeta(BaseModel):
    run_id: str = Field(default_factory=new_run_id)
    episode_id: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    stage_versions: StageVersions = Field(default_factory=StageVersions)
    notes: str | None = None
