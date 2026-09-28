"""단계 오케스트레이션.

각 단계는 서로를 직접 호출하지 않는다. 여기서만 순서를 안다.
그래야 단계 하나를 따로 다시 돌릴 수 있다.

    P0 → P1 → P2 → P3 → [코드검증] → J1 → P4a → P4b → P4c → J2 → P5 → TTS
                            ↑____재작성 최대 3회____|              게이트
"""

from __future__ import annotations

from .config import Config
from .contracts import EpisodeScript, Manifest
from .run.store import ArtifactStore


def run_episode(manifest: Manifest, config: Config, store: ArtifactStore) -> EpisodeScript:
    raise NotImplementedError("단계 스텁을 채운 뒤 연결한다")
