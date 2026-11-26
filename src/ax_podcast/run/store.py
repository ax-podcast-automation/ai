"""실행 아티팩트 저장소.

모든 단계 출력이 디스크에 남고 run_id로 주소가 잡힌다. 그래야

  - 단계 하나만 다시 돌릴 수 있고 (사람이 대본 고친 뒤 P5부터)
  - 9/4 결과와 before/after 비교가 되고 (j1_factuality.md 13장)
  - j1/*/attempt_*.json 을 모으면 그게 곧 캘리브레이션 라벨링 대상이 된다

디렉터리 구조
    runs/{run_id}/
      manifest.json
      p0/articles/{ref}.json
      p1/facts/{ref}.json
      p3/script/{ref}.json          p3/attempts/{ref}/{n}.json
      p3/checks/{ref}/{n}.json      p3/fallback/{ref}/{L2,L3}.json
      j1/{ref}/attempt_{n}.json
      p4/episode_merged.json
      p5/episode_normalized.json
      tts/{clip_id}.wav             tts/episode.mp3
      meta.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class ArtifactStore:
    """로컬 파일시스템 기반. 배포 때 S3로 바꿀 자리는 read/write 두 곳뿐이다."""

    def __init__(self, root: Path | str, run_id: str) -> None:
        self.root = Path(root) / run_id
        self.run_id = run_id

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def write_model(self, model: BaseModel, *parts: str) -> Path:
        p = self.path(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            model.model_dump_json(indent=2, exclude_none=False), encoding="utf-8"
        )
        return p

    def read_model(self, cls: type[T], *parts: str) -> T:
        p = self.path(*parts)
        return cls.model_validate_json(p.read_text(encoding="utf-8"))

    def write_json(self, data: object, *parts: str) -> Path:
        p = self.path(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def read_json(self, *parts: str) -> object:
        return json.loads(self.path(*parts).read_text(encoding="utf-8"))

    def exists(self, *parts: str) -> bool:
        return self.path(*parts).exists()

    # 단계별 관례 경로 — 문자열이 코드 여기저기 흩어지지 않게 한 곳에 모은다.

    def articles(self, ref: str) -> tuple[str, ...]:
        return ("p0", "articles", f"{ref}.json")

    def facts(self, ref: str) -> tuple[str, ...]:
        return ("p1", "facts", f"{ref}.json")

    def script(self, ref: str) -> tuple[str, ...]:
        return ("p3", "script", f"{ref}.json")

    def script_attempt(self, ref: str, n: int) -> tuple[str, ...]:
        return ("p3", "attempts", ref, f"{n}.json")

    def script_checks(self, ref: str, n: int) -> tuple[str, ...]:
        """P3 결정론 검사 결과. 드롭된 기사는 이것만이 사유를 말해준다."""
        return ("p3", "checks", ref, f"{n}.json")

    def j1_attempt(self, ref: str, n: int) -> tuple[str, ...]:
        return ("j1", ref, f"attempt_{n}.json")

    def merged(self) -> tuple[str, ...]:
        return ("p4", "episode_merged.json")

    def fallback(self, ref: str, level: str) -> tuple[str, ...]:
        """폴백 사다리 L2·L3 결과. 들어보다 "이 꼭지는 원문인가"를 바로 확인한다."""
        return ("p3", "fallback", ref, f"{level}.json")

    def normalized(self) -> tuple[str, ...]:
        return ("p5", "episode_normalized.json")

    def audio(self) -> tuple[str, ...]:
        return ("tts", "episode.mp3")
