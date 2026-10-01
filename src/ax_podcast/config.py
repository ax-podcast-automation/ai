"""설정 로딩."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# 패키지 안에 둔다. 레포가 갈린 뒤 서비스는 이 패키지를 pip로 받아 쓰므로
# 레포 루트 상대 경로로 두면 설치본에서 설정을 못 찾는다. 운영 override는 AX_CONFIG.
DEFAULT_CONFIG = Path(__file__).resolve().parent / "presets" / "default.yaml"


@dataclass
class LengthConfig:
    target_seconds: tuple[int, int] = (420, 600)
    min_pairs: int = 2
    max_pairs: int = 4
    facts_per_pair: float = 2.0


@dataclass
class RetryConfig:
    j1_rewrite: int = 3
    j2_bridge: int = 3
    abstain_resample: int = 3


@dataclass
class GateConfig:
    intro_strict: bool = False
    asymmetric_resample: bool = False


@dataclass
class Config:
    program_name: str = "둥실둥실"
    runs_dir: Path = Path("runs")
    models: dict[str, Any] = field(default_factory=dict)
    length: LengthConfig = field(default_factory=LengthConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    gates: GateConfig = field(default_factory=GateConfig)
    tts: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str | None = None) -> Config:
        p = Path(path or os.getenv("AX_CONFIG") or DEFAULT_CONFIG)
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        length = raw.get("length", {})
        return cls(
            program_name=raw.get("program_name", "둥실둥실"),
            runs_dir=Path(raw.get("runs_dir", "runs")),
            models=raw.get("models", {}),
            length=LengthConfig(
                target_seconds=tuple(length.get("target_seconds", (420, 600))),  # type: ignore[arg-type]
                min_pairs=length.get("min_pairs", 2),
                max_pairs=length.get("max_pairs", 4),
                facts_per_pair=length.get("facts_per_pair", 2.0),
            ),
            retry=RetryConfig(**raw.get("retry", {})),
            gates=GateConfig(**raw.get("gates", {})),
            tts=raw.get("tts", {}),
        )
