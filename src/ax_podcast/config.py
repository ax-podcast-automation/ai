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
class SalienceConfig:
    """P1a 체크포인트. 477MB라 git에 없고 경로가 환경마다 다르다.

    `required: False` 면 없을 때 건너뛰고 리포트에 남긴다 — 사실성 검증은 그대로
    돌아야 한다. 발표용 측정에서는 True로 두어 조용한 품질 저하를 막는다.
    """

    checkpoint: Path | None = None
    encoder: str = "klue/bert-base"
    max_token_length: int = 128
    max_sentences: int = 128
    device: str | None = None
    required: bool = False


@dataclass
class Config:
    program_name: str = "둥실둥실"
    runs_dir: Path = Path("runs")
    models: dict[str, Any] = field(default_factory=dict)
    length: LengthConfig = field(default_factory=LengthConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    gates: GateConfig = field(default_factory=GateConfig)
    salience: SalienceConfig = field(default_factory=SalienceConfig)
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
            salience=_salience_config(raw.get("salience", {})),
            tts=raw.get("tts", {}),
        )


def _salience_config(raw: dict[str, Any]) -> SalienceConfig:
    """체크포인트 경로는 환경변수로도 받는다 — 기기마다 다르고 레포에 적을 값이 아니다."""
    raw = dict(raw)
    # pop을 먼저 한다. `or` 뒤에 두면 환경변수가 있을 때 단축평가로 키가 남아
    # 중복 인자가 된다.
    from_file = raw.pop("checkpoint", None)
    checkpoint = os.getenv("AX_SALIENCE_CHECKPOINT") or from_file
    return SalienceConfig(
        checkpoint=Path(os.path.expanduser(checkpoint)) if checkpoint else None, **raw
    )
