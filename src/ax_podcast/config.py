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
    """방송국 요구 2~3분, 기사 2~4건 (설계안 §2-5)."""

    target_seconds: tuple[int, int] = (150, 210)
    min_paragraphs: int = 1
    max_paragraphs: int = 3
    facts_per_paragraph: float = 2.0


@dataclass
class RetryConfig:
    #: L1 — 지적된 문단만 다시 쓰는 횟수 (설계안 §3-1).
    paragraph_fix: int = 2
    abstain_resample: int = 3


@dataclass
class GateConfig:
    intro_strict: bool = False
    asymmetric_resample: bool = False


@dataclass
class SelectionConfig:
    """P2a 선택. 실기사 4건이 전부 예산보다 길어 압축이 기본 상황이다.

    `similarity` 기본값이 `lexical` 인 것은 의도다. P2a는 설계상 결정론적 코드
    필터이고, 임베딩 모델을 기본으로 깔면 체크포인트 없는 환경에서 P2까지 멈춘다.
    """

    #: 꼭지당 화자 수. 5분 꼭지에 12명 풀네임 소개는 불가능하다.
    max_speakers: int = 3
    #: 1.0이면 중요도만, 0이면 다양성만 본다.
    mmr_lambda: float = 0.6
    similarity: str = "lexical"
    embedding_model: str = "jhgan/ko-sroberta-multitask"
    #: P2c recall 기준값. 1.0이면 고른 카드가 전부 실려야 한다.
    coverage_threshold: float = 1.0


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
    selection: SelectionConfig = field(default_factory=SelectionConfig)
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
                target_seconds=tuple(length.get("target_seconds", (150, 210))),  # type: ignore[arg-type]
                min_paragraphs=length.get("min_paragraphs", 1),
                max_paragraphs=length.get("max_paragraphs", 3),
                facts_per_paragraph=length.get("facts_per_paragraph", 2.0),
            ),
            retry=RetryConfig(**raw.get("retry", {})),
            gates=GateConfig(**raw.get("gates", {})),
            selection=SelectionConfig(**raw.get("selection", {})),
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
