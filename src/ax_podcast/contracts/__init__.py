"""파이프라인 전 단계가 주고받는 계약.

여기가 스키마의 단일 출처다. JSON Schema가 필요하면 여기서 생성한다
(`python -m ax_podcast.cli schema`). 손으로 쓴 스키마 파일과 코드가
어긋나는 상황을 만들지 않는다.
"""

from .common import (
    BridgeRelation,
    FactType,
    Origin,
    Speaker,
    TurnRole,
    Verdict,
    VerifiedBy,
)
from .fact import FactCard, FactSet
from .judge import (
    ArticleVerdict,
    AttributionSubtype,
    JudgeAnswer,
    QuestionId,
    TurnVerdict,
    Violation,
)
from .run import RunMeta, StageVersions, new_run_id
from .script import BridgeParts, EpisodeScript, Part, Segment, Turn
from .source import Article, Manifest, Source, SourceUnit

__all__ = [
    "Article",
    "ArticleVerdict",
    "AttributionSubtype",
    "BridgeParts",
    "BridgeRelation",
    "EpisodeScript",
    "FactCard",
    "FactSet",
    "FactType",
    "JudgeAnswer",
    "Manifest",
    "Origin",
    "Part",
    "QuestionId",
    "RunMeta",
    "Segment",
    "Source",
    "SourceUnit",
    "Speaker",
    "StageVersions",
    "Turn",
    "TurnRole",
    "TurnVerdict",
    "Verdict",
    "VerifiedBy",
    "Violation",
    "new_run_id",
]
