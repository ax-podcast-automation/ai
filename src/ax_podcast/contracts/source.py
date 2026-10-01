"""P0 — 자료 수집·정규화 출력.

업로드된 PDF 한 건이 기사 여러 건을 담을 수 있다 (교내 매거진).
그래서 `Source`(사용자가 올린 파일)와 `Article`(기사 한 건)을 나눈다.
파이프라인의 모든 네임스페이스는 `Article.article_ref`에서 갈라진다.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, Field, field_validator

ARTICLE_REF = re.compile(r"^A\d{2,}$")
UNIT_ID = re.compile(r"^A\d{2,}\.U\d{3,}$")


class Source(BaseModel):
    """사용자가 업로드한 자료 한 건. UI의 '추가된 자료' 한 줄에 대응한다."""

    source_id: str = Field(description="S01, S02 …")
    kind: str = Field(description="pdf | url | text")
    order: int = Field(description="사용자가 순서 설정 화면에서 지정한 순서, 1부터")
    filename: str | None = None
    uri: str | None = None
    storage_key: str | None = Field(default=None, description="원본 파일의 저장 위치")


class SourceUnit(BaseModel):
    """기사를 쪼갠 최소 단위(문장).

    팩트카드가 이 id를 가리키고, 검토 화면이 '이 문장의 근거'를 보여줄 때
    되짚어 올라가는 종점이다.
    """

    unit_id: str = Field(description="A01.U003")
    text: str
    order: int
    salience: float | None = Field(
        default=None,
        description="P1a(BERT)가 매긴 문장 중요도 0~1. "
        "P2 선택의 점수 입력이다. P1b 앞에 두어 문장을 걸러내지 않는다 — "
        "걸러낸 문장의 사실은 카드가 없어 대본에 쓸 수 없게 되고, "
        "P2c 커버리지 검증도 없어진 카드는 모른다",
    )

    @field_validator("unit_id")
    @classmethod
    def _check_unit_id(cls, v: str) -> str:
        if not UNIT_ID.match(v):
            raise ValueError(f"unit_id 형식이 아님: {v!r} (예: A01.U003)")
        return v



class Article(BaseModel):
    """기사 한 건. P1 이후 모든 단계가 이 단위로 병렬 처리된다."""

    article_ref: str = Field(description="A01, A03 … 에피소드 안에서만 유일")
    source_id: str = Field(description="어느 업로드 자료에서 나왔는가")
    order: int
    title: str
    body: str
    published_at: date | None = Field(
        default=None,
        description="상대 날짜 표현(`지난 22일`)을 코드가 계산하려면 필수. "
        "없으면 방송일 기준으로만 계산하고 리포트에 남긴다.",
    )
    units: list[SourceUnit] = Field(default_factory=list)

    @field_validator("article_ref")
    @classmethod
    def _check_ref(cls, v: str) -> str:
        if not ARTICLE_REF.match(v):
            raise ValueError(f"article_ref 형식이 아님: {v!r} (예: A01)")
        return v


class Manifest(BaseModel):
    """에피소드 한 편의 입력 명세. 웹 UI의 1~2번 화면이 이걸 만든다."""

    episode_id: str
    broadcast_date: date = Field(description="오프닝 문구와 상대 날짜 계산의 기준점")
    program_name: str = "둥실둥실"
    sources: list[Source] = Field(default_factory=list)
