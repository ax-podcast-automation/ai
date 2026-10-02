"""P1a — 문장 중요도.

체크포인트(477MB)·transformers·토크나이저가 없는 환경이 흔하다. 그래서 여기서
확인하는 것은 모델 품질이 아니라 **없을 때 무슨 일이 일어나는가**다.

  - 멈추지 않고 건너뛰는가 (사실성 검증은 그대로 돌아야 한다)
  - 건너뛴 사실이 리포트에 남는가 (조용한 품질 저하가 가장 나쁘다)
  - required: true 면 실제로 멈추는가 (발표용 측정)
  - 점수와 문장이 어긋나면 붙이지 않고 멈추는가
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ax_podcast.config import Config, SalienceConfig
from ax_podcast.contracts import Article, SourceUnit
from ax_podcast.salience import apply_salience, chunked
from ax_podcast.stages.p0_ingest import ingest, parse
from ax_podcast.stages.p1_facts import score_salience

FIXTURES = Path(__file__).parent / "fixtures" / "articles"


def article_of(stem: str = "vou_01_교육교부금") -> Article:
    parsed = parse((FIXTURES / f"{stem}.txt").read_text(encoding="utf-8"))
    art, _ = ingest(
        parsed,
        article_ref="A01",
        source_id="S01",
        order=1,
        broadcast_date=date(2026, 9, 29),
    )
    return art


class FakeScorer:
    """체크포인트 없이 배선만 확인한다. 점수는 문장 순서의 역순으로 둔다."""

    max_sentences = 128

    def __init__(self, scores: list[float] | None = None, raises: Exception | None = None) -> None:
        self._scores = scores
        self._raises = raises
        self.device = "cpu"
        self.seen: list[str] = []

    def score(self, sentences: list[str]) -> list[float]:
        if self._raises:
            raise self._raises
        self.seen = list(sentences)
        if self._scores is not None:
            return self._scores
        n = len(sentences)
        return [round((n - i) / n, 4) for i in range(n)]


# ── 돌았을 때 ─────────────────────────────────────────────────────────


def test_scores_land_on_the_right_units():
    article = article_of()
    scorer = FakeScorer()

    scored, report = score_salience(article, scorer=scorer)

    assert report.available
    assert report.scored == len(article.units)
    assert scorer.seen == [u.text for u in article.units], "문장 순서가 바뀌면 점수가 어긋난다"
    assert [u.unit_id for u in scored.units] == [u.unit_id for u in article.units]
    assert scored.units[0].salience == 1.0
    assert all(u.salience is not None for u in scored.units)


def test_no_sentence_is_dropped():
    """걸러내면 그 문장의 사실은 카드가 없어 영원히 사라진다."""
    article = article_of()
    scored, _ = score_salience(article, scorer=FakeScorer())
    assert len(scored.units) == len(article.units)


def test_input_article_is_not_mutated():
    """단계 재실행이 설계의 심장이다. 입력을 고치면 재실행 결과가 달라진다."""
    article = article_of()
    score_salience(article, scorer=FakeScorer())
    assert all(u.salience is None for u in article.units)


# ── 없을 때 — 건너뛰고 남긴다 ────────────────────────────────────────


def test_missing_checkpoint_path_is_skipped_not_fatal():
    article = article_of()
    scored, report = score_salience(article, SalienceConfig())

    assert not report.available
    assert "체크포인트 경로" in report.skipped_reason
    assert all(u.salience is None for u in scored.units)


def test_checkpoint_file_not_found_says_the_path(tmp_path: Path):
    missing = tmp_path / "salience.pt"
    _, report = score_salience(article_of(), SalienceConfig(checkpoint=missing))
    assert str(missing) in report.skipped_reason


def test_missing_dependency_is_skipped():
    """transformers 미설치. 설치 환경 문제이고 기사 내용과 무관하다."""
    _, report = score_salience(
        article_of(), scorer=FakeScorer(raises=ImportError("No module named 'transformers'"))
    )
    assert not report.available
    assert "transformers" in report.skipped_reason


def test_tokenizer_download_failure_is_skipped():
    _, report = score_salience(
        article_of(), scorer=FakeScorer(raises=OSError("klue/bert-base 를 받을 수 없습니다"))
    )
    assert not report.available
    assert "채점 실패" in report.skipped_reason


def test_required_true_stops_the_run():
    """발표용 측정에서는 조용한 품질 저하를 허용하지 않는다."""
    with pytest.raises(RuntimeError, match="P1a"):
        score_salience(article_of(), SalienceConfig(required=True))


def test_article_without_units_is_reported():
    empty = Article(article_ref="A09", source_id="S01", order=1, title="제목", body="")
    _, report = score_salience(empty, scorer=FakeScorer())
    assert "문장이 없습니다" in report.skipped_reason


# ── 점수 붙이기 ───────────────────────────────────────────────────────


def test_mismatched_score_count_is_refused():
    """조용히 잘라 붙이면 P2가 엉뚱한 문장을 고른다."""
    article = article_of()
    with pytest.raises(ValueError, match="점수"):
        apply_salience(article, [0.5])


def test_apply_salience_preserves_order_and_text():
    article = article_of()
    scores = [i / 100 for i in range(len(article.units))]
    scored = apply_salience(article, scores)
    assert [u.text for u in scored.units] == [u.text for u in article.units]
    assert [u.salience for u in scored.units] == scores


@pytest.mark.parametrize(
    ("count", "size", "expected"),
    [(5, 128, 1), (128, 128, 1), (129, 128, 2), (300, 128, 3)],
)
def test_chunking_respects_the_position_embedding_limit(count: int, size: int, expected: int):
    """position_embedding 이 128개뿐이다. 넘으면 나눠 넣어야 한다."""
    assert len(chunked([f"문장{i}" for i in range(count)], size)) == expected


def test_chunking_keeps_every_sentence():
    sentences = [f"문장{i}" for i in range(300)]
    assert [s for c in chunked(sentences, 128) for s in c] == sentences


# ── config ────────────────────────────────────────────────────────────


def test_checkpoint_comes_from_env_too(monkeypatch, tmp_path: Path):
    """경로는 기기마다 다르고 레포에 적을 값이 아니다."""
    monkeypatch.setenv("AX_SALIENCE_CHECKPOINT", str(tmp_path / "ckpt.pt"))
    assert Config.load().salience.checkpoint == tmp_path / "ckpt.pt"


def test_default_config_has_no_checkpoint():
    """기본값이 경로를 가리키면 없는 기기에서 매번 실패 리포트가 뜬다."""
    salience = Config.load().salience
    assert salience.checkpoint is None
    assert salience.encoder == "klue/bert-base"
    assert not salience.required
