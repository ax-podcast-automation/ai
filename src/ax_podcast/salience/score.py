"""P1a — 문장 중요도 채점.

점수를 매기기만 하고 문장을 버리지 않는다. 걸러내면 그 문장의 사실은 카드가 없어
대본에 쓸 수 없고(닫힌 세계), P2c 커버리지 검증도 없어진 카드는 모른다.
누락이 조용히 발생하고 아무도 관측하지 못한다. salience는 P2 선택의 점수일 뿐이다.

없어도 파이프라인은 돌아야 한다
------------------------------
체크포인트는 477MB라 git에 없고, transformers 와 klue/bert-base 토크나이저가
필요하다. 세 조건 중 하나라도 없는 환경이 흔하다 — CI, 새 개발기, 방송국 서버.

그럴 때 **멈추지 않고 건너뛰고 리포트에 남긴다.** salience가 없으면 P2 선택이
원문 순서 폴백으로 내려가 품질이 떨어지지만, 사실성 검증은 그대로 돈다.
사실성이 이 파이프라인의 본체이므로 그쪽을 살린다. 다만 `required: true` 로
두면 실패시킬 수 있다 — 발표용 측정에서는 그렇게 둔다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..contracts import Article

#: 학습 때 쓴 토큰 길이. 바꾸면 점수 분포가 달라진다.
MAX_TOKEN_LENGTH = 128

#: position_embedding 이 128개뿐이다. 넘으면 나눠 넣어야 한다.
MAX_SENTENCES = 128


@dataclass
class SalienceReport:
    """채점 결과. 돌았는지 안 돌았는지를 숨기지 않는다."""

    article_ref: str
    scored: int = 0
    skipped_reason: str | None = None
    #: 문장이 128개를 넘어 나눠 넣은 경우. 문장 간 어텐션 범위가 쪼개진다.
    chunks: int = 1
    device: str | None = None

    @property
    def available(self) -> bool:
        """False면 P2가 원문 순서 폴백으로 내려간다."""
        return self.skipped_reason is None


class SalienceScorer:
    """체크포인트를 들고 있는 채점기. 기사마다 새로 만들지 않는다 — 로딩이 비싸다."""

    def __init__(
        self,
        checkpoint: Path | str,
        *,
        encoder: str = "klue/bert-base",
        max_token_length: int = MAX_TOKEN_LENGTH,
        max_sentences: int = MAX_SENTENCES,
        device: str | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.encoder = encoder
        self.max_token_length = max_token_length
        self.max_sentences = max_sentences
        self._device_hint = device
        self._model = None
        self._tokenizer = None
        self._device = None

    @property
    def device(self) -> str | None:
        return str(self._device) if self._device is not None else None

    def _load(self) -> None:
        """모델·토크나이저·체크포인트를 올린다. 첫 호출에서만 돈다."""
        if self._model is not None:
            return

        import torch
        from transformers import AutoTokenizer

        from .model import SalienceModel

        if self._device_hint:
            device = torch.device(self._device_hint)
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        tokenizer = AutoTokenizer.from_pretrained(self.encoder)
        model = SalienceModel(encoder_name=self.encoder)
        # 체크포인트에 encoder 가중치까지 들어 있다. from_pretrained 로 받은 값은 덮인다.
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()

        self._tokenizer, self._model, self._device = tokenizer, model, device

    def score(self, sentences: list[str]) -> list[float]:
        """문장별 0~1 점수. 입력 순서를 그대로 유지한다."""
        if not sentences:
            return []
        self._load()

        scores: list[float] = []
        for chunk in chunked(sentences, self.max_sentences):
            scores.extend(self._score_chunk(chunk))
        return scores

    def _score_chunk(self, sentences: list[str]) -> list[float]:
        import torch

        encoded = self._tokenizer(
            sentences,
            padding="max_length",
            truncation=True,
            max_length=self.max_token_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].unsqueeze(0).to(self._device)
        attention_mask = encoded["attention_mask"].unsqueeze(0).to(self._device)
        sentence_mask = torch.ones(1, len(sentences), dtype=torch.float, device=self._device)

        with torch.no_grad():
            logits = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                sentence_mask=sentence_mask,
            )
            probs = torch.sigmoid(logits)[0].cpu()

        return [round(float(p), 4) for p in probs]


def chunked(items: list[str], size: int) -> list[list[str]]:
    """문장 128개 제한을 넘을 때 나눈다. 나누면 문장 간 어텐션이 그 안에서만 돈다."""
    if size <= 0:
        raise ValueError("size는 1 이상이어야 합니다")
    return [items[i : i + size] for i in range(0, len(items), size)]


def apply_salience(article: Article, scores: list[float]) -> Article:
    """점수를 units에 붙인 새 Article을 돌려준다.

    문장 수와 점수 수가 어긋나면 어느 문장의 점수인지 알 수 없다. 조용히 잘라
    붙이면 P2가 엉뚱한 문장을 고르게 되므로 그 자리에서 멈춘다.
    """
    if len(scores) != len(article.units):
        raise ValueError(
            f"{article.article_ref}: 문장 {len(article.units)}개에 점수 {len(scores)}개. "
            "어긋난 점수를 붙이면 P2가 엉뚱한 문장을 고른다"
        )
    units = [u.model_copy(update={"salience": s}) for u, s in zip(article.units, scores)]
    return article.model_copy(update={"units": units})
