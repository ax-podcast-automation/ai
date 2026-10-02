"""문장 중요도 모델 — 직접 학습한 체크포인트를 받는 구조.

`legacy/salience/model.py` 에서 옮겨왔다. **구조를 바꾸면 체크포인트가 로드되지 않는다.**
레이어 이름과 하이퍼파라미터가 `state_dict` 키와 1:1로 묶여 있다.

    encoder           klue/bert-base            199개 키
    position_embedding  (128, 768)              문장 위치
    sentence_encoder  TransformerEncoder 2층     24개 키
    classifier        (1, 768)                  문장당 로짓 하나

문장을 각각 BERT로 인코딩해 [CLS] 벡터를 뽑고, 그 벡터들 사이에 다시 어텐션을
걸어 문맥을 반영한다. "이 기사 안에서 이 문장이 중요한가"를 묻는 구조이므로
문장을 따로 떼어 점수를 매길 수 없다 — 기사 단위로 한 번에 넣어야 한다.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel

#: 학습 때 쓴 값. 바꾸면 체크포인트와 어긋난다.
ENCODER_NAME = "klue/bert-base"
NUM_LAYERS = 2
NUM_HEADS = 8
MAX_SENTENCE_POSITIONS = 128


class SalienceModel(nn.Module):
    def __init__(
        self,
        encoder_name: str = ENCODER_NAME,
        num_layers: int = NUM_LAYERS,
        num_heads: int = NUM_HEADS,
        dropout: float = 0.1,
        max_sentence_positions: int = MAX_SENTENCE_POSITIONS,
    ) -> None:
        super().__init__()

        self.encoder = AutoModel.from_pretrained(encoder_name, attn_implementation="eager")
        hidden_size = self.encoder.config.hidden_size

        self.position_embedding = nn.Embedding(max_sentence_positions, hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        # 문장 벡터 사이의 관계를 반영하는 층.
        self.sentence_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )

        self.classifier = nn.Linear(hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sentence_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_sentences, token_length = input_ids.shape

        flat_input_ids = input_ids.reshape(batch_size * num_sentences, token_length)
        flat_attention_mask = attention_mask.reshape(batch_size * num_sentences, token_length)

        # 단어 간 어텐션 → 문장 벡터([CLS])
        outputs = self.encoder(input_ids=flat_input_ids, attention_mask=flat_attention_mask)
        sentence_vectors = outputs.last_hidden_state[:, 0, :]
        sentence_vectors = sentence_vectors.reshape(batch_size, num_sentences, -1)

        positions = torch.arange(num_sentences, device=sentence_vectors.device).unsqueeze(0)
        sentence_vectors = sentence_vectors + self.position_embedding(positions)

        # 문장 간 어텐션
        contextual = self.sentence_encoder(
            sentence_vectors, src_key_padding_mask=~sentence_mask.bool()
        )
        return self.classifier(contextual).squeeze(-1)
