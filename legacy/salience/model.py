import torch
import torch.nn as nn
from transformers import AutoModel


class SalienceModel(nn.Module):
    def __init__(
        self,
        encoder_name="klue/bert-base",
        num_layers=2,
        num_heads=8,
        dropout=0.1,
        max_sentence_positions=128,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            encoder_name,
            attn_implementation="eager",
        )

        hidden_size = self.encoder.config.hidden_size

        self.position_embedding = nn.Embedding(
            max_sentence_positions,
            hidden_size,
        )

        # 문장 벡터 사이의 관계를 반영하는 Transformer layer 생성
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )

        # Inter-Sentence Transformer를 여러 층으로 구성
        self.sentence_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.classifier = nn.Linear(
            hidden_size,
            1,
        )

    def forward(self, input_ids, attention_mask, sentence_mask):

        batch_size, num_sentences, token_length = (
            input_ids.shape
        )

        flat_input_ids = input_ids.reshape(
            batch_size * num_sentences,
            token_length,
        )

        flat_attention_mask = attention_mask.reshape(
            batch_size * num_sentences,
            token_length,
        )

        # Token Embedding + Token Position Embedding + 단어 간 Attention 
        outputs = self.encoder(
            input_ids=flat_input_ids,
            attention_mask=flat_attention_mask,
        )

        sentence_vectors = (
            outputs.last_hidden_state[:, 0, :]
        )

        sentence_vectors = sentence_vectors.reshape(
            batch_size,
            num_sentences,
            -1,
        )

        positions = torch.arange(
            num_sentences,
            device=sentence_vectors.device,
        ).unsqueeze(0)

        sentence_vectors = (
            sentence_vectors
            + self.position_embedding(positions)
        )

        padding_mask = ~sentence_mask.bool()

        # 문장 간 Attention
        contextual_vectors = self.sentence_encoder(
            sentence_vectors,
            src_key_padding_mask=padding_mask,
        )

        logits = self.classifier(contextual_vectors).squeeze(-1)

        return logits