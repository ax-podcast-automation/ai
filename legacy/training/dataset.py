import json

import torch
from torch.utils.data import Dataset


# 전처리된 JSONL 데이터를 기사 단위로 불러옴
class SalienceDataset(Dataset):
    def __init__(self, path):
        self.data = []

        with open(path, "r", encoding="utf-8") as file:
            for line in file:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        article = self.data[index]

        return {
            "id": article["id"],
            "title": article["title"],
            "sentences": article["sentences"],
            "labels": article["labels"],
        }


# 기사마다 다른 문장 수를 batch 내 최대 문장 수에 맞춤
def create_collate_fn(tokenizer, max_token_length=128):

    def collate_fn(batch):
        max_sentences = max(
            len(item["sentences"])
            for item in batch
        )

        all_input_ids = []
        all_attention_masks = []
        all_sentence_masks = []
        all_labels = []

        for item in batch:
            sentences = item["sentences"]
            labels = item["labels"]

            # 각 문장을 KLUE-BERT가 받을 수 있는 token tensor로 변환
            encoded = tokenizer(
                sentences,
                padding="max_length",
                truncation=True,
                max_length=max_token_length,
                return_tensors="pt",
            )

            sentence_count = len(sentences)
            padding_count = (max_sentences - sentence_count)

            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]

            # 빈 문장을 추가해 기사 길이를 맞춤
            if padding_count > 0:
                token_padding = torch.zeros(
                    padding_count,
                    max_token_length,
                    dtype=torch.long,
                )

                input_ids = torch.cat(
                    [
                        input_ids,
                        token_padding,
                    ],
                    dim=0,
                )

                attention_mask = torch.cat(
                    [
                        attention_mask,
                        token_padding,
                    ],
                    dim=0,
                )

            sentence_mask = torch.cat(
                [
                    torch.ones(
                        sentence_count,
                        dtype=torch.float,
                    ),
                    torch.zeros(
                        padding_count,
                        dtype=torch.float,
                    ),
                ]
            )

            padded_labels = torch.cat(
                [
                    torch.tensor(
                        labels,
                        dtype=torch.float,
                    ),
                    torch.zeros(
                        padding_count,
                        dtype=torch.float,
                    ),
                ]
            )

            all_input_ids.append(input_ids)

            all_attention_masks.append(attention_mask)

            all_sentence_masks.append(sentence_mask)

            all_labels.append(padded_labels)

        return {
            "input_ids": torch.stack(all_input_ids),
            "attention_mask": torch.stack(all_attention_masks),
            "sentence_mask": torch.stack(all_sentence_masks),
            "labels": torch.stack(all_labels),
        }

    return collate_fn