from pathlib import Path

import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from training.dataset import SalienceDataset, create_collate_fn
from salience.model import SalienceModel


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

TRAIN_PATH = PROJECT_DIR / "data" / "training" / "processed" / "train.jsonl"
VALID_PATH = PROJECT_DIR / "data" / "training" / "processed" / "valid.jsonl"

MODEL_PATH = PROJECT_DIR / "models" / "salience.pt"

MODEL_NAME = "klue/bert-base"

BATCH_SIZE = 2
EPOCHS = 1

MAX_TOKEN_LENGTH = 128

ENCODER_LR = 2e-5
HEAD_LR = 1e-4

THRESHOLD = 0.5


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def main():
    device = get_device()

    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = SalienceDataset(TRAIN_PATH)

    valid_dataset = SalienceDataset(VALID_PATH)

    collate_fn = create_collate_fn(
        tokenizer=tokenizer,
        max_token_length=MAX_TOKEN_LENGTH,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
    )

    def calculate_pos_weight(dataset):
        positive = 0
        negative = 0

        for article in dataset:
            labels = article["labels"]

            positive += sum(labels)
            negative += len(labels) - sum(labels)

        return negative / positive


    pos_weight_value = calculate_pos_weight(train_dataset)

    print(
        f"Positive weight: "
        f"{pos_weight_value:.4f}"
    )

    pos_weight = torch.tensor(
        [pos_weight_value],
        dtype=torch.float,
        device=device,
    )

    # model 생성
    model = SalienceModel(encoder_name=MODEL_NAME)

    model.to(device)

    optimizer = AdamW(
        [
            {
                "params": model.encoder.parameters(),
                "lr": ENCODER_LR,
            },
            {
                "params": model.position_embedding.parameters(),
                "lr": HEAD_LR,
            },
            {
                "params": model.sentence_encoder.parameters(),
                "lr": HEAD_LR,
            },
            {
                "params": model.classifier.parameters(),
                "lr": HEAD_LR,
            },
        ]
    )

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    def validate():
        model.eval()

        total_loss = 0

        tp = 0
        fp = 0
        fn = 0

        top3_hits = 0
        total_positive = 0

        with torch.no_grad():
            for batch in valid_loader:

                input_ids = batch["input_ids"].to(device)

                attention_mask = batch["attention_mask"].to(device)

                sentence_mask = batch["sentence_mask"].to(device)

                labels = batch["labels"].to(device)

                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    sentence_mask=sentence_mask,
                )

                losses = loss_fn(logits, labels)

                loss = (losses * sentence_mask).sum() / sentence_mask.sum()

                total_loss += loss.item()

                scores = torch.sigmoid(logits)

                predictions = (scores >= THRESHOLD).long()

                labels_int = labels.long()

                valid_mask = (sentence_mask.bool())

                tp += (
                    (
                        predictions == 1
                    )
                    & (
                        labels_int == 1
                    )
                    & valid_mask
                ).sum().item()

                fp += (
                    (
                        predictions == 1
                    )
                    & (
                        labels_int == 0
                    )
                    & valid_mask
                ).sum().item()

                fn += (
                    (
                        predictions == 0
                    )
                    & (
                        labels_int == 1
                    )
                    & valid_mask
                ).sum().item()

                batch_size = scores.size(0)

                for i in range(batch_size):

                    real_count = int(
                        sentence_mask[i]
                        .sum()
                        .item()
                    )

                    article_scores = scores[
                        i,
                        :real_count
                    ]

                    article_labels = labels[
                        i,
                        :real_count
                    ]

                    k = min(
                        3,
                        real_count,
                    )

                    top_indices = torch.topk(
                        article_scores,
                        k=k,
                    ).indices

                    hits = article_labels[
                        top_indices
                    ].sum().item()

                    top3_hits += hits
                    total_positive += (
                        article_labels
                        .sum()
                        .item()
                    )

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0
        )

        top3_recall = (
            top3_hits / total_positive
            if total_positive > 0
            else 0
        )

        avg_loss = (
            total_loss
            / len(valid_loader)
        )

        return {
            "loss": avg_loss,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "top3_recall": top3_recall,
        }

    best_f1 = -1

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for step, batch in enumerate(
            train_loader,
            start=1,
        ):

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            sentence_mask = batch["sentence_mask"].to(device)

            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                sentence_mask=sentence_mask,
            )

            losses = loss_fn(logits, labels,)

            loss = (losses * sentence_mask).sum() / sentence_mask.sum()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            total_loss += loss.item()

            if step % 10 == 0:
                print(
                    f"Epoch {epoch + 1} "
                    f"| Step {step}/{len(train_loader)} "
                    f"| Loss {loss.item():.4f}"
                )

        train_loss = (
            total_loss
            / len(train_loader)
        )

        metrics = validate()

        print(
            f"\n=== Epoch {epoch + 1}/{EPOCHS} ==="
        )

        print(
            f"Train Loss : "
            f"{train_loss:.4f}"
        )

        print(
            f"Valid Loss : "
            f"{metrics['loss']:.4f}"
        )

        print(
            f"Precision  : "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall     : "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"F1         : "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"Top-3 Recall: "
            f"{metrics['top3_recall']:.4f}"
        )

        if metrics["f1"] > best_f1:

            best_f1 = metrics["f1"]

            torch.save(
                model.state_dict(),
                MODEL_PATH,
            )

            print(
                f"Best model 저장 → "
                f"{MODEL_PATH}"
            )


    print("\n학습 완료")
    print(
        f"Best F1: {best_f1:.4f}"
    )


if __name__ == "__main__":
    main()
