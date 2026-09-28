from pathlib import Path
import json

import torch
from transformers import AutoTokenizer

from salience.model import SalienceModel


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

VALID_PATH = PROJECT_DIR / "data" / "training" / "processed" / "valid.jsonl"
MODEL_PATH = PROJECT_DIR / "models" / "salience.pt"

MODEL_NAME = "klue/bert-base"
MAX_TOKEN_LENGTH = 128

ARTICLE_INDEX = 0


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def load_article(path, index):
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for i, line in enumerate(file):
            if i == index:
                return json.loads(line)

    raise IndexError(f"기사 index {index}를 찾을 수 없습니다.")


def main():
    device = get_device()

    print(f"Device: {device}")

    article = load_article(
        VALID_PATH,
        ARTICLE_INDEX,
    )

    sentences = article["sentences"]
    labels = article["labels"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    encoded = tokenizer(
        sentences,
        padding="max_length",
        truncation=True,
        max_length=MAX_TOKEN_LENGTH,
        return_tensors="pt",
    )

    input_ids = (
        encoded["input_ids"]
        .unsqueeze(0)
        .to(device)
    )

    attention_mask = (
        encoded["attention_mask"]
        .unsqueeze(0)
        .to(device)
    )

    sentence_mask = torch.ones(
        1,
        len(sentences),
        dtype=torch.float,
        device=device,
    )

    model = SalienceModel(encoder_name=MODEL_NAME)

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
    )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    with torch.no_grad():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            sentence_mask=sentence_mask,
        )

        scores = torch.sigmoid(logits)[0].cpu()


    print("\n==============================")
    print(article["title"])
    print("==============================\n")

    for i, (
        sentence,
        score,
        label,
    ) in enumerate(
        zip(
            sentences,
            scores,
            labels,
        )
    ):
        mark = "★" if label == 1 else " "

        print(
            f"{mark} S{i:02d} "
            f"| score={score.item():.4f}"
        )

        print(f"   {sentence}")

    top_indices = torch.topk(
        scores,
        k=min(3, len(sentences)),
    ).indices.tolist()

    print("\n=== MODEL TOP-3 ===")

    for rank, index in enumerate(top_indices, start=1,):
        print(
            f"\n{rank}. "
            f"S{index:02d} "
            f"(score={scores[index]:.4f})"
        )

        print(sentences[index])

    print("\n=== GROUND TRUTH ===")

    for index, label in enumerate(labels):
        if label == 1:
            print(
                f"S{index:02d} "
                f"{sentences[index]}"
            )


if __name__ == "__main__":
    main()