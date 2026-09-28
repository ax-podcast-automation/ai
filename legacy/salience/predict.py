from pathlib import Path
import json

import torch
from transformers import AutoTokenizer

from salience.model import SalienceModel


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

ARTICLE_PATH = (
    PROJECT_DIR
    / "data"
    / "input"
    / "article.json"
)

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "salience.pt"
)

OUTPUT_PATH = (
    PROJECT_DIR
    / "outputs"
    / "sentence_scores.json"
)

MODEL_NAME = "klue/bert-base"
MAX_TOKEN_LENGTH = 128


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def load_article(path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def main():
    device = get_device()

    article = load_article(
        ARTICLE_PATH
    )

    sentences = article[
        "sentences"
    ]

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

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

    model = SalienceModel(
        encoder_name=MODEL_NAME
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
    )

    model.load_state_dict(
        state_dict
    )

    model.to(device)
    model.eval()

    with torch.no_grad():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            sentence_mask=sentence_mask,
        )

        scores = torch.sigmoid(
            logits
        )[0].cpu()

    output = {
        "article": {
            "article_id": article["article_id"],
            "title": article["title"],
        },
        "sentences": [],
    }

    for index, (
        sentence,
        score,
    ) in enumerate(
        zip(
            sentences,
            scores,
        )
    ):
        output["sentences"].append({
            "sentence_id": f"SRC{index + 1:03d}",
            "text": sentence,
            "importance_score": round(
                score.item(),
                4,
            ),
        })

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"중요도 예측 결과 저장 → "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()