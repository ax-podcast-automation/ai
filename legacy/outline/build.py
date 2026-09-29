import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent

INPUT_PATH = (
    PROJECT_DIR
    / "outputs"
    / "selected_sentences.json"
)

OUTPUT_PATH = (
    BASE_DIR
    / "outline.json"
)


def build_outline(data):
    facts = sorted(
        data["facts"],
        key=lambda fact: fact["source_index"],
    )

    beats = []

    for index, fact in enumerate(
        facts,
        start=1,
    ):
        beats.append({
            "beat_id": f"B{index:02d}",
            "fact_id": fact["fact_id"],
            "source_index": fact["source_index"],
            "fact": fact["text"],
        })

    return {
        "article": {
            "id": data["id"],
            "title": data["title"],
        },
        "beats": beats,
    }


def main():
    with INPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    outline = build_outline(
        data
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            outline,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"대본 구조 저장 → {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()