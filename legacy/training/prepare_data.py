import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

TRAIN_PATH = (
    PROJECT_DIR
    / "data"
    / "training"
    / "raw"
    / "train_original.json"
)

VALID_PATH = (
    PROJECT_DIR
    / "data"
    / "training"
    / "raw"
    / "valid_original.json"
)

TRAIN_OUTPUT = (
    PROJECT_DIR
    / "data"
    / "training"
    / "processed"
    / "train.jsonl"
)

VALID_OUTPUT = (
    PROJECT_DIR
    / "data"
    / "training"
    / "processed"
    / "valid.jsonl"
)


TRAIN_LIMIT = 1000
VALID_LIMIT = 200


# 기존 문단 구조에서 원문 문장 순서와 index만 남김
def flatten_sentences(text):
    sentences = []

    for paragraph in text:
        for item in paragraph:

            sentence = item.get(
                "sentence",
                ""
            ).strip()

            if not sentence:
                continue

            sentences.append({
                "index": int(
                    item["index"]
                ),
                "text": sentence,
            })

    return sentences


# 기사 하나를 문장별 중요도 학습 데이터로 변환
def convert_document(document):
    sentences = flatten_sentences(
        document.get(
            "text",
            []
        )
    )

    if not sentences:
        return None

    extractive = {
        int(index)
        for index in document.get(
            "extractive",
            []
        )
        if index is not None
    }

    if not extractive:
        return None

    texts = []
    labels = []

    for sentence in sentences:

        texts.append(
            sentence["text"]
        )

        labels.append(
            1
            if sentence["index"]
            in extractive
            else 0
        )

    if sum(labels) != len(extractive):
        return None

    return {
        "id": str(
            document.get(
                "id",
                ""
            )
        ),
        "title": document.get(
            "title",
            ""
        ),
        "sentences": texts,
        "labels": labels,
    }


# 원본 JSON의 기사들을 변환하여 JSONL 파일로 저장
def convert_file(
    input_path,
    output_path,
    limit=None,
):
    with input_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        raw = json.load(file)

    documents = raw[
        "documents"
    ]

    count = 0
    skipped = 0

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as writer:

        for document in documents:

            converted = convert_document(
                document
            )

            if converted is None:
                skipped += 1
                continue

            writer.write(
                json.dumps(
                    converted,
                    ensure_ascii=False,
                )
                + "\n"
            )

            count += 1

            if (
                limit is not None
                and count >= limit
            ):
                break

    return count, skipped


# Train과 Validation 데이터를 각각 변환하고 결과 출력
def main():

    train_count, train_skipped = (
        convert_file(
            TRAIN_PATH,
            TRAIN_OUTPUT,
            TRAIN_LIMIT,
        )
    )

    valid_count, valid_skipped = (
        convert_file(
            VALID_PATH,
            VALID_OUTPUT,
            VALID_LIMIT,
        )
    )

    print(
        "\n=== 데이터 변환 완료 ==="
    )

    print(
        f"Train: {train_count}개 "
        f"(제외 {train_skipped}개)"
    )

    print(
        f"Valid: {valid_count}개 "
        f"(제외 {valid_skipped}개)"
    )

    print(
        f"\n{TRAIN_OUTPUT}"
    )

    print(
        VALID_OUTPUT
    )


if __name__ == "__main__":
    main()