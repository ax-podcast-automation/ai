import json
from pathlib import Path

import torch.nn.functional as F

from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

SALIENCE_RESULT_PATH = (
    PROJECT_DIR
    / "outputs"
    / "sentence_scores.json"
)

OUTPUT_PATH = (
    PROJECT_DIR
    / "outputs"
    / "selected_sentences.json"
)

EMBEDDING_MODEL_NAME = (
    "jhgan/ko-sroberta-multitask"
)

CANDIDATE_COUNT = 8
SELECT_COUNT = 5
MMR_LAMBDA = 0.6


def load_salience_result(path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def get_embeddings(sentences):
    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    embeddings = model.encode(
        sentences,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

    return embeddings.cpu()


def select_mmr(
    importance_scores,
    embeddings,
    select_count,
    lambda_value,
):
    selected_indices = []
    selected_results = []

    remaining = list(
        range(len(importance_scores))
    )

    if not remaining:
        return selected_results

    # 첫 번째 문장은 중요도가 가장 높은 문장 선택
    first_index = max(
        remaining,
        key=lambda i: importance_scores[i],
    )

    selected_indices.append(
        first_index
    )

    remaining.remove(
        first_index
    )

    selected_results.append({
        "index": first_index,
        "mmr_score": float(
            importance_scores[first_index]
        ),
    })

    # 두 번째 문장부터 MMR 적용
    while (
        remaining
        and len(selected_indices) < select_count
    ):
        best_index = None
        best_score = float("-inf")

        for index in remaining:
            importance = float(
                importance_scores[index]
            )

            similarities = []

            for selected_index in selected_indices:
                similarity = (
                    F.cosine_similarity(
                        embeddings[
                            index
                        ].unsqueeze(0),
                        embeddings[
                            selected_index
                        ].unsqueeze(0),
                    )
                    .item()
                )

                # 음수 유사도는 중복으로 취급하지 않음
                similarity = max(
                    0.0,
                    similarity,
                )

                similarities.append(
                    similarity
                )

            # 이미 선택된 문장 중
            # 가장 유사한 문장을 기준으로 중복 패널티 계산
            max_similarity = max(
                similarities
            )

            mmr_score = (
                lambda_value
                * importance
                -
                (
                    1
                    - lambda_value
                )
                * max_similarity
            )

            if mmr_score > best_score:
                best_score = mmr_score
                best_index = index

        selected_indices.append(
            best_index
        )

        remaining.remove(
            best_index
        )

        selected_results.append({
            "index": best_index,
            "mmr_score": best_score,
        })

    return selected_results


def save_selection(
    result,
    selected_sentences,
):
    # sentence_id 기준으로 원문 순서 정렬
    selected_sentences = sorted(
        selected_sentences,
        key=lambda item: item[
            "sentence_id"
        ],
    )

    output = {
        "article": {
            "article_id": result[
                "article"
            ]["article_id"],
            "title": result[
                "article"
            ]["title"],
        },
        "selected_sentences": [],
    }

    for item in selected_sentences:
        output[
            "selected_sentences"
        ].append({
            "sentence_id": item[
                "sentence_id"
            ],
            "text": item[
                "text"
            ],
            "importance_score": item[
                "importance_score"
            ],
            "mmr_score": item[
                "mmr_score"
            ],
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

    return output


def main():
    result = load_salience_result(
        SALIENCE_RESULT_PATH
    )

    sentence_results = result[
        "sentences"
    ]

    print(
        "\n=============================="
    )

    print(
        result["article"]["title"]
    )

    print(
        "=============================="
    )

    # P1 중요도 상위 후보 선정
    candidate_count = min(
        CANDIDATE_COUNT,
        len(sentence_results),
    )

    candidate_sentences = sorted(
        sentence_results,
        key=lambda item: item[
            "importance_score"
        ],
        reverse=True,
    )[:candidate_count]

    print(
        "\n=== P1 TOP CANDIDATES ==="
    )

    for rank, item in enumerate(
        candidate_sentences,
        start=1,
    ):
        print(
            f"\n{rank}. "
            f"{item['sentence_id']} "
            f"| importance="
            f"{item['importance_score']:.4f}"
        )

        print(
            item["text"]
        )

    # SBERT 입력 문장
    texts = [
        item["text"]
        for item in candidate_sentences
    ]

    importance_scores = [
        item["importance_score"]
        for item in candidate_sentences
    ]

    # SBERT 임베딩 생성
    embeddings = get_embeddings(
        texts
    )

    # MMR 문장 선택
    selected_results = select_mmr(
        importance_scores=importance_scores,
        embeddings=embeddings,
        select_count=min(
            SELECT_COUNT,
            candidate_count,
        ),
        lambda_value=MMR_LAMBDA,
    )

    selected_sentences = []

    for selected_result in selected_results:
        item = candidate_sentences[
            selected_result["index"]
        ].copy()

        item["mmr_score"] = round(
            selected_result[
                "mmr_score"
            ],
            4,
        )

        selected_sentences.append(
            item
        )

    # 최종 결과는 원문 순서로 정렬
    selected_sentences = sorted(
        selected_sentences,
        key=lambda item: item[
            "sentence_id"
        ],
    )

    print(
        "\n\n=== MMR SELECTED ==="
    )

    for item in selected_sentences:
        print(
            f"\n{item['sentence_id']} "
            f"| importance="
            f"{item['importance_score']:.4f} "
            f"| mmr="
            f"{item['mmr_score']:.4f}"
        )

        print(
            item["text"]
        )

    save_selection(
        result=result,
        selected_sentences=selected_sentences,
    )

    print(
        f"\n선택 결과 저장 → "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()