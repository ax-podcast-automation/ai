import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from podcast.prompt import load_selection, build_prompt


load_dotenv()


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

OUTPUT_PATH = (
    PROJECT_DIR
    / "outputs"
    / "podcast_script.json"
)

MODEL_NAME = os.getenv(
    "GEMINI_MODEL"
)


# Gemini 클라이언트 생성
def create_client():
    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY가 설정되지 않았습니다."
        )

    return genai.Client(
        api_key=api_key
    )


# Gemini에 프롬프트를 전달해 대본 생성
def generate_script(
    client,
    prompt,
):
    if not MODEL_NAME:
        raise ValueError(
            "GEMINI_MODEL이 설정되지 않았습니다."
        )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type=(
                "application/json"
            ),
        ),
    )

    if not response.text:
        raise ValueError(
            "Gemini 응답이 비어 있습니다."
        )

    return response.text.strip()


# Gemini JSON 응답 파싱
def parse_script(text):
    return json.loads(
        text
    )


# 생성된 대본 구조 검증
def validate_script(
    data,
    selection,
):
    # -------------------------
    # 최상위 구조 확인
    # -------------------------

    if "article" not in data:
        raise ValueError(
            "article 필드가 없습니다."
        )

    if "script" not in data:
        raise ValueError(
            "script 필드가 없습니다."
        )

    article = data["article"]
    script = data["script"]

    if not isinstance(
        article,
        dict,
    ):
        raise ValueError(
            "article은 object여야 합니다."
        )

    if not isinstance(
        script,
        list,
    ):
        raise ValueError(
            "script는 list여야 합니다."
        )

    # -------------------------
    # 기사 정보 확인
    # -------------------------

    expected_article = selection[
        "article"
    ]

    if (
        article.get("article_id")
        != expected_article["article_id"]
    ):
        raise ValueError(
            "article_id가 원본과 다릅니다."
        )

    if (
        article.get("title")
        != expected_article["title"]
    ):
        raise ValueError(
            "title이 원본과 다릅니다."
        )

    # -------------------------
    # 발화 수 확인
    # -------------------------

    if len(script) != 6:
        raise ValueError(
            "script는 정확히 6개의 "
            "발화여야 합니다."
        )

    expected_speakers = [
        "A",
        "B",
        "A",
        "B",
        "A",
        "B",
    ]

    # P2에서 실제 존재하는
    # 원문 sentence_id 집합
    valid_sentence_ids = {
        sentence["sentence_id"]
        for sentence
        in selection["selected_sentences"]
    }

    # -------------------------
    # 각 발화 검증
    # -------------------------

    for index, utterance in enumerate(
        script,
        start=1,
    ):
        expected_id = (
            f"T{index:03d}"
        )

        # turn_id
        if (
            utterance.get(
                "turn_id"
            )
            != expected_id
        ):
            raise ValueError(
                f"발화 ID 오류: "
                f"{utterance.get('turn_id')} "
                f"→ 예상 {expected_id}"
            )

        # speaker
        expected_speaker = (
            expected_speakers[
                index - 1
            ]
        )

        if (
            utterance.get(
                "speaker"
            )
            != expected_speaker
        ):
            raise ValueError(
                f"{expected_id}: "
                f"speaker는 "
                f"{expected_speaker}"
                "여야 합니다."
            )

        # text
        text = utterance.get(
            "text"
        )

        if (
            not isinstance(
                text,
                str,
            )
            or not text.strip()
        ):
            raise ValueError(
                f"{expected_id}: "
                "text가 비어 있습니다."
            )

        # source_sentence_ids
        source_sentence_ids = (
            utterance.get(
                "source_sentence_ids"
            )
        )

        if not isinstance(
            source_sentence_ids,
            list,
        ):
            raise ValueError(
                f"{expected_id}: "
                "source_sentence_ids는 "
                "list여야 합니다."
            )

        # 존재하지 않는 SRC ID 사용 여부
        for sentence_id in (
            source_sentence_ids
        ):
            if (
                sentence_id
                not in valid_sentence_ids
            ):
                raise ValueError(
                    f"{expected_id}: "
                    f"존재하지 않는 "
                    f"sentence_id "
                    f"{sentence_id}"
                )


# 최종 대본 JSON 저장
def save_script(data):
    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )


def main():
    # P2 선택 결과 불러오기
    selection = load_selection()

    # Gemini 프롬프트 생성
    prompt = build_prompt(
        selection
    )

    # Gemini 클라이언트 생성
    client = create_client()

    print(
        "Gemini 대본 생성 중..."
    )

    # 대본 생성
    raw_output = generate_script(
        client,
        prompt,
    )

    try:
        # JSON 파싱
        script = parse_script(
            raw_output
        )

        # 구조 검증
        validate_script(
            script,
            selection,
        )

    except Exception:
        print(
            "\n=== GEMINI RAW OUTPUT ==="
        )

        print(
            raw_output
        )

        raise

    # 결과 저장
    save_script(
        script
    )

    print(
        "\n대본 생성 완료"
    )

    print(
        f"저장 → {OUTPUT_PATH}"
    )

    print(
        f"발화 수 → "
        f"{len(script['script'])}"
    )


if __name__ == "__main__":
    main()