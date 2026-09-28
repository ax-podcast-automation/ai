import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

SELECTION_PATH = (
    PROJECT_DIR
    / "outputs"
    / "selected_sentences.json"
)


def load_selection():
    with SELECTION_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def build_prompt(data):
    article = data["article"]

    selected_sentences = data[
        "selected_sentences"
    ]

    source_blocks = []

    for sentence in selected_sentences:
        source_blocks.append(
            f"""
[{sentence["sentence_id"]}]
text: {sentence["text"]}
""".strip()
        )

    sources_text = "\n\n".join(
        source_blocks
    )

    sentence_order = " → ".join(
        sentence["sentence_id"]
        for sentence in selected_sentences
    )

    prompt = f"""
당신은 한국어 뉴스 팟캐스트 대본 작성자입니다.

아래에 제공된 원문 문장만 사실 근거로 사용하여
두 명의 진행자 A와 B가 대화하는 형식의
뉴스 팟캐스트 대본을 작성하세요.

[기사 정보]

article_id: {article["article_id"]}
title: {article["title"]}

[사용 가능한 원문 문장]

{sources_text}

[작성 원칙]

1. 제공된 원문 문장에 없는 사실을 새로 추가하지 마세요.
2. 원문 문장은 기본적으로 {sentence_order} 순서의 흐름을 따르세요.
3. A는 주로 화제를 제시하거나 청취자가 궁금해할 만한 질문을 합니다.
4. B는 제공된 원문 문장을 근거로 내용을 설명합니다.
5. 단순한 문답 반복이 아니라 앞뒤 발화가 자연스럽게 이어지도록 작성하세요.
6. 원문을 그대로 복사하기보다 자연스러운 한국어 구어체로 표현하세요.
7. 수치, 날짜, 기관명, 인명 등 사실 정보는 변경하지 마세요.
8. 추측이나 확정되지 않은 내용을 사실처럼 표현하지 마세요.
9. 제공된 문장의 의미를 과장하거나 축소하지 마세요.
10. 전체 대본은 정확히 6개의 발화로 작성하세요.
11. 화자는 A → B → A → B → A → B 순서로 번갈아 발화하세요.
12. 하나의 발화에서 여러 원문 문장을 함께 활용할 수 있습니다.
13. 각 발화가 어떤 원문 문장을 근거로 작성됐는지 source_sentence_ids에 기록하세요.
14. 직접적인 사실을 포함하지 않는 연결 질문은 source_sentence_ids를 빈 배열로 둘 수 있습니다.
15. 별도의 인트로나 아웃트로를 작성하지 마세요.
16. 첫 번째 발화부터 기사 내용으로 바로 시작하세요.
17. 마지막 발화도 기사 내용으로 끝내세요.

[출력 형식]

반드시 다음 구조의 JSON 형식으로만 출력하세요.

{{
  "article": {{
    "article_id": "{article["article_id"]}",
    "title": "{article["title"]}"
  }},
  "script": [
    {{
      "turn_id": "T001",
      "speaker": "A",
      "text": "대본 내용",
      "source_sentence_ids": []
    }},
    {{
      "turn_id": "T002",
      "speaker": "B",
      "text": "대본 내용",
      "source_sentence_ids": ["SRC001"]
    }}
  ]
}}

[출력 규칙]

- turn_id는 T001부터 순서대로 T006까지 부여하세요.
- speaker는 "A" 또는 "B"만 사용하세요.
- 화자는 반드시 A → B → A → B → A → B 순서를 따르세요.
- source_sentence_ids에는 위에서 제공된 sentence_id만 사용하세요.
- 하나의 발화가 여러 문장을 근거로 한다면 여러 sentence_id를 기록하세요.
- 직접적인 사실을 포함하지 않는 연결 질문은 빈 배열 []을 사용할 수 있습니다.
- article_id와 title은 입력값을 그대로 유지하세요.
- 정확히 6개의 발화를 생성하세요.
- JSON 외의 설명이나 마크다운은 출력하지 마세요.
""".strip()

    return prompt


def main():
    data = load_selection()

    prompt = build_prompt(
        data
    )

    print(prompt)


if __name__ == "__main__":
    main()