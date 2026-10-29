#!/usr/bin/env python
"""수기 보정 대본을 P5 산출물 형태로 만든다. A/B 입력 전용.

왜 필요한가 — A02·A03·A04 는 P3 재작성에서 EMPTY_TEXT 로 드롭됐다. 재작성 버그를
고치기 전에 TTS A/B 를 먼저 돌리기로 해서, 드롭된 1차 시도 출력을 게이트가 지적한
지점만 손으로 고쳐 다시 넣는다.

**이 산출물은 검증을 거치지 않았다.** 손으로 쓰거나 고친 part 는 origin="human",
verified_by="human" 으로 표기한다. 스키마가 그 값을 갖고 있으므로 거짓말을 하지
않고 기록할 수 있다 — 나중에 "이 문장은 무엇이 만들었나" 에 답할 수 있어야 한다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ax_podcast.contracts.script import BridgeParts, EpisodeScript, Part, Segment, Turn  # noqa: E402
from ax_podcast.stages import p5_normalize as p5  # noqa: E402
from ax_podcast.stages.p4_merge import compose_bridge_text  # noqa: E402

SRC_RUN = "r_20261030T0124_a01e"
OUT_RUN = "r_20261030_manual5"

# 게이트가 지적한 지점만 고친다. (원문, 교체문) — 적용되지 않으면 즉시 멈춘다.
FIXES = {
    # FORBIDDEN_RELATIVE_DATE: `이날` 은 직접 인용 밖에서 금지다
    "A02.T003": (
        "그렇다면 이날 행사는 어떤 순서로 진행됐고, 사전질의는 주로 어떤 주제였습니까?",
        "그렇다면 행사는 어떤 순서로 진행됐고, 사전질의는 주로 어떤 주제였습니까?",
    ),
    # FORBIDDEN_RELATIVE_DATE: `현재` 도 같다
    "A04.T002": (
        "현재 서울캠 후문 근처에서",
        "서울캠 후문 근처에서",
    ),
    # J1 VIOLATION — 제도의 취지·효과에 대한 인과적 해석은 팩트카드에 없다.
    # 평가를 걷어내고 F03·F04 를 다시 진술한다.
    "A03.T004": (
        "학교가 미리 과목을 배정해 주기 때문에 신입생들이 수강 신청 과정에서 "
        "겪는 혼란을 줄이고 안정적으로 기초를 다질 수 있습니다.",
        "즉 신입생은 네 개 반 가운데 한 반에 속하게 되고, 그 반에 배정된 2과목을 "
        "해당 학기에 이수하게 됩니다.",
    ),
}

# P5a 를 통과시킨 뒤에도 영문이 남는 자리. plan.warnings 가 "영문 남음 — A, D" 로
# 잡았다. P5a 의 단위·약어 치환은 낱자 반 이름을 모르므로 원고에서 풀어 쓴다.
POST_FIXES = {
    "A03.T004": ("A부터 D까지", "에이부터 디까지"),
}

# recap/bridge 는 원래 P4b 가 만든다. 드롭돼서 생성되지 않았으므로 손으로 쓴다.
# recap 은 **직전 기자 답변에 실제 나온 내용만** 담아야 한다 (BridgeParts 주석).
LINKS = {
    # 헤드라인이 바로 뒤에서 행사 이름을 다시 말하므로 브릿지에서는 줄인다.
    "A02": (
        "임금교섭 결렬이 결국 가처분 신청으로까지 이어진 상황이군요.",
        "다음 소식입니다. 이번에는 총장과의 대화를 살펴봅니다.",
    ),
    "A03": (
        "총장과 학생들이 직접 묻고 답하는 자리였군요.",
        "다음 소식 전해드립니다. 이번에는 경영대학의 통합 선발을 살펴봅니다.",
    ),
    "A04": (
        "1학년 동안 두 학과의 전공기초를 모두 이수하는 구조군요.",
        "다음 소식입니다. 이번에는 대학가 원룸 관리비 문제를 살펴봅니다.",
    ),
    # A05 는 본문을 건드리지 않는다. 다만 기존 recap 이 A01(임금교섭)을 받는
    # 문장이라, 앞에 A04 가 들어오면 맞지 않는다. recap 만 교체한다.
    "A05": (
        "관리비가 월세보다 더 가파르게 오르고 있다는 이야기였군요.",
        "다음 소식 전해드립니다. 이번에는 중앙도서관 보존서고에 대해 살펴봅니다.",
    ),
}

TOPICS = {"A02": "총장과의 대화", "A03": "경영회계계열 통합 선발", "A04": "원룸 관리비"}
ORDER = ["A01", "A02", "A03", "A04", "A05"]


def human(text: str) -> Part:
    return Part(text=text, origin="human", verified_by="human", fact_ids=[])


def apply_fix(uid: str, text: str) -> str:
    """지정한 치환이 실제로 일어났는지 확인한다. 조용히 통과하면 안 된다."""
    if uid not in FIXES:
        return text
    old, new = FIXES[uid]
    if old not in text:
        raise SystemExit(f"[{uid}] 고칠 원문을 찾지 못했습니다:\n  찾는 것: {old!r}\n  실제: {text!r}")
    return text.replace(old, new)


def main() -> int:
    src = REPO / "runs" / SRC_RUN
    merged = EpisodeScript.model_validate_json(
        (src / "p4" / "episode_merged.json").read_text(encoding="utf-8")
    )
    by_ref = {s.article_ref: s for s in merged.segments}

    # 드롭된 세 건을 1차 시도 출력에서 되살린다.
    for ref in ("A02", "A03", "A04"):
        raw = json.loads((src / "p3" / "attempts" / ref / "1.json").read_text(encoding="utf-8"))
        turns: list[Turn] = []
        for t in raw["turns"]:
            uid = t["turn_uid"]
            if t.get("parts"):
                p = t["parts"]
                parts = BridgeParts(
                    headline=Part(**p["headline"]),
                    question=Part(**p["question"]),
                    relation="shift",
                )
                turns.append(
                    Turn(
                        turn_uid=uid,
                        article_ref=ref,
                        speaker=t["speaker"],
                        role="BRIDGE_Q",
                        origin=t["origin"],
                        verified_by=None,
                        text="",  # 아래에서 코드가 조합한다
                        parts=parts,
                        premise_fact_ids=t.get("premise_fact_ids", []),
                        asks_about=t.get("asks_about", []),
                    )
                )
            else:
                fixed = apply_fix(uid, t["text"])
                if uid in POST_FIXES:
                    old, new = POST_FIXES[uid]
                    if old not in fixed:
                        raise SystemExit(f"[{uid}] POST_FIX 원문을 찾지 못했습니다: {old!r}")
                    fixed = fixed.replace(old, new)
                turns.append(
                    Turn(
                        turn_uid=uid,
                        article_ref=ref,
                        speaker=t["speaker"],
                        role=t["role"],
                        origin="human" if fixed != t["text"] else t["origin"],
                        verified_by="human" if fixed != t["text"] else None,
                        text=fixed,
                        fact_ids=t.get("fact_ids", []),
                        premise_fact_ids=t.get("premise_fact_ids", []),
                        asks_about=t.get("asks_about", []),
                    )
                )
        by_ref[ref] = Segment(
            segment_id=f"S{ref[1:]}",
            article_ref=ref,
            order=0,
            topic_label=TOPICS[ref],
            topic_label_origin="human",
            turns=turns,
        )

    # recap/bridge 를 채우고 text 를 코드가 다시 조합한다.
    segments: list[Segment] = []
    for i, ref in enumerate(ORDER, start=1):
        seg = by_ref[ref]
        seg.order = i
        seg.segment_id = f"S{ref[1:]}"
        head = seg.turns[0]
        if ref in LINKS and head.parts is not None:
            recap, bridge = LINKS[ref]
            head.parts.recap = human(recap)
            head.parts.bridge = human(bridge)
            head.parts.relation = head.parts.relation or "shift"
        if head.parts is not None:
            head.text = compose_bridge_text(head.parts, lead_last=(i == len(ORDER)))
        segments.append(seg)

    merged.segments = segments
    merged.run_id = OUT_RUN

    normalized = p5.normalize(merged)

    out = REPO / "runs" / OUT_RUN / "p5"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "episode_normalized.json"
    dest.write_text(
        normalized.model_dump_json(indent=2, exclude_none=False), encoding="utf-8"
    )

    print("기사:", len(normalized.segments), "| 턴:", len(normalized.all_turns()))
    for s in normalized.segments:
        print(f"  {s.segment_id} {s.article_ref} order={s.order} 턴={len(s.turns)} {s.topic_label}")
    print("\n출력:", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
