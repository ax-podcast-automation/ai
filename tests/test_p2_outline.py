"""P2 — 선택 · 배치 · 커버리지.

실기사 4건이 **전부** 꼭지 예산보다 길다. 그래서 P2는 모자란 것을 늘리는 단계가
아니라 버릴 것을 고르는 단계이고, 테스트의 주제도 그쪽이다.

  P2a  무엇을 왜 버렸는지가 리포트에 남는가. 화자 상한이 실제로 걸리는가
  P2b  모델이 엉성하게 답해도 쓸 수 있는 배치가 나오는가. 고친 내역이 남는가
  P2c  카드→대본 방향(recall)을 집합 비교로 보는가
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from ax_podcast.config import SelectionConfig
from ax_podcast.contracts import (
    BridgeParts,
    FactCard,
    FactSet,
    Part,
    Segment,
    Turn,
)
from ax_podcast.providers.fake import FakeProvider
from ax_podcast.stages.p0_ingest import ingest, parse
from ax_podcast.stages.p2_outline import (
    bigrams,
    card_scores,
    coverage,
    lexical_similarity,
    outline,
    select,
    select_mmr,
    shorten_title,
    strip_particle,
    verify_topic_label,
)

FIXTURES = Path(__file__).parent / "fixtures" / "articles"
BROADCAST = date(2026, 9, 29)


def article_of(stem: str, ref: str = "A01"):
    parsed = parse((FIXTURES / f"{stem}.txt").read_text(encoding="utf-8"))
    art, rep = ingest(
        parsed, article_ref=ref, source_id="S01", order=1, broadcast_date=BROADCAST
    )
    return art, rep


def cards_from(article, count: int | None = None, speakers: dict[int, str] | None = None):
    """문장에서 기계적으로 카드를 만든다. P1b 대역이다."""
    speakers = speakers or {}
    units = article.units[: count or len(article.units)]
    out = []
    for i, u in enumerate(units, start=1):
        speaker = speakers.get(i)
        out.append(
            FactCard(
                fact_id=f"{article.article_ref}.F{i:02d}",
                article_ref=article.article_ref,
                type="OPINION" if speaker else "FACT",
                text=u.text,
                speaker=speaker,
                source_unit_ids=[u.unit_id],
            )
        )
    return FactSet(article_ref=article.article_ref, cards=out)


def with_salience(article, scores: list[float]):
    units = [u.model_copy(update={"salience": s}) for u, s in zip(article.units, scores)]
    return article.model_copy(update={"units": units})


# ── P2a 점수 ──────────────────────────────────────────────────────────


def test_card_score_takes_the_highest_source_sentence():
    """카드가 여러 문장에 걸치면 가장 중요한 문장만큼 중요하다. 평균은 긴 카드를 깎는다."""
    article, _ = article_of("vou_01_교육교부금")
    article = with_salience(article, [0.1, 0.9] + [0.5] * (len(article.units) - 2))
    facts = FactSet(
        article_ref="A01",
        cards=[
            FactCard(
                fact_id="A01.F01",
                article_ref="A01",
                type="FACT",
                text="두 문장에 걸친 카드입니다.",
                source_unit_ids=["A01.U001", "A01.U002"],
            )
        ],
    )
    scores, fallback = card_scores(facts, article)
    assert scores["A01.F01"] == 0.9
    assert not fallback


def test_score_falls_back_to_document_order():
    """P1a를 건너뛴 환경. 한국어 뉴스는 두괄식이라 앞 문장이 대체로 중요하다."""
    article, _ = article_of("vou_01_교육교부금")
    facts = cards_from(article, 4)
    scores, fallback = card_scores(facts, article)

    assert fallback, "폴백을 썼다는 사실이 남아야 한다"
    assert scores["A01.F01"] > scores["A01.F04"]


# ── P2a MMR 다양성 ────────────────────────────────────────────────────


def test_similarity_ignores_numbers():
    """숫자가 같다고 같은 주제가 아니다. `20.7%` 와 `20.7명` 을 중복으로 세면 안 된다."""
    assert lexical_similarity("교부금은 20.7%입니다", "참가자는 20.7명입니다") < 0.5


def test_similarity_catches_near_duplicates():
    a = "지방교육재정교부금의 내국세 연동 방식이 폐지됩니다"
    b = "내국세 연동 방식이 폐지되는 지방교육재정교부금입니다"
    assert lexical_similarity(a, b) > 0.5


def test_bigrams_handles_short_text():
    assert bigrams("가") == {"가"}


def test_mmr_avoids_picking_the_same_thing_twice():
    """같은 내용을 두 번 고르면 꼭지가 제자리를 돈다."""
    cards = [
        FactCard(fact_id=f"A01.F0{i}", article_ref="A01", type="FACT", text=text)
        for i, text in enumerate(
            [
                "교부금 내국세 연동 방식이 폐지됩니다",
                "내국세 연동 방식의 교부금이 폐지됩니다",  # 1번과 거의 같다
                "미래대응기금을 새로 만들었습니다",
            ],
            start=1,
        )
    ]
    scores = {"A01.F01": 1.0, "A01.F02": 0.95, "A01.F03": 0.5}
    picked = select_mmr(cards, scores, 2)
    assert [c.fact_id for c in picked] == ["A01.F01", "A01.F03"]


def test_mmr_is_deterministic_on_ties():
    """동점일 때 결과가 흔들리면 재실행 비교가 불가능하다."""
    cards = [
        FactCard(fact_id=f"A01.F0{i}", article_ref="A01", type="FACT", text=f"서로 다른 내용 {i}")
        for i in range(1, 5)
    ]
    scores = dict.fromkeys((c.fact_id for c in cards), 0.5)
    first = [c.fact_id for c in select_mmr(cards, scores, 3)]
    assert first == [c.fact_id for c in select_mmr(list(reversed(cards)), scores, 3)]


# ── P2a 선택 ──────────────────────────────────────────────────────────


def test_selection_respects_the_pair_budget():
    """길이는 팩트 밀도에서 유도된다. 모델이 정하지 않는다."""
    article, _ = article_of("vou_03_종말시계", "A03")
    facts = cards_from(article, 24)
    picked, report = select(facts, article, pairs=3)

    assert report.total == 24
    assert report.selected == 6  # 3쌍 × 팩트 2장
    assert len(picked.cards) == 6
    assert len(report.dropped_by_budget) == 18
    assert report.compression == pytest.approx(0.25)


def test_speaker_cap_applies():
    """종말시계에 화자가 12명이다. 5분 꼭지에 12명 풀네임 소개는 불가능하다."""
    article, _ = article_of("vou_03_종말시계", "A03")
    speakers = {i: f"발화자{i} 교수" for i in range(1, 13)}
    facts = cards_from(article, 24, speakers=speakers)

    picked, report = select(facts, article, pairs=4, config=SelectionConfig(max_speakers=2))

    assert len({c.speaker for c in picked.cards if c.speaker}) <= 2
    assert report.dropped_by_speaker_cap, "상한에 걸린 카드가 리포트에 남아야 한다"
    assert len(report.speakers) <= 2


def test_selection_returns_cards_in_fact_id_order():
    """MMR 순서는 선택용이다. 방송 순서는 P2b가 정한다."""
    article, _ = article_of("vou_01_교육교부금")
    picked, _ = select(cards_from(article), article, pairs=3)
    assert [c.fact_id for c in picked.cards] == sorted(c.fact_id for c in picked.cards)


def test_empty_factset_is_not_an_error():
    article, _ = article_of("vou_01_교육교부금")
    picked, report = select(FactSet(article_ref="A01"), article, pairs=3)
    assert len(picked.cards) == 0
    assert report.total == 0


def test_lexical_similarity_is_the_default():
    """기본값이 네트워크·체크포인트를 요구하면 그 환경에서 P2까지 멈춘다."""
    assert SelectionConfig().similarity == "lexical"


# ── topic_label ───────────────────────────────────────────────────────


def test_label_from_title_words_passes():
    title = "55년 만에 바뀌는 교육교부금, 대학 AI 인프라 투자 확대되나"
    assert verify_topic_label("교육교부금 투자", title) == ("교육교부금 투자", "llm_shortened")


def test_plausible_but_absent_word_is_still_rejected():
    """`개편` 은 이 기사 내용과 맞지만 제목에 없다.

    그럴듯함으로 통과시키면 포함검사의 의미가 없어진다. 자유도를 위에서 막고
    아래에서는 복사만 확인하는 것이 이 패턴의 전부다.
    """
    title = "55년 만에 바뀌는 교육교부금, 대학 AI 인프라 투자 확대되나"
    assert verify_topic_label("교육교부금 개편", title)[1] == "title_fallback"


def test_label_with_a_new_word_is_rejected():
    """제목 단어로 제한하면 포함검사 한 줄로 검증된다."""
    _, origin = verify_topic_label("지구 종말시계", "인류 종말시계 자정 85초 전")
    assert origin == "title_fallback"


def test_particle_is_stripped_before_matching():
    """`교부금은` 을 제목의 `교부금` 과 맞춘다. 조사 차이로 떨어뜨리지 않는다."""
    assert strip_particle("교부금은") == "교부금"
    _, origin = verify_topic_label("교부금은 개편", "교부금 개편 추진")
    assert origin == "llm_shortened"


@pytest.mark.parametrize(
    "stem",
    ["vou_01_교육교부금", "vou_02_직무발명", "vou_03_종말시계", "vou_04_트로이카"],
)
def test_fallback_label_is_speakable(stem: str):
    """설계는 폴백을 "제목 원문"으로 적었으나 실기사 제목에 부제·인용·줄임표가 있다.

    앵커가 `다음은 … 소식입니다` 에 문장을 통째로 읽으면 방송이 깨진다.
    """
    article, _ = article_of(stem)
    label = shorten_title(article.title)

    assert label, "비어서는 안 된다"
    assert len(label) <= 20
    assert not any(ch in label for ch in "…?!,·\"'“”‘’"), f"방송에 못 쓰는 부호: {label!r}"
    assert "..." not in label
    # 자르기만 하므로 제목에 없는 단어가 들어갈 수 없다.
    assert verify_topic_label(label, article.title)[1] == "llm_shortened"


def test_empty_label_falls_back():
    _, origin = verify_topic_label("", "교부금 개편 추진")
    assert origin == "title_fallback"


# ── P2b 배치 ──────────────────────────────────────────────────────────


def run_outline(payload: dict, pairs: int = 3, stem: str = "vou_01_교육교부금"):
    article, ingest_report = article_of(stem)
    picked, _ = select(cards_from(article), article, pairs=pairs)
    provider = FakeProvider(
        model="fake-p2b", response=json.dumps(payload, ensure_ascii=False)
    )
    plan, report = outline(
        picked,
        pairs,
        provider,
        title=article.title,
        subheadings=ingest_report.subheadings,
    )
    return picked, plan, report, provider


def good_payload(picked_ids: list[str], pairs: int) -> dict:
    per = max(1, len(picked_ids) // pairs)
    beats = []
    for i in range(pairs):
        chunk = picked_ids[i * per : (i + 1) * per] or [picked_ids[-1]]
        beats.append(
            {"beat_id": f"B{i + 1:02d}", "fact_ids": chunk, "asks_about": chunk[:1], "focus": "초점"}
        )
    return {
        "topic_label": "교육교부금",
        "intro": {"fact_ids": picked_ids[:2], "focus": "소개"},
        "beats": beats,
    }


def test_outline_keeps_a_well_formed_plan():
    article, _ = article_of("vou_01_교육교부금")
    picked, _ = select(cards_from(article), article, pairs=3)
    ids = [c.fact_id for c in picked.cards]

    _, plan, report, _ = run_outline(good_payload(ids, 3))

    assert plan["pairs"] == 3
    assert [b["beat_id"] for b in plan["beats"]] == ["B01", "B02", "B03"]
    assert not report.intro_repaired
    assert not report.phantom_fact_ids
    assert report.beat_count_fixed is None


def test_intro_fact_ids_are_always_declared():
    """이게 이 단계의 핵심 산출물이다.

    선언이 없으면 J1이 헤드라인을 근거 없음으로 걸고, 그래서 인트로를 게이트에서
    빼게 되고, 그 상태로 잰 오탐률은 게이트를 조이는 순간 무효가 된다.
    """
    picked, plan, report, _ = run_outline({"intro": {}, "beats": []})

    assert plan["intro"]["fact_ids"], "비어 있으면 intro_strict 를 켤 수 없다"
    assert report.intro_repaired, "코드가 채웠다는 사실이 남아야 한다"
    assert set(plan["intro"]["fact_ids"]) <= {c.fact_id for c in picked.cards}


def test_phantom_fact_ids_are_recorded_not_passed_on():
    """없는 카드를 가리킨 선언을 그대로 두면 P3가 빈 근거로 쓴다."""
    picked, plan, report, _ = run_outline(
        {
            "intro": {"fact_ids": ["A01.F99"]},
            "beats": [{"fact_ids": ["A01.F01", "A01.F98"]}],
        }
    )
    assert sorted(report.phantom_fact_ids) == ["A01.F98", "A01.F99"]
    declared = {f for b in plan["beats"] for f in b["fact_ids"]} | set(plan["intro"]["fact_ids"])
    assert declared <= {c.fact_id for c in picked.cards}


def test_beat_count_is_fixed_to_the_budget():
    """모델이 한 beat만 내도 예산대로 맞춘다. 길이는 예산이 정한다."""
    _, plan, report, _ = run_outline(
        {"intro": {}, "beats": [{"fact_ids": ["A01.F01"], "focus": "전부"}]}, pairs=3
    )
    assert plan["pairs"] == 3
    assert report.beat_count_fixed == (1, 3)
    # 쪼갤 때 앞 beat에 몰리지 않아야 한다.
    sizes = [len(b["fact_ids"]) for b in plan["beats"]]
    assert max(sizes) - min(sizes) <= 2, sizes


def test_overflowing_beats_are_merged_not_dropped():
    article, _ = article_of("vou_01_교육교부금")
    picked, _ = select(cards_from(article), article, pairs=2)
    ids = [c.fact_id for c in picked.cards]
    _, plan, report, _ = run_outline(good_payload(ids, 4), pairs=2)

    assert plan["pairs"] == 2
    placed = [f for b in plan["beats"] for f in b["fact_ids"]]
    assert set(placed) == set(ids), "넘친 beat의 카드를 버리면 안 된다"


def test_every_selected_card_gets_placed():
    """고르고도 어디에도 안 들어간 카드는 P3가 쓸 수 없다 — 조용한 누락이다."""
    picked, plan, report, _ = run_outline(
        {"intro": {}, "beats": [{"fact_ids": ["A01.F01"]}]}, pairs=3
    )
    placed = {f for b in plan["beats"] for f in b["fact_ids"]}
    assert placed == {c.fact_id for c in picked.cards}
    assert report.reassigned


def test_a_card_is_not_used_in_two_beats():
    """같은 카드를 두 beat에서 다루면 같은 말을 두 번 한다."""
    _, plan, _, _ = run_outline(
        {
            "intro": {"fact_ids": ["A01.F01"]},
            "beats": [
                {"fact_ids": ["A01.F01", "A01.F02"]},
                {"fact_ids": ["A01.F01", "A01.F03"]},
            ],
        },
        pairs=2,
    )
    placed = [f for b in plan["beats"] for f in b["fact_ids"]]
    assert len(placed) == len(set(placed))


def test_asks_about_defaults_to_the_beat_cards():
    """ANSWER_LEAK 판정의 입력이다. 비면 판정할 것이 없어진다."""
    _, plan, _, _ = run_outline(
        {"intro": {"fact_ids": ["A01.F01"]}, "beats": [{"fact_ids": ["A01.F01", "A01.F02"]}]},
        pairs=1,
    )
    assert plan["beats"][0]["asks_about"] == ["A01.F01", "A01.F02"]


def test_asks_about_is_confined_to_the_beat():
    """다른 beat의 카드를 묻는다고 선언하면 ANSWER_LEAK 판정이 엉뚱한 쌍을 본다."""
    article, _ = article_of("vou_01_교육교부금")
    picked, _ = select(cards_from(article), article, pairs=2)
    ids = [c.fact_id for c in picked.cards]
    half = len(ids) // 2

    _, plan, _, _ = run_outline(
        {
            "intro": {"fact_ids": ids[:1]},
            "beats": [
                # 첫 beat이 두 번째 beat의 카드를 묻는다고 선언한다.
                {"fact_ids": ids[:half], "asks_about": [ids[-1]]},
                {"fact_ids": ids[half:], "asks_about": ids[half:]},
            ],
        },
        pairs=2,
    )
    assert plan["beats"][0]["asks_about"] == plan["beats"][0]["fact_ids"]
    assert ids[-1] not in plan["beats"][0]["asks_about"]


def test_prompt_shows_cards_and_subheadings():
    _, _, _, provider = run_outline({"intro": {}, "beats": []}, stem="vou_03_종말시계")
    prompt = provider.calls[0].prompt
    assert "[A01.F01]" in prompt
    assert provider.calls[0].json_mode


def test_outline_records_model_and_prompt_version():
    _, _, report, _ = run_outline({"intro": {}, "beats": []})
    assert report.model == "fake-p2b"
    assert report.prompt_digest


def test_outline_without_cards_fails_loudly():
    provider = FakeProvider(response="{}")
    with pytest.raises(ValueError, match="카드가 없어"):
        outline(FactSet(article_ref="A01"), 3, provider, title="제목")


# ── P2c 커버리지 ──────────────────────────────────────────────────────


def segment_declaring(fact_ids: list[str], *, headline_ids: list[str] | None = None) -> Segment:
    turns = [
        Turn(
            turn_uid="A01.T001",
            article_ref="A01",
            speaker="REPORTER",
            role="ANSWER",
            origin="P3",
            text="답변입니다.",
            fact_ids=fact_ids,
        )
    ]
    if headline_ids:
        turns.insert(
            0,
            Turn(
                turn_uid="A01.T000",
                article_ref="A01",
                speaker="ANCHOR",
                role="LEAD_Q",
                origin="P3",
                text="도입입니다.",
                parts=BridgeParts(
                    headline=Part(text="헤드라인", origin="P3", fact_ids=headline_ids),
                    question=Part(text="질문입니다?", origin="P3"),
                ),
            ),
        )
    return Segment(segment_id="S01", article_ref="A01", order=1, topic_label="교부금", turns=turns)


def three_cards() -> FactSet:
    return FactSet(
        article_ref="A01",
        cards=[
            FactCard(fact_id=f"A01.F0{i}", article_ref="A01", type="FACT", text=f"사실 {i}")
            for i in (1, 2, 3)
        ],
    )


def test_full_recall_passes():
    report = coverage(three_cards(), segment_declaring(["A01.F01", "A01.F02", "A01.F03"]))
    assert report.recall == 1.0
    assert report.passed()
    assert report.missing == []


def test_missing_card_is_caught():
    """J1과 방향이 반대다. J1은 이 누락을 볼 수 없다."""
    report = coverage(three_cards(), segment_declaring(["A01.F01"]))
    assert report.missing == ["A01.F02", "A01.F03"]
    assert report.recall == pytest.approx(1 / 3)
    assert not report.passed()


def test_phantom_reference_always_fails():
    """카드 집합에 없는 id를 대본이 선언했다 — 닫힌 세계가 뚫린 신호다."""
    declared = ["A01.F01", "A01.F02", "A01.F03", "A01.F99"]
    report = coverage(three_cards(), segment_declaring(declared))
    assert report.phantom == ["A01.F99"]
    assert not report.passed()


def test_headline_part_fact_ids_count_as_used():
    """BRIDGE_Q는 턴 하나이되 part마다 생성 주체가 다르다. part 선언도 봐야 한다."""
    report = coverage(
        three_cards(),
        segment_declaring(["A01.F02", "A01.F03"], headline_ids=["A01.F01"]),
    )
    assert report.missing == []
    assert report.passed()


def test_selection_drop_is_reported_separately():
    """예산·화자 상한으로 버린 것은 설계상 누락이다. P3의 잘못과 섞지 않는다."""
    selected = FactSet(article_ref="A01", cards=three_cards().cards[:2])
    report = coverage(selected, segment_declaring(["A01.F01", "A01.F02"]), all_cards=three_cards())
    assert report.passed()
    assert report.dropped_by_selection == ["A01.F03"]


def test_coverage_summary_reads_cleanly():
    report = coverage(three_cards(), segment_declaring(["A01.F01"]))
    assert "recall 33%" in report.summary()
    assert "누락 2장" in report.summary()
