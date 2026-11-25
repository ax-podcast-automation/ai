"""TTS 실행 계획 — 문단 = 클립, 묵음은 경계 종류별 (설계안 §2-4).

자연스러움은 모델 설정보다 **넘기는 단위**가 더 크게 좌우한다. 실측에서 나온 것이다.

    문장마다 쪼개 생성  → 모델이 문맥을 타지 못해 억양이 뚝뚝 끊긴다
    2~3분을 한 번에     → 장문 드리프트·조기 종료 (1인 낭독은 화자 묶음이 전체가 된다)
    문장 끝마다 묵음    → 더 끊긴다. 묵음은 클립 경계에만

그 계획이 맞는지는 소리를 만들지 않고도 확인할 수 있어야 한다. 이 테스트는 오디오
라이브러리를 import하지 않는다.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ax_podcast.contracts import EpisodeScript, Segment, Turn
from ax_podcast.tts import PAUSE_MS, build_plan
from ax_podcast.tts.plan import REF_CHANNELS, REF_SAMPLE_RATE

VOICES = {"ANNOUNCER": "refs/announcer.wav"}
LAYOUT = Path(__file__).parent / "fixtures" / "vou_demo_layout.json"


def news(uid: str, text: str) -> Turn:
    return Turn(turn_uid=uid, article_ref=uid.split(".")[0], role="NEWS", origin="P3", text=text)


def template(uid: str, role: str, text: str, ref: str | None = None) -> Turn:
    return Turn(turn_uid=uid, article_ref=ref, role=role, origin="template", text=text)  # type: ignore[arg-type]


def episode(
    paragraphs: list[int], *, opening: str = "오프닝입니다.", closing: str = "클로징입니다."
) -> EpisodeScript:
    """기사마다 문단 수를 받아 조립된 대본을 만든다. 전환 멘트는 P4 처럼 꼭지 앞에."""
    count = len(paragraphs)
    words = ["첫 번째 소식입니다.", *(["다음 소식입니다."] * max(0, count - 2)), "마지막 소식입니다."]
    segments = []
    for index, n in enumerate(paragraphs, start=1):
        ref = f"A{index:02d}"
        turns = [
            news(f"{ref}.P{p:02d}", f"{ref} 문단 {p}입니다. 두 문장째입니다.") for p in range(1, n + 1)
        ]
        if count > 1:
            turns.insert(0, template(f"X.TR.{ref}", "TRANSITION", words[index - 1], ref))
        segments.append(
            Segment(
                segment_id=f"S{index:02d}", article_ref=ref, order=index, topic_label="라벨", turns=turns
            )
        )
    return EpisodeScript(
        episode_id="E1",
        run_id="r1",
        opening=[template("X.OPEN.1", "OPENING", opening)] if opening else [],
        segments=segments,
        closing=[template("X.CLOSE.1", "CLOSING", closing)] if closing else [],
    )


# ── 단위 — 문장이 아니라 문단 ────────────────────────────────────────


def test_one_clip_per_paragraph():
    plan = build_plan(episode([2, 2, 2]), VOICES)
    assert [c.kind for c in plan.clips] == ["OPENING", *["NEWS"] * 6, "CLOSING"]


def test_multi_sentence_paragraph_stays_one_clip():
    """쪼개서 생성하고 이어 붙이면 억양이 끊긴다. 문단을 통째로 넘긴다."""
    plan = build_plan(episode([1]), VOICES)
    assert plan.clips[1].text.count(".") == 2
    assert plan.clips[1].turn_uids == ["A01.P01"]


def test_transition_is_read_with_the_first_paragraph():
    """짧은 전환 멘트를 따로 생성하면 억양이 튄다. 데모처럼 첫 문단 앞에 붙인다."""
    plan = build_plan(episode([2, 1]), VOICES)
    first = plan.clips[1]
    assert first.turn_uids == ["X.TR.A01", "A01.P01"]
    assert first.text.startswith("첫 번째 소식입니다. A01 문단 1입니다.")
    assert plan.clips[2].turn_uids == ["A01.P02"]
    assert plan.clips[3].text.startswith("마지막 소식입니다.")


def test_opening_and_closing_are_their_own_clips():
    plan = build_plan(episode([1, 1]), VOICES)
    assert plan.clips[0].clip_id == "01_opening"
    assert plan.clips[-1].clip_id == f"{len(plan.clips):02d}_closing"


def test_clip_ids_are_ordered_and_name_the_paragraph():
    plan = build_plan(episode([2, 1]), VOICES)
    assert [c.clip_id for c in plan.clips] == [
        "01_opening",
        "02_a01_p01",
        "03_a01_p02",
        "04_a02_p01",
        "05_closing",
    ]


def test_empty_paragraphs_are_skipped():
    script = episode([2])
    script.segments[0].turns[1] = script.segments[0].turns[1].model_copy(update={"text": "   "})
    plan = build_plan(script, VOICES)
    assert plan.calls == 3


def test_empty_script_is_reported():
    plan = build_plan(EpisodeScript(episode_id="E1", run_id="r1"), VOICES)
    assert plan.calls == 0
    assert any("읽을 내용이 없습니다" in w for w in plan.warnings)


# ── 묵음 — 경계 종류별 ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("index", "boundary"),
    [(0, "after_opening"), (1, "within_article"), (2, "between_articles"), (4, "before_closing")],
)
def test_pause_depends_on_the_boundary(index: int, boundary: str):
    plan = build_plan(episode([2, 2]), VOICES)
    assert plan.clips[index].pause_ms == PAUSE_MS[boundary]


def test_last_clip_has_no_trailing_silence():
    """끝나고 숨 쉬지 않는다."""
    plan = build_plan(episode([2, 2]), VOICES)
    assert plan.clips[-1].pause_ms == 0


def test_pause_is_configurable():
    plan = build_plan(episode([2, 2]), VOICES, pause_ms={"within_article": 300})
    assert plan.clips[1].pause_ms == 300
    assert plan.clips[0].pause_ms == PAUSE_MS["after_opening"]


def test_demo_pause_values_are_the_default():
    """VOU 데모 값이다. 감으로 정한 초기값이고 레퍼런스 실측 전이다."""
    assert PAUSE_MS == {
        "after_opening": 900,
        "within_article": 500,
        "between_articles": 1000,
        "before_closing": 1000,
    }


def test_clip_layout_matches_the_vou_demo():
    """수기 데모(3건 × 2문단)와 같은 클립 구성·같은 묵음이어야 "사람 vs 파이프라인"을
    같은 조건으로 나란히 들을 수 있다 (설계안 §4 7단계)."""
    demo = json.loads(LAYOUT.read_text(encoding="utf-8"))
    plan = build_plan(episode([2, 2, 2]), VOICES, pause_ms=demo["pause_ms"])

    def shape(kind: str, article: str | None) -> tuple[str, int | None]:
        index = int(article.strip("A")) if article else None
        return ("NEWS" if kind == "BODY" else kind, index)

    expected = [(*shape(c["kind"], c["article"]), c["pause_after_ms"]) for c in demo["clips"]]
    got = [(*shape(c.kind, c.article_ref), c.pause_ms) for c in plan.clips]
    assert got == expected


# ── 읽을 수 없는 것이 남았는지 ───────────────────────────────────────


def single(text: str) -> EpisodeScript:
    segment = Segment(
        segment_id="S01", article_ref="A01", order=1, topic_label="라벨", turns=[news("A01.P01", text)]
    )
    return EpisodeScript(episode_id="E1", run_id="r1", segments=[segment])


def test_leftover_hanja_is_warned_not_blocked():
    """소리를 만들지 못하는 것보다 어색하게 읽는 편이 낫다. 다만 알아야 한다."""
    plan = build_plan(single("當局의 발표입니다."), VOICES)
    assert any("한자" in w for w in plan.warnings)
    assert plan.calls == 1


def test_leftover_english_is_warned():
    plan = build_plan(single("GDDR7 사양입니다."), VOICES)
    assert any("영문" in w for w in plan.warnings)


def test_leftover_symbols_are_warned():
    plan = build_plan(single("20.7% 입니다."), VOICES)
    assert any("기호" in w for w in plan.warnings)


def test_normalized_text_produces_no_warnings():
    """P5a를 거친 문장은 경고가 없어야 한다."""
    from ax_podcast.stages.p5_normalize import normalize_numbers

    raw = "GDP는 20.7% 늘었고 1,200kg 규모입니다. 고운위(고황대회운영위원회)가 밝혔습니다."
    plan = build_plan(single(normalize_numbers(raw)), VOICES)
    assert plan.warnings == [], plan.warnings


def test_missing_voice_is_warned_once():
    plan = build_plan(episode([2, 2]), {})
    assert plan.warnings.count("ANNOUNCER 참조 음성이 없습니다") == 1


# ── 길이 예상 ─────────────────────────────────────────────────────────


def test_duration_includes_pauses():
    plan = build_plan(episode([2, 2]), VOICES)
    speech = sum(c.seconds for c in plan.clips)
    assert plan.seconds - speech == pytest.approx(sum(c.pause_ms for c in plan.clips) / 1000)


def test_summary_reads_cleanly():
    plan = build_plan(episode([2, 2]), VOICES)
    summary = plan.summary()
    assert "6회 호출" in summary
    assert "분" in summary and "초" in summary


# ── 참조 오디오 규격 ─────────────────────────────────────────────────


def test_reference_audio_spec_matches_the_measurement():
    """스테레오를 그대로 넣으면 음질이 깨진다. 16kHz 모노로 변환해서 넣는다."""
    assert (REF_SAMPLE_RATE, REF_CHANNELS) == (16_000, 1)


def test_plan_does_not_import_audio_libraries():
    """대본까지의 모든 단계는 오디오 라이브러리 없이 검증되어야 한다."""
    import ax_podcast.tts.plan as module

    source = module.__file__
    assert source
    with open(source, encoding="utf-8") as handle:
        body = handle.read()
    for banned in ("import torch", "from pydub", "import soundfile", "qwen_tts"):
        assert banned not in body, banned
