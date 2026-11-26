"""문장 타임라인 — 재생 중인 문장을 화면에서 따라가기 위한 시각.

정확도 자체는 실측으로 잰다 (VOU 데모 raw take 6개, 경계 102개를 sherpa-onnx 토큰
시각과 대조: 글자 비율 어림만 쓰면 오차 중앙값 366~475 ms, 묵음에 맞추면 40~55 ms).
여기서는 그 계산이 지켜야 할 성질을 본다 — 묵음으로 옮기는가, 순서를 지키는가,
화면 글과 읽은 글이 달라도 짝이 맞는가, 클립을 넘어 시각이 이어지는가.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ax_podcast.contracts import EpisodeScript, Segment, Turn
from ax_podcast.tts import build_plan
from ax_podcast.tts.qwen import render
from ax_podcast.tts.timeline import (
    MIN_SILENCE_MS,
    build_timeline,
    find_silences,
    pair_sentences,
    place_sentences,
    speakable_weight,
)

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")

RATE = 24_000

# ── 배치 ─────────────────────────────────────────────────────────────


def test_weight_counts_syllables_not_spaces_or_punctuation():
    assert speakable_weight("첫 소식입니다.") == 6
    assert speakable_weight("네, 그럼") == 3 + 1.5


def test_boundary_moves_to_the_nearby_silence():
    # 두 문장, 같은 길이. 어림값은 1000 ms 인데 실제 숨은 1100~1400 ms 에 있다.
    placed = place_sentences([10, 10], 2000, [(1100, 1400)])
    (s0, e0, _), (s1, e1, a1) = placed
    assert (s0, e0) == (0, 1100)
    assert (s1, e1) == (1400, 2000)
    assert a1 is True


def test_edge_silence_trims_first_start_and_last_end():
    placed = place_sentences([10, 10], 2400, [(0, 200), (1150, 1450), (2200, 2400)])
    assert placed[0][0] == 200
    assert placed[0][2] is True  # 앞 묵음에서 시작이 정해졌다
    assert placed[-1][1] == 2200


def test_far_silence_is_not_used_and_boundary_is_marked_unaligned():
    placed = place_sentences([10, 10], 4000, [(3500, 3800)])
    assert placed[1][0] == 2000  # 어림값 그대로
    assert placed[1][2] is False


def test_boundaries_keep_order_and_each_silence_is_used_once():
    # 세 경계가 한 묵음 근처로 몰려도 같은 묵음을 두 번 쓰지 않는다.
    placed = place_sentences([5, 5, 5, 5], 4000, [(950, 1250), (1900, 2100), (2950, 3150)])
    starts = [s for s, _, _ in placed]
    assert starts == sorted(starts)
    assert starts[1:] == [1250, 2100, 3150]


def test_breath_inside_a_pause_does_not_split_it():
    # 실측: 문장 사이 숨 안의 숨소리(20~100 ms)가 묵음을 둘로 쪼갰고, 앞 조각 끝을
    # 문장 시작으로 잡아 0.4초 이르게 칠했다. 쪼개진 묵음은 하나로 본다.
    t = np.arange(int(RATE * 0.5)) / RATE
    tone = (0.2 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    breath = (0.2 * np.sin(2 * np.pi * 220 * t[: int(RATE * 0.06)])).astype("float32")
    quiet = np.zeros(int(RATE * 0.25), dtype="float32")
    wav = np.concatenate([tone, quiet, breath, quiet, tone])
    assert find_silences(wav, RATE) == [(500, 1060)]


def test_short_closure_inside_a_word_is_not_a_silence():
    t = np.arange(int(RATE * 0.5)) / RATE
    tone = (0.2 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    closure = np.zeros(int(RATE * 0.08), dtype="float32")
    assert find_silences(np.concatenate([tone, closure, tone]), RATE) == []


def test_single_sentence_spans_the_speech():
    assert place_sentences([7], 1500, [(0, 100), (1400, 1500)]) == [(100, 1400, True)]


def test_pairing_with_equal_counts_is_one_to_one():
    spoken = [(0, 900, True), (1200, 2000, True)]
    out = pair_sentences(["가 나.", "다 라."], spoken, [2, 2])
    assert [(t, s, e) for t, s, e, _ in out] == [("가 나.", 0, 900), ("다 라.", 1200, 2000)]


def test_pairing_when_normalization_split_a_sentence():
    # P5: `네, 그럼 첫 소식입니다.` → `네. 그럼 첫 소식입니다.` — 읽은 쪽이 한 문장 많다.
    shown = ["네, 그럼 첫 소식입니다.", "학교가 발표했습니다."]
    spoken_text = ["네.", "그럼 첫 소식입니다.", "학교가 발표했습니다."]
    spoken = [(0, 300, True), (500, 1700, True), (2000, 3200, True)]
    out = pair_sentences(shown, spoken, [speakable_weight(t) for t in spoken_text])
    assert [t for t, *_ in out] == shown
    assert (out[0][1], out[0][2]) == (0, 1700)
    assert (out[1][1], out[1][2]) == (2000, 3200)


# ── 에피소드 (render 를 거쳐) ─────────────────────────────────────────

MS_PER_SYLLABLE = 40
SENTENCE_GAP_MS = 300


class SentenceCloner:
    """문장마다 소리를 내고 문장 사이에 숨을 쉰다. 앞뒤에도 짧은 묵음이 있다."""

    device = "cpu"

    def __init__(self) -> None:
        self.texts: list[str] = []

    def synthesize(self, text: str, ref_audio: Path, *, speaker: str = ""):
        from ax_podcast.stages.fallback import sentences

        self.texts.append(text)
        t = np.arange(RATE) / RATE
        parts = [np.zeros(int(RATE * 0.1), dtype="float32")]
        for k, sentence in enumerate(sentences(text)):
            if k:
                parts.append(np.zeros(int(RATE * SENTENCE_GAP_MS / 1000), dtype="float32"))
            n = int(RATE * MS_PER_SYLLABLE * speakable_weight(sentence) / 1000)
            parts.append((0.2 * np.sin(2 * np.pi * 220 * t[:n])).astype("float32"))
        parts.append(np.zeros(int(RATE * 0.1), dtype="float32"))
        return np.concatenate(parts), RATE


def _turn(uid: str, text: str, role: str = "NEWS", ref: str | None = "A01") -> Turn:
    return Turn(turn_uid=uid, article_ref=ref, role=role, origin="P3", text=text)


def _script(opening: str, paragraphs: list[str], closing: str) -> EpisodeScript:
    return EpisodeScript(
        episode_id="E1",
        run_id="r1",
        opening=[_turn("X.OPEN.1", opening, role="OPENING", ref=None)],
        segments=[
            Segment(
                segment_id="S01",
                article_ref="A01",
                order=1,
                topic_label="그로우쿠",
                turns=[_turn(f"A01.P{i:02d}", p) for i, p in enumerate(paragraphs, start=1)],
            )
        ],
        closing=[_turn("X.CLOSE.1", closing, role="CLOSING", ref=None)],
    )


@pytest.fixture
def voices(tmp_path: Path) -> dict[str, str]:
    path = tmp_path / "announcer.wav"
    sf.write(str(path), np.zeros(int(16_000 * 0.3), dtype="float32"), 16_000)
    return {"ANNOUNCER": str(path)}


def test_render_records_where_each_clip_sits_in_the_episode(tmp_path, voices):
    script = _script(
        "안녕하세요.", ["첫 문단입니다. 둘째 문장입니다.", "셋째 문단입니다."], "끝입니다."
    )
    plan = build_plan(script, voices)
    result = render(plan, tmp_path, cloner=SentenceCloner())

    assert [c.clip_id for c in result.clip_audio] == [c.clip_id for c in plan.clips]
    for prev, clip, nxt in zip(result.clip_audio, plan.clips, result.clip_audio[1:]):
        assert nxt.offset_ms == pytest.approx(
            prev.offset_ms + prev.duration_ms + clip.pause_ms, abs=1
        )
    episode, rate = sf.read(str(result.episode_path))
    last = result.clip_audio[-1]
    assert last.offset_ms + last.duration_ms == pytest.approx(len(episode) * 1000 / rate, abs=60)


def test_timeline_follows_sentences_across_clips(tmp_path, voices):
    # 화면 글(P4)과 읽은 글(P5)이 다르다: `1학기` → `일 학기`.
    shown = _script(
        "안녕하세요. 오늘의 소식입니다.",
        [
            "그로우쿠가 내년 1학기부터 도입될 예정입니다. 학생들의 활동을 관리합니다.",
            "추진단이 밝혔습니다.",
        ],
        "감사합니다.",
    )
    spoken = _script(
        "안녕하세요. 오늘의 소식입니다.",
        [
            "그로우쿠가 내년 일 학기부터 도입될 예정입니다. 학생들의 활동을 관리합니다.",
            "추진단이 밝혔습니다.",
        ],
        "감사합니다.",
    )
    plan = build_plan(spoken, voices)
    result = render(plan, tmp_path, cloner=SentenceCloner())
    timeline = build_timeline(plan, result.clip_audio, spoken, shown=shown)

    texts = [s.text for s in timeline.sentences]
    assert texts == [
        "안녕하세요.",
        "오늘의 소식입니다.",
        "그로우쿠가 내년 1학기부터 도입될 예정입니다.",
        "학생들의 활동을 관리합니다.",
        "추진단이 밝혔습니다.",
        "감사합니다.",
    ]
    assert all(s.aligned for s in timeline.sentences)

    # 시각은 겹치지 않고 앞으로만 간다.
    for a, b in zip(timeline.sentences, timeline.sentences[1:]):
        assert a.start_ms < a.end_ms <= b.start_ms

    # 합성기가 낸 소리와 맞는다: 클립 앞 묵음 100 ms, 문장 사이 숨 300 ms.
    first, second = timeline.sentences[0], timeline.sentences[1]
    assert first.start_ms == pytest.approx(100, abs=10)
    assert second.start_ms - first.end_ms == pytest.approx(SENTENCE_GAP_MS, abs=20)
    assert first.end_ms - first.start_ms == pytest.approx(
        MS_PER_SYLLABLE * speakable_weight("안녕하세요."), abs=20
    )

    data = timeline.to_json()
    assert data["version"] == 1
    assert data["duration_ms"] >= timeline.sentences[-1].end_ms
    assert [s["index"] for s in data["sentences"]] == list(range(len(texts)))
    assert data["sentences"][2]["turn_uid"] == "A01.P01"
    assert data["sentences"][2]["article_ref"] == "A01"


def test_min_silence_is_long_enough_to_skip_stop_closures():
    # 파열음 앞 폐쇄 구간(50~100 ms)을 경계로 잡으면 문장 한가운데서 끊긴다.
    assert MIN_SILENCE_MS > 100
