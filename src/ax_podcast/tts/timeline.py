"""문장 타임라인 — 재생 중인 문장을 화면에서 따라가기 위한 시작·종료 시각.

프런트엔드는 오디오를 틀면서 지금 읽고 있는 문장에 형광펜을 칠한다. 그러려면 문장마다
에피소드 안의 시작·종료 시각(ms)이 있어야 한다. `tts/timeline.json` 이 그것이다.

어디까지가 정확한가
------------------
**클립 경계는 정확하다.** 에피소드는 클립과 묵음을 이어 붙인 것이고(`qwen.render`),
음량 보정은 길이를 바꾸지 않는다. 샘플 수를 더하면 끝이다.

**클립 안의 문장 경계는 추정이다.** 클립은 문단 하나를 통째로 합성한 것이라
(`plan.py` — 문장마다 쪼개면 억양이 끊긴다) 모델이 문장 경계를 알려주지 않는다.
그래서 두 단계로 찾는다.

  1. 글자 수 비율로 경계를 어림한다. 한국어 낭독은 음절당 시간이 고르다
  2. 어림값 가까이에 있는 **묵음**으로 옮긴다. 문장 끝에서는 모델이 숨을 쉰다

묵음을 못 찾은 경계는 어림값 그대로 두고 `aligned: false` 로 표시한다. 숨기지 않는다.

무엇을 보여주는가
----------------
타이밍은 **읽은 글**(P5 이후)로 잡고, 화면에는 **쓴 글**(P5 이전)을 보여준다.
P5 는 `1학기` 를 `일 학기` 로 바꾸는데, 화면에 `일 학기` 가 뜨면 안 된다.
둘은 `turn_uid` 로 맞춘다. P5 가 `네, ` 를 `네. ` 로 바꿔 문장 수가 달라질 수 있으므로
턴 안의 문장은 글자 비율이 가장 가까운 경계끼리 짝짓는다.

이 모듈의 배치 함수는 오디오 라이브러리를 import하지 않는다. 묵음 찾기만 numpy 가 필요하다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..contracts import EpisodeScript, Turn
from ..stages.fallback import sentences as split_sentences
from .plan import TTSPlan

TIMELINE_VERSION = 1

#: 묵음 판정. 10 ms 프레임 RMS 가 클립의 말소리 수준보다 이만큼 낮으면 묵음이다.
FRAME_MS = 10
SILENCE_BELOW_SPEECH_DB = 30.0
#: 이보다 짧은 묵음은 경계 후보가 아니다. 파열음 앞의 폐쇄 구간이 50~100 ms 다.
MIN_SILENCE_MS = 120
#: 숨 사이에 낀 이보다 짧은 소리는 숨소리·잡음으로 보고 앞뒤 묵음을 하나로 합친다.
#: 실측에서 문장 사이 숨이 20~100 ms 짜리 숨소리로 쪼개져, 앞 조각 끝을 문장 시작으로
#: 잡으면 0.4초 이르게 칠해졌다 (VOU 데모 경계 102개 중 3개).
BLIP_MS = 120
#: 클립 맨 앞·맨 뒤에서 이만큼 안쪽에서 시작·끝나는 묵음은 가장자리 묵음이다 (첫 프레임의 딸깍 소리).
EDGE_MS = 50

#: 어림값에서 이보다 먼 묵음으로는 옮기지 않는다 — 문장 길이에 비례하되 하한·상한이 있다.
SNAP_MIN_MS = 500
SNAP_MAX_MS = 2500
SNAP_SENTENCE_SHARE = 0.4

#: 말소리 길이를 셀 때 문장부호·공백은 빼고, 쉼표는 짧은 쉼으로 센다.
_SPEAKABLE = re.compile(r"[^\s.,!?…·\"'“”‘’()\[\]]")
COMMA_WEIGHT = 1.5


@dataclass
class ClipAudio:
    """클립 하나의 소리 사실. `qwen.render` 가 남긴다."""

    clip_id: str
    offset_ms: int
    duration_ms: int
    #: 클립 기준 묵음 구간 (ms). 앞뒤 가장자리 묵음도 포함한다.
    silences: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class SentenceSpan:
    text: str
    start_ms: int
    end_ms: int
    turn_uid: str
    clip_id: str
    article_ref: str | None
    role: str
    aligned: bool

    def to_json(self, index: int) -> dict:
        return {
            "index": index,
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "turn_uid": self.turn_uid,
            "article_ref": self.article_ref,
            "role": self.role,
            "clip_id": self.clip_id,
            "aligned": self.aligned,
        }


@dataclass
class Timeline:
    episode_id: str
    duration_ms: int
    sentences: list[SentenceSpan] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def aligned_ratio(self) -> float:
        """묵음에 맞춘 경계의 비율. 첫 문장의 시작은 클립 앞 묵음이라 늘 맞는다."""
        if not self.sentences:
            return 0.0
        return sum(s.aligned for s in self.sentences) / len(self.sentences)

    def to_json(self) -> dict:
        return {
            "version": TIMELINE_VERSION,
            "episode_id": self.episode_id,
            "duration_ms": self.duration_ms,
            "sentences": [s.to_json(i) for i, s in enumerate(self.sentences)],
            "warnings": self.warnings,
        }

    def summary(self) -> str:
        return f"문장 {len(self.sentences)}개 · 묵음 정렬 {self.aligned_ratio:.0%}"


# ── 소리 ─────────────────────────────────────────────────────────────


def find_silences(wav, rate: int) -> list[tuple[int, int]]:
    """묵음 구간 (ms). 말소리 수준은 클립마다 잰다 — 클립마다 생성 음량이 다르다."""
    import numpy as np

    wav = np.asarray(wav, dtype="float32").reshape(-1)
    hop = max(1, int(rate * FRAME_MS / 1000))
    frames = len(wav) // hop
    if frames == 0:
        return [(0, round(len(wav) * 1000 / rate))] if len(wav) else []

    power = (wav[: frames * hop].reshape(frames, hop) ** 2).mean(axis=1)
    db = 10.0 * np.log10(power + 1e-12)
    speech = float(np.percentile(db, 90))
    quiet = db < speech - SILENCE_BELOW_SPEECH_DB

    total_ms = round(len(wav) * 1000 / rate)
    runs: list[list[int]] = []
    i = 0
    while i < frames:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < frames and quiet[j]:
            j += 1
        start, end = i * FRAME_MS, total_ms if j == frames else j * FRAME_MS
        if runs and start - runs[-1][1] <= BLIP_MS:
            runs[-1][1] = end  # 숨소리 하나로 쪼개진 묵음
        else:
            runs.append([start, end])
        i = j

    return [
        (start, end)
        for start, end in runs
        if start <= EDGE_MS or end >= total_ms - EDGE_MS or end - start >= MIN_SILENCE_MS
    ]


# ── 배치 ─────────────────────────────────────────────────────────────


def speakable_weight(text: str) -> float:
    """말하는 데 드는 시간의 어림. 음절 수 + 쉼표의 짧은 쉼."""
    return len(_SPEAKABLE.findall(text)) + COMMA_WEIGHT * text.count(",")


def place_sentences(
    weights: list[float], duration_ms: int, silences: list[tuple[int, int]]
) -> list[tuple[int, int, bool]]:
    """클립 하나 안에서 문장마다 (시작, 종료, 묵음에 맞췄는가). 클립 기준 ms.

    경계 k (문장 k 와 k+1 사이)를 묵음 하나에 짝짓는다. 순서를 지키면서 어림값과의
    거리 합이 가장 작은 짝을 동적 계획법으로 고른다. 짝이 없는 경계는 어림값에 둔다.
    """
    n = len(weights)
    if n == 0:
        return []

    led = bool(silences) and silences[0][0] <= EDGE_MS
    head = silences[0][1] if led else 0
    tail = (
        silences[-1][0]
        if silences and silences[-1][1] >= duration_ms - EDGE_MS and silences[-1][0] > head
        else duration_ms
    )
    if tail <= head:
        head, tail = 0, duration_ms
    inner = [(s, e) for s, e in silences if s > head and e < tail]

    total = sum(weights) or float(n)
    span = tail - head
    shares = [(w or total / n) / total * span for w in weights]
    estimates: list[float] = []
    acc = float(head)
    for share in shares[:-1]:
        acc += share
        estimates.append(acc)

    tolerances = [
        min(SNAP_MAX_MS, max(SNAP_MIN_MS, SNAP_SENTENCE_SHARE * min(shares[k], shares[k + 1])))
        for k in range(n - 1)
    ]
    chosen = _match(estimates, tolerances, inner)

    starts = [head]
    ends: list[int] = []
    aligned = [led]
    for k, est in enumerate(estimates):
        gap = chosen[k]
        if gap is None:
            ends.append(round(est))
            starts.append(round(est))
            aligned.append(False)
        else:
            ends.append(inner[gap][0])
            starts.append(inner[gap][1])
            aligned.append(True)
    ends.append(tail)
    return [(s, max(s, e), a) for s, e, a in zip(starts, ends, aligned)]


def _match(
    estimates: list[float], tolerances: list[float], gaps: list[tuple[int, int]]
) -> list[int | None]:
    """경계 → 묵음 번호. 순서 보존, 묵음 하나는 경계 하나에만.

    비용은 어림값에서 묵음 가운데까지의 거리를 허용치로 나눈 것. 짝을 짓지 않으면 1.

    묵음 길이로 문장 끝을 가려내지 않는다. 실측에서 문장 끝 숨은 중앙값 720 ms, 쉼표 쉼은
    320 ms 로 겹치고, 길수록 가산점을 줘 봐도(0~1.0) 경계 102개의 결과가 같았다.
    """
    k_n, g_n = len(estimates), len(gaps)
    inf = float("inf")
    # cost[k][g] = 경계 0..k-1 을 묵음 0..g-1 안에서 배치한 최소 비용
    cost = [[inf] * (g_n + 1) for _ in range(k_n + 1)]
    back: list[list[tuple[int, int, int | None] | None]] = [
        [None] * (g_n + 1) for _ in range(k_n + 1)
    ]
    for g in range(g_n + 1):
        cost[0][g] = 0.0
    for k in range(1, k_n + 1):
        est, tol = estimates[k - 1], tolerances[k - 1]
        for g in range(g_n + 1):
            # 경계 k-1 을 비워둔다
            best, how = cost[k - 1][g] + 1.0, (k - 1, g, None)
            # 묵음 g 를 쓰지 않는다
            if g > 0 and cost[k][g - 1] < best:
                best, how = cost[k][g - 1], (k, g - 1, -1)
            # 경계 k-1 을 묵음 g-1 에 짝짓는다
            if g > 0:
                s, e = gaps[g - 1]
                distance = abs((s + e) / 2 - est)
                if distance <= tol:
                    c = cost[k - 1][g - 1] + distance / tol
                    if c < best:
                        best, how = c, (k - 1, g - 1, g - 1)
            cost[k][g], back[k][g] = best, how

    out: list[int | None] = [None] * k_n
    k, g = k_n, g_n
    while k > 0:
        step = back[k][g]
        assert step is not None
        pk, pg, gap = step
        if gap is not None and gap >= 0:
            out[k - 1] = gap
        k, g = pk, pg
    return out


def pair_sentences(
    shown: list[str], spoken: list[tuple[int, int, bool]], spoken_weights: list[float]
) -> list[tuple[str, int, int, bool]]:
    """턴 하나의 화면 문장에 읽은 문장의 시각을 붙인다.

    수가 같으면 차례대로. 다르면 화면 문장 경계마다 글자 비율이 가장 가까운 읽은 문장
    경계를 고른다 — P5 가 `네, ` 를 `네. ` 로 바꾸면 읽은 쪽이 한 문장 많다.
    """
    if not shown or not spoken:
        return []
    if len(shown) == len(spoken):
        return [(t, s, e, a) for t, (s, e, a) in zip(shown, spoken)]

    def fractions(ws: list[float]) -> list[float]:
        total = sum(ws) or 1.0
        acc, out = 0.0, []
        for w in ws[:-1]:
            acc += w
            out.append(acc / total)
        return out

    shown_cut = fractions([speakable_weight(t) or 1.0 for t in shown])
    spoken_cut = fractions(spoken_weights)
    start, end = spoken[0][0], spoken[-1][1]

    bounds: list[tuple[int, int, bool]] = []  # (앞 문장 끝, 뒤 문장 시작, 맞춤)
    used = -1
    for f in shown_cut:
        candidates = [j for j in range(used + 1, len(spoken_cut))]
        if candidates:
            j = min(candidates, key=lambda j: abs(spoken_cut[j] - f))
            used = j
            bounds.append((spoken[j][1], spoken[j + 1][0], spoken[j + 1][2]))
        else:
            t = round(start + f * (end - start))
            bounds.append((t, t, False))

    out: list[tuple[str, int, int, bool]] = []
    prev_start, prev_aligned = start, spoken[0][2]
    for text, (b_end, b_start, b_aligned) in zip(shown, bounds):
        out.append((text, prev_start, max(prev_start, b_end), prev_aligned))
        prev_start, prev_aligned = b_start, b_aligned
    out.append((shown[-1], prev_start, max(prev_start, end), prev_aligned))
    return out


def build_timeline(
    plan: TTSPlan,
    clips: list[ClipAudio],
    spoken: EpisodeScript,
    shown: EpisodeScript | None = None,
) -> Timeline:
    """에피소드의 문장 타임라인. `spoken` 은 TTS 가 읽은 대본(P5), `shown` 은 화면용(P4)."""
    spoken_turns = {t.turn_uid: t for t in spoken.all_turns()}
    shown_turns = {t.turn_uid: t for t in (shown or spoken).all_turns()}
    duration = max((c.offset_ms + c.duration_ms for c in clips), default=0)
    timeline = Timeline(episode_id=plan.episode_id, duration_ms=duration)

    audio = {c.clip_id: c for c in clips}
    for clip in plan.clips:
        sound = audio.get(clip.clip_id)
        if sound is None:
            timeline.warnings.append(f"{clip.clip_id}: 소리 정보가 없어 건너뜀")
            continue

        turns: list[tuple[Turn, list[str]]] = []
        for uid in clip.turn_uids:
            turn = spoken_turns.get(uid)
            if turn is not None and turn.text.strip():
                turns.append((turn, split_sentences(turn.text.strip())))
        flat = [s for _, ss in turns for s in ss]
        weights = [speakable_weight(s) or 1.0 for s in flat]
        placed = place_sentences(weights, sound.duration_ms, sound.silences)

        cursor = 0
        for turn, spoken_sentences in turns:
            count = len(spoken_sentences)
            own = placed[cursor : cursor + count]
            own_weights = weights[cursor : cursor + count]
            cursor += count

            display = shown_turns.get(turn.turn_uid, turn)
            shown_sentences = split_sentences(display.text.strip()) or spoken_sentences
            for text, start, end, aligned in pair_sentences(shown_sentences, own, own_weights):
                timeline.sentences.append(
                    SentenceSpan(
                        text=text,
                        start_ms=sound.offset_ms + start,
                        end_ms=sound.offset_ms + end,
                        turn_uid=turn.turn_uid,
                        clip_id=clip.clip_id,
                        article_ref=turn.article_ref,
                        role=turn.role,
                        aligned=aligned,
                    )
                )
    return timeline
