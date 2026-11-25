"""P2 — 아웃라인.

  P2a  결정론적 코드 필터 — salience 집계 + MMR 다양성 + 화자 상한
  P2b  LLM 배치 — 어느 카드를 어느 문단에서 다루는가. 첫 문단이 리드
  P2c  커버리지 검증 — 카드→대본 방향의 누락·phantom 검사

J1이 대본→카드(precision)를 보고, P2c가 카드→대본(recall)을 본다.
한 판정자에게 두 방향을 시키면 둘 다 흐려진다.

압축이 이 단계의 실제 문제다
---------------------------
실기사 4건 전부가 최대 꼭지 예산보다 길다. 종말시계는 낭독만 8분으로 목표
에피소드 전체보다 길다. 즉 P2는 "모자란 걸 늘리는" 단계가 아니라 **버릴 것을
고르는** 단계이고, 버린 것이 무엇인지 리포트로 남아야 한다.

화자 상한이 같은 이유로 필요하다. 종말시계에 화자가 12명인데 5분 꼭지에
12명 풀네임 소개는 불가능하다.

왜 P2a에 임베딩 모델을 쓰지 않는가
---------------------------------
`legacy/selection/mmr.py` 는 SBERT 임베딩으로 중복을 쟀다. 여기서는 기본값을
**글자 bigram 자카드**로 둔다.

  - P2a는 설계상 "결정론적 코드 필터"다. 임베딩 모델을 넣으면 그 성격이 깨진다
  - 카드 10~30장 규모에서 어휘 중복만으로도 같은 주제 카드가 충분히 걸린다
  - 모델을 하나 더 깔면 체크포인트 없는 환경에서 P2까지 같이 멈춘다

임베딩이 필요하면 `selection.similarity: embedding` 으로 켠다. 끌 수 있게
남겨두는 것이 핵심이고, 기본값이 네트워크·체크포인트를 요구하지 않는 것이 핵심이다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .. import prompts
from ..config import SelectionConfig
from ..contracts import Article, FactCard, FactSet, Segment
from ..providers import LLMProvider, LLMRequest
from ..text import budget
from ..text.jsonish import parse_object

#: 조사. topic_label 어절을 제목과 대조할 때 뒤에서 뗀다.
PARTICLES = ("으로", "에서", "이라", "라는", "은", "는", "이", "가", "을", "를", "의", "도", "에", "로", "와", "과")

#: 유사도 계산 전에 지우는 것. 표기 차이를 중복으로 세지 않는다.
NON_CONTENT = re.compile(r"[\s\d.,%·\"'“”‘’()\[\]]+")


# ── P2a 선택 ──────────────────────────────────────────────────────────


@dataclass
class SelectionReport:
    """무엇을 골랐고 무엇을 왜 버렸는가.

    버린 것이 조용히 사라지면 "자료가 담은 만큼만 말한다"가 거짓이 된다.
    """

    article_ref: str
    total: int = 0
    selected: int = 0
    #: 예산이 허용하는 장수를 넘어 버린 카드.
    dropped_by_budget: list[str] = field(default_factory=list)
    #: 화자 상한 때문에 버린 카드. (fact_id, speaker)
    dropped_by_speaker_cap: list[tuple[str, str]] = field(default_factory=list)
    #: salience 가 없어 원문 순서로 점수를 매긴 경우.
    salience_fallback: bool = False
    speakers: list[str] = field(default_factory=list)
    #: 기사 첫 문장(리드)에서 나온 카드. 점수와 무관하게 고르고, 첫 문단에 둔다.
    lead: list[str] = field(default_factory=list)

    @property
    def compression(self) -> float:
        """고른 비율. 0.2면 80%를 버렸다는 뜻이다."""
        return self.selected / self.total if self.total else 1.0


def card_scores(facts: FactSet, article: Article) -> tuple[dict[str, float], bool]:
    """카드별 중요도. 근거 문장의 salience 중 가장 높은 값을 쓴다.

    카드 하나가 여러 문장에 걸치면, 그중 가장 중요한 문장만큼 중요하다고 본다.
    평균을 쓰면 긴 카드가 부당하게 깎인다.

    salience 가 없으면(P1a를 건너뛴 환경) **원문 순서**로 대체한다. 한국어 뉴스는
    두괄식이라 앞 문장이 대체로 중요하다. 완전한 폴백이지만 무작위보다 낫고,
    폴백을 썼다는 사실이 리포트에 남는다.

    Returns:
        (fact_id → 점수, 폴백을 썼는가)
    """
    salience = {u.unit_id: u.salience for u in article.units}
    order = {u.unit_id: u.order for u in article.units}
    total = len(article.units) or 1
    has_salience = any(v is not None for v in salience.values())

    scores: dict[str, float] = {}
    for card in facts.cards:
        values = [salience[u] for u in card.source_unit_ids if salience.get(u) is not None]
        if values:
            scores[card.fact_id] = max(values)
            continue
        positions = [order[u] for u in card.source_unit_ids if u in order]
        first = min(positions) if positions else total
        # 두괄식 폴백. 1번 문장이 1.0, 마지막 문장이 0에 가깝다.
        scores[card.fact_id] = round(1.0 - (first - 1) / total, 4)

    return scores, not has_salience


def lead_fact_ids(facts: FactSet, article: Article) -> list[str]:
    """기사 첫 문장(리드)에서 나온 카드. 첫 문장이 카드가 되지 않았으면 비어 있다."""
    if not article.units:
        return []
    first = min(article.units, key=lambda u: u.order).unit_id
    return [c.fact_id for c in facts.cards if first in c.source_unit_ids]


def normalize_for_similarity(text: str) -> str:
    """유사도 비교용. 숫자와 부호를 지운다 — 숫자가 같다고 같은 주제가 아니다."""
    return NON_CONTENT.sub("", text)


def bigrams(text: str) -> set[str]:
    norm = normalize_for_similarity(text)
    return {norm[i : i + 2] for i in range(len(norm) - 1)} or {norm}


def lexical_similarity(a: str, b: str) -> float:
    """글자 bigram 자카드. 결정론이고 의존성이 없다."""
    x, y = bigrams(a), bigrams(b)
    if not x or not y:
        return 0.0
    return len(x & y) / len(x | y)


def select_mmr(
    cards: list[FactCard],
    scores: dict[str, float],
    count: int,
    *,
    lam: float = 0.6,
    similarity=lexical_similarity,
) -> list[FactCard]:
    """중요도와 다양성을 함께 본다.

    첫 장은 가장 중요한 카드. 이후에는 `lam * 중요도 - (1 - lam) * 기존선택과의최대유사도`.
    같은 내용을 두 번 고르면 꼭지가 제자리를 돈다.
    """
    remaining = list(cards)
    if not remaining or count <= 0:
        return []

    chosen = [max(remaining, key=lambda c: (scores.get(c.fact_id, 0.0), c.fact_id))]
    remaining.remove(chosen[0])

    while remaining and len(chosen) < count:

        def mmr(card: FactCard) -> tuple[float, str]:
            redundancy = max(
                (max(0.0, similarity(card.text, picked.text)) for picked in chosen), default=0.0
            )
            value = lam * scores.get(card.fact_id, 0.0) - (1 - lam) * redundancy
            # fact_id 를 2차 키로 둬서 동점일 때도 결과가 흔들리지 않게 한다.
            return value, card.fact_id

        best = max(remaining, key=mmr)
        chosen.append(best)
        remaining.remove(best)

    return chosen


def select(
    facts: FactSet,
    article: Article,
    paragraphs: int,
    config: SelectionConfig | None = None,
) -> tuple[FactSet, SelectionReport]:
    """P2a — 이 꼭지에서 다룰 카드를 고른다.

    고른 카드만 P3에게 간다. 닫힌 세계가 여기서 한 번 더 좁혀지는 것이고,
    좁힌 만큼이 P2c의 누락 측정 대상이 된다.
    """
    config = config or SelectionConfig()
    report = SelectionReport(article_ref=facts.article_ref, total=len(facts.cards))
    if not facts.cards:
        return facts, report

    scores, report.salience_fallback = card_scores(facts, article)
    want = max(1, round(paragraphs * budget.FACTS_PER_PARAGRAPH))

    similarity = lexical_similarity
    if config.similarity == "embedding":
        similarity = _embedding_similarity(config) or lexical_similarity

    ranked = select_mmr(
        list(facts.cards), scores, len(facts.cards), lam=config.mmr_lambda, similarity=similarity
    )

    # 리드는 점수와 무관하게 먼저 고른다. 뉴스는 두괄식이라 첫 문장이 소식 그 자체다 —
    # 실측(그로우쿠, 2026-11-26): salience 상위 6장에 "내년 1학기부터 도입" 리드가 빠졌다.
    report.lead = lead_fact_ids(facts, article)
    ranked = [c for c in ranked if c.fact_id in report.lead] + [
        c for c in ranked if c.fact_id not in report.lead
    ]

    # 화자 상한. 5분 꼭지에 12명 풀네임 소개는 불가능하다.
    picked: list[FactCard] = []
    speakers: list[str] = []
    for card in ranked:
        if len(picked) >= want:
            report.dropped_by_budget.append(card.fact_id)
            continue
        if card.speaker and card.speaker not in speakers:
            if len(speakers) >= config.max_speakers:
                report.dropped_by_speaker_cap.append((card.fact_id, card.speaker))
                continue
            speakers.append(card.speaker)
        picked.append(card)

    # 원문 순서로 되돌린다. MMR 순서는 선택용이고, 방송 순서는 P2b가 정한다.
    picked.sort(key=lambda c: c.fact_id)
    report.selected = len(picked)
    report.speakers = speakers
    return FactSet(article_ref=facts.article_ref, cards=picked), report


def _embedding_similarity(config: SelectionConfig):
    """`legacy/selection/mmr.py` 와 같은 SBERT 경로. 없으면 None을 돌려준다.

    여기서 멈추지 않는다 — 어휘 유사도로 내려가도 P2는 돌아야 한다.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None

    model = SentenceTransformer(config.embedding_model)
    cache: dict[str, object] = {}

    def similarity(a: str, b: str) -> float:
        import numpy as np

        for text in (a, b):
            if text not in cache:
                cache[text] = model.encode(text, normalize_embeddings=True)
        return float(np.dot(cache[a], cache[b]))

    return similarity


# ── P2b 배치 ──────────────────────────────────────────────────────────


@dataclass
class OutlineReport:
    """모델이 낸 배치를 코드가 어디까지 고쳤는가."""

    article_ref: str
    #: 선언에서 없는 카드를 가리킨 경우. 조용히 두면 P3가 빈 근거로 쓴다.
    phantom_fact_ids: list[str] = field(default_factory=list)
    #: 어느 문단에도 들어가지 않아 코드가 끼워 넣은 카드.
    reassigned: list[str] = field(default_factory=list)
    #: 문단 수가 예산과 달라 맞춘 경우. (모델이 낸 수, 맞춘 수)
    paragraph_count_fixed: tuple[int, int] | None = None
    #: 모델이 첫 문단이 아닌 곳에 둬서 코드가 첫 문단으로 옮긴 리드 카드.
    lead_moved: list[str] = field(default_factory=list)
    topic_label_origin: str = "llm_shortened"
    model: str | None = None
    prompt_digest: str | None = None


def strip_particle(word: str) -> str:
    """어절 뒤 조사를 뗀다. `교부금은` → `교부금`"""
    for particle in PARTICLES:
        if len(word) > len(particle) + 1 and word.endswith(particle):
            return word[: -len(particle)]
    return word


def shorten_title(title: str, max_syllables: int = 14) -> str:
    """제목을 방송에서 부를 수 있는 명사구로 줄인다 — 결정론 폴백.

    설계(p4_merge.md 6.2)는 폴백을 "제목 원문"으로 적었으나 실기사에서 성립하지
    않는다. 교내 기사 제목에 부제·인용·줄임표가 들어 있다.

        인류 종말시계 자정 85초 전... “AI·기후위기·핵 문제 청년들 목소리 내야”

    이걸 그대로 쓰면 앵커가 `다음은 … 소식입니다` 에 문장 하나를 통째로 읽는다.
    그래서 제목의 **앞 명사구만** 남긴다. 자르기만 하므로 "제목에 있는 단어만
    쓴다"는 조건은 그대로 지켜지고, 새 단어가 들어갈 자리가 없다.
    """
    # 부제·인용·줄임표 경계에서 끊는다. 라벨 규칙이 금지하는 부호들이기도 하다.
    head = re.split(r"\.\.\.|[…?!,·\"'“”‘’]|\s[-–—]\s|[-–—]", title)[0].strip()
    if not head:
        head = title.strip()

    words: list[str] = []
    for word in head.split():
        if words and len("".join(words)) + len(word) > max_syllables:
            break
        words.append(word)
    return " ".join(words) or title.strip()


def verify_topic_label(label: str, title: str) -> tuple[str, str]:
    """제목 단어만 쓰였는지 확인한다. 아니면 제목에서 깎아 만든다.

    생성 자유도를 위에서 막고 아래에서는 포함검사만 하는, 이 프로젝트가 계속 써 온
    패턴이다. 폴백이 있으므로 이 검사는 파이프라인을 중단시키지 않는다.

    Returns:
        (확정된 label, origin)
    """
    label = (label or "").strip().strip("\"'“”‘’").strip()
    if not label:
        return shorten_title(title), "title_fallback"

    bare_title = re.sub(r"[\s\"'“”‘’·,]", "", title)
    for word in label.split():
        stem = strip_particle(re.sub(r"[\"'“”‘’·,]", "", word))
        if len(stem) >= 2 and stem not in bare_title:
            return shorten_title(title), "title_fallback"
    return label, "llm_shortened"


def render_cards(facts: FactSet) -> str:
    """프롬프트에 넣을 카드 목록. id를 보여줘야 모델이 그 id로 선언한다."""
    lines = []
    for card in facts.cards:
        head = f"[{card.fact_id}] ({card.type})"
        if card.speaker:
            head += f" 발화자: {card.speaker}"
        lines.append(f"{head}\n{card.text}")
    return "\n\n".join(lines)


def outline(
    facts: FactSet,
    paragraphs: int,
    provider: LLMProvider,
    *,
    title: str = "",
    subheadings: list[str] | None = None,
    lead: list[str] | None = None,
    prompt_name: str = "p2_outline",
) -> tuple[dict, OutlineReport]:
    """P2b — 카드를 문단에 배치한다. 첫 문단이 리드다.

    모델 출력은 전부 코드가 고칠 수 있는 형태로만 받는다. 배치가 틀려도 파이프라인이
    멈추지 않아야 하고, 고친 내역은 리포트에 남는다.

    Returns:
        `{"article_ref", "paragraph_count", "paragraphs": [{"paragraph_id", "fact_ids",
        "focus"}], "topic_label", "topic_label_origin"}`
    """
    report = OutlineReport(article_ref=facts.article_ref)
    if not facts.cards:
        raise ValueError(f"{facts.article_ref}: 카드가 없어 아웃라인을 만들 수 없습니다")

    hints = subheadings or []
    prompt = prompts.render(
        prompt_name,
        paragraphs=paragraphs,
        title=title,
        article_ref=facts.article_ref,
        cards=render_cards(facts),
        subheadings="\n".join(f"  - {s}" for s in hints) or "  (없음)",
    )
    response = provider.complete(
        LLMRequest(prompt=prompt, json_mode=True, temperature=0.0, max_tokens=4096)
    )

    payload = parse_object(response.text)
    plan = _repair(payload, facts, paragraphs, report)
    _lead_first(plan, lead or [], report)
    plan["topic_label"], report.topic_label_origin = verify_topic_label(
        str(payload.get("topic_label", "")), title
    )
    plan["topic_label_origin"] = report.topic_label_origin
    report.model = response.model
    report.prompt_digest = prompts.digest(prompt_name)
    return plan, report


def _lead_first(plan: dict, lead: list[str], report: OutlineReport) -> None:
    """리드 카드를 첫 문단 맨 앞으로 옮긴다. 모델이 다른 문단에 두었으면 고친 것을 남긴다."""
    items = plan["paragraphs"]
    present = [fid for fid in lead if any(fid in i["fact_ids"] for i in items)]
    if not items or not present:
        return
    moved = [fid for fid in present if fid not in items[0]["fact_ids"]]
    for item in items:
        item["fact_ids"] = [f for f in item["fact_ids"] if f not in present]
    items[0]["fact_ids"] = present + items[0]["fact_ids"]
    report.lead_moved = moved
    # 리드를 빼서 빈 문단이 생기면 뺀다.
    plan["paragraphs"] = [i for i in items if i["fact_ids"]]
    for n, item in enumerate(plan["paragraphs"], start=1):
        item["paragraph_id"] = f"{plan['article_ref']}.P{n:02d}"
    plan["paragraph_count"] = len(plan["paragraphs"])


def fallback_outline(facts: FactSet, paragraphs: int, *, title: str = "") -> dict:
    """모델 없이 만든 배치. P2b 호출이 실패했을 때 P3 를 계속 시도하려고 쓴다."""
    report = OutlineReport(article_ref=facts.article_ref)
    plan = _repair({}, facts, paragraphs, report)
    plan["topic_label"], plan["topic_label_origin"] = verify_topic_label("", title)
    return plan


def _ids(raw: object, known: set[str], phantom: list[str]) -> list[str]:
    """선언된 fact_id 중 실재하는 것만. 없는 것은 적어둔다."""
    out: list[str] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, str):
            continue
        fid = item.strip()
        if fid in known:
            if fid not in out:
                out.append(fid)
        elif fid and fid not in phantom:
            phantom.append(fid)
    return out


def _repair(payload: dict, facts: FactSet, paragraphs: int, report: OutlineReport) -> dict:
    """모델 배치를 쓸 수 있는 형태로 맞춘다. 고친 것은 전부 리포트에 남긴다."""
    known = {c.fact_id for c in facts.cards}
    order = [c.fact_id for c in facts.cards]
    paragraphs = max(1, paragraphs)

    raw_items = payload.get("paragraphs")
    items: list[dict] = []
    for raw in raw_items if isinstance(raw_items, list) else []:
        if not isinstance(raw, dict):
            continue
        fact_ids = _ids(raw.get("fact_ids"), known, report.phantom_fact_ids)
        if fact_ids:
            items.append({"fact_ids": fact_ids, "focus": str(raw.get("focus", "")).strip()})

    # 카드를 한 문단에만 둔다. 중복이면 처음 등장한 문단만 남긴다 — 같은 말을 두 번 한다.
    seen: set[str] = set()
    for item in items:
        item["fact_ids"] = [f for f in item["fact_ids"] if not (f in seen or seen.add(f))]
    items = [i for i in items if i["fact_ids"]]

    if not items:
        # 모델 출력을 못 쓰는 경우. 카드를 순서대로 문단에 나눈다.
        items = _even_split(order, paragraphs)
        report.paragraph_count_fixed = (0, len(items))

    # 빠진 카드를 먼저 끼운다. 순서가 중요하다 — 문단 수를 먼저 맞추면 쪼갤 카드가
    # 없어서 맞춰지지 않고, 그 뒤에 남은 카드가 한 문단에 몰린다.
    placed = {f for i in items for f in i["fact_ids"]}
    for fid in order:
        if fid not in placed:
            # 고르고도 어디에도 안 들어간 카드는 P3가 쓸 수 없다 — 조용한 누락이다.
            min(items, key=lambda i: len(i["fact_ids"]))["fact_ids"].append(fid)
            report.reassigned.append(fid)

    if len(items) != paragraphs:
        before = report.paragraph_count_fixed[0] if report.paragraph_count_fixed else len(items)
        items = _fit(items, paragraphs)
        report.paragraph_count_fixed = (before, len(items))

    ref = facts.article_ref
    numbered = [
        {"paragraph_id": f"{ref}.P{i:02d}", "fact_ids": item["fact_ids"], "focus": item["focus"]}
        for i, item in enumerate(items, start=1)
    ]
    return {"article_ref": ref, "paragraph_count": len(numbered), "paragraphs": numbered}


def _even_split(fact_ids: list[str], paragraphs: int) -> list[dict]:
    """카드를 순서대로 문단에 나눈다. 앞 문단부터 채운다 — 리드가 먼저다."""
    count = min(max(1, paragraphs), max(1, len(fact_ids)))
    size, extra = divmod(len(fact_ids), count)
    out, start = [], 0
    for i in range(count):
        end = start + size + (1 if i < extra else 0)
        if fact_ids[start:end]:
            out.append({"fact_ids": fact_ids[start:end], "focus": ""})
        start = end
    return out


def _fit(items: list[dict], paragraphs: int) -> list[dict]:
    """문단 수를 예산에 맞춘다. 길이는 예산이 정하고 모델이 정하지 않는다."""
    if len(items) > paragraphs:
        # 넘치면 뒤쪽 문단의 카드를 마지막 남는 문단에 합친다. 버리지 않는다.
        keep, overflow = items[:paragraphs], items[paragraphs:]
        for item in overflow:
            keep[-1]["fact_ids"].extend(item["fact_ids"])
        items = keep
    else:
        # 모자라면 가장 무거운 문단을 **절반으로** 쪼갠다.
        while len(items) < paragraphs:
            donor = max(items, key=lambda i: len(i["fact_ids"]))
            if len(donor["fact_ids"]) < 2:
                break
            cut = len(donor["fact_ids"]) // 2
            moved, donor["fact_ids"] = donor["fact_ids"][-cut:], donor["fact_ids"][:-cut]
            items.insert(items.index(donor) + 1, {"fact_ids": moved, "focus": ""})
    return items


# ── P2c 커버리지 ──────────────────────────────────────────────────────


@dataclass
class CoverageReport:
    """카드 → 대본 방향. J1과 방향이 반대다.

    J1은 "대본의 이 문장에 근거가 있는가"(precision)를 보고,
    여기서는 "고른 카드가 대본에 실렸는가"(recall)를 본다.
    한 판정자에게 두 방향을 시키면 둘 다 흐려진다.
    """

    article_ref: str
    selected: int = 0
    used: int = 0
    #: 고르고도 대본에 안 실린 카드. P3가 지시를 안 지킨 것이다.
    missing: list[str] = field(default_factory=list)
    #: 대본이 선언했으나 카드 집합에 없는 id. 닫힌 세계가 뚫린 신호다.
    phantom: list[str] = field(default_factory=list)
    #: P2a가 예산·화자 상한으로 버린 카드. 설계상 누락이고 사용자에게 알린다.
    dropped_by_selection: list[str] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.used / self.selected if self.selected else 1.0

    def passed(self, threshold: float = 1.0) -> bool:
        """phantom 은 언제나 실패다. recall 은 기준값으로 본다."""
        return not self.phantom and self.recall >= threshold

    def summary(self) -> str:
        bits = [f"recall {self.recall:.0%} ({self.used}/{self.selected})"]
        if self.missing:
            bits.append(f"누락 {len(self.missing)}장")
        if self.phantom:
            bits.append(f"없는 카드 참조 {len(self.phantom)}건")
        return " · ".join(bits)


def coverage(
    selected: FactSet,
    segment: Segment,
    *,
    all_cards: FactSet | None = None,
) -> CoverageReport:
    """P2c — 집합 비교. LLM을 쓰지 않는다.

    정답이 결정론적으로 알려진 것을 판정자에게 묻지 않는다는 원칙 그대로다.
    """
    chosen = {c.fact_id for c in selected.cards}
    declared: set[str] = set()
    for turn in segment.turns:
        declared.update(turn.fact_ids)

    report = CoverageReport(
        article_ref=selected.article_ref,
        selected=len(chosen),
        used=len(chosen & declared),
        missing=sorted(chosen - declared),
        phantom=sorted(declared - chosen),
    )
    if all_cards:
        report.dropped_by_selection = sorted({c.fact_id for c in all_cards.cards} - chosen)
    return report
