"""Modal 원격 합성 — `tts.backend: modal`.

Modal 에 접속하지 않는다. `modal` 모듈 자리에 가짜를 끼워 **주고받는 것**만 본다 —
참조 음성 바이트와 설정이 원격으로 가는가, 파형이 계획 순서대로 돌아와 기존 조립 경로
(`render`)를 그대로 타는가, 원격이 중간에 실패하면 만든 클립이 남는가.

실제 GPU 합성은 `PYTHONPATH=src modal run deploy/modal_tts.py` 로 확인한다.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ax_podcast.tts.modal_remote import CLASS_NAME, DEFAULT_APP, ModalVoiceCloner
from ax_podcast.tts.qwen import QwenVoiceCloner, cloner_from_config, render

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")

RATE = 24_000

from test_tts_render import paragraph_plan, reference


class FakeModal:
    """`modal.Cls.from_name(app, cls)().synthesize.starmap(...)` 만 흉내 낸다."""

    def __init__(self, *, fail_at: int | None = None, drop_last: bool = False) -> None:
        self.looked_up: list[tuple[str, str]] = []
        self.calls: list[dict] = []
        self.fail_at = fail_at
        self.drop_last = drop_last
        self.Cls = SimpleNamespace(from_name=self._from_name)

    def _from_name(self, app_name: str, name: str):
        self.looked_up.append((app_name, name))
        method = SimpleNamespace(starmap=self._starmap)
        return lambda: SimpleNamespace(synthesize=method)

    def _starmap(self, args, *, kwargs, order_outputs):
        assert order_outputs, "클립 순서가 섞이면 에피소드 순서가 바뀐다"
        args = list(args)
        if self.drop_last:
            args = args[:-1]
        for i, (text, ref_wav, speaker) in enumerate(args):
            self.calls.append(
                {"text": text, "ref_wav": ref_wav, "speaker": speaker, **kwargs}
            )
            if self.fail_at is not None and i == self.fail_at:
                raise RuntimeError("원격 실패")
            # 클립마다 길이를 다르게 — 순서가 지켜지는지 길이로 확인한다
            wav = np.full(int(RATE * 0.1 * (i + 1)), 0.1, dtype="<f4")
            yield {"pcm": wav.tobytes(), "sample_rate": RATE, "device": "modal:L4:cuda"}


@pytest.fixture
def voices(tmp_path: Path) -> dict[str, str]:
    return {"ANNOUNCER": reference(tmp_path, "announcer")}


@pytest.fixture
def fake_modal(monkeypatch):
    fake = FakeModal()
    monkeypatch.setitem(sys.modules, "modal", fake)
    return fake


def cloner(**overrides) -> ModalVoiceCloner:
    options = {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "language": "Korean",
        "x_vector_only_mode": False,
        "ref_texts": {"ANNOUNCER": "참조 음성의 전사"},
    }
    return ModalVoiceCloner(**{**options, **overrides})


# ── 주고받기 ──────────────────────────────────────────────────────────


def test_render_through_modal_builds_the_episode(tmp_path, voices, fake_modal):
    result = render(paragraph_plan(voices), tmp_path, cloner=cloner())

    assert result.rendered, result.summary()
    assert fake_modal.looked_up == [(DEFAULT_APP, CLASS_NAME)]
    assert [c["text"] for c in fake_modal.calls] == ["첫 문단입니다.", "둘째 문단입니다.", "셋째 문단입니다."]
    assert result.device == "modal:L4:cuda"
    # 계획 순서대로 왔다 — 원격이 i 번째에 (i+1)×100ms 를 돌려준다
    assert [a.duration_ms for a in result.clip_audio] == [100, 200, 300]


def test_the_converted_reference_and_settings_reach_the_remote(tmp_path, voices, fake_modal):
    """원격은 이 기계가 16kHz 모노로 바꾼 참조를 받는다. 원본을 보내면 음질이 깨진다."""
    render(paragraph_plan(voices), tmp_path, cloner=cloner())

    sent = fake_modal.calls[0]
    converted = (tmp_path / "tts" / "ref_announcer.wav").read_bytes()
    assert sent["ref_wav"] == converted
    assert sent["speaker"] == "ANNOUNCER"
    assert sent["settings"] == {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "language": "Korean",
        "x_vector_only_mode": False,
        "ref_texts": {"ANNOUNCER": "참조 음성의 전사"},
    }


def test_remote_failure_keeps_the_clips_made_so_far(tmp_path, voices, monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", FakeModal(fail_at=1))

    result = render(paragraph_plan(voices), tmp_path, cloner=cloner())
    assert not result.rendered
    assert "합성 실패" in result.skipped_reason
    assert len(result.clips) == 1 and result.clips[0].exists()


def test_missing_clips_from_the_remote_fail_instead_of_shortening(tmp_path, voices, monkeypatch):
    """원격이 클립을 덜 돌려주면 짧은 에피소드가 조용히 나오면 안 된다."""
    monkeypatch.setitem(sys.modules, "modal", FakeModal(drop_last=True))

    result = render(paragraph_plan(voices), tmp_path, cloner=cloner())
    assert not result.rendered
    assert "합성 실패" in result.skipped_reason


def test_single_synthesize_goes_through_the_same_path(tmp_path, voices, fake_modal):
    wav, rate = cloner().synthesize("한 문장.", Path(voices["ANNOUNCER"]), speaker="ANNOUNCER")
    assert rate == RATE and len(wav) == int(RATE * 0.1)


# ── 설정 ──────────────────────────────────────────────────────────────


def test_backend_defaults_to_local():
    assert isinstance(cloner_from_config({}), QwenVoiceCloner)


def test_backend_modal_carries_the_tts_settings():
    made = cloner_from_config(
        {
            "backend": "modal",
            "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "x_vector_only_mode": False,
            "ref_texts": {"ANNOUNCER": "전사"},
            "modal_app": "ax-podcast-tts-staging",
        }
    )
    assert isinstance(made, ModalVoiceCloner)
    assert made.app_name == "ax-podcast-tts-staging"
    assert made.settings["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    assert made.settings["language"] == "Korean"
    assert made.settings["ref_texts"] == {"ANNOUNCER": "전사"}


def test_unknown_backend_is_an_error():
    with pytest.raises(ValueError, match="tts.backend"):
        cloner_from_config({"backend": "colab"})
