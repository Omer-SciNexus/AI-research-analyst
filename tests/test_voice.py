import dataclasses
import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from research_analyst import voice
from research_analyst.config import settings


def use(monkeypatch, tmp_path, name: str) -> None:
    monkeypatch.setattr(voice, "settings", dataclasses.replace(settings, models_dir=tmp_path, tts_voice=name))


def test_trained_voice_is_used_once_both_files_exist(monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, "en_US-omer-medium")
    (tmp_path / "en_US-omer-medium.onnx").write_bytes(b"")
    (tmp_path / "en_US-omer-medium.onnx.json").write_text("{}")
    assert voice.tts_voice() == "en_US-omer-medium"


def test_falls_back_to_default_voice_while_files_are_missing(monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, "en_US-omer-medium")
    assert voice.tts_voice() == voice.DEFAULT_TTS_VOICE
    (tmp_path / "en_US-omer-medium.onnx").write_bytes(b"")  # config .json still missing
    assert voice.tts_voice() == voice.DEFAULT_TTS_VOICE


def test_text_to_speech_page_speaks_typed_text(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from research_analyst.config import PROJECT_ROOT

    spoken = []
    monkeypatch.setattr(voice, "synthesize", lambda text: spoken.append(text) or b"RIFF-clip")
    app = AppTest.from_file(str(PROJECT_ROOT / "pages" / "3_Text_to_Speech.py"), default_timeout=60).run()
    assert not app.exception

    speak = next(b for b in app.button if b.label == "Speak")
    speak.click().run()  # nothing typed yet
    assert app.warning and not spoken

    app.text_area[0].input("  Hello from my own voice.  ")
    next(b for b in app.button if b.label == "Speak").click().run()
    assert not app.exception
    assert spoken == ["Hello from my own voice."]
    assert app.session_state.speech == b"RIFF-clip"


class FakeVoice:
    """Speaks 1 sample per character at 100 Hz, times the length scale, each sentence at its
    own loudness (a: 0.1, b: 0.2, ...) so they can be told apart in the result."""

    config = SimpleNamespace(sample_rate=100, length_scale=1.0)

    def synthesize(self, text, syn_config=None):
        scale = syn_config.length_scale if syn_config and syn_config.length_scale else 1.0
        level = (ord(text[0]) - ord("a") + 1) / 10
        yield SimpleNamespace(audio_float_array=np.full(int(len(text) * scale), level, dtype=np.float32))


def test_respeak_says_each_sentence_at_its_time_without_overlap(monkeypatch, tmp_path):
    said = [  # (start, end, text): 10 s of audio at 100 Hz is 1000 samples
        SimpleNamespace(start=1.0, end=2.0, text=" " + "a" * 50),  # fits in its 100-sample slot
        SimpleNamespace(start=3.0, end=4.0, text="b" * 110),  # 10% too long: spoken faster
        SimpleNamespace(start=3.5, end=4.5, text="c" * 100),  # overlaps it, and is too long
        SimpleNamespace(start=6.0, end=7.0, text="  "),  # nothing said
    ]
    monkeypatch.setattr(voice, "load_audio", lambda path, rate: np.zeros(10 * rate, dtype=np.float32))
    monkeypatch.setattr(voice, "get_whisper", lambda: SimpleNamespace(transcribe=lambda *a, **k: (iter(said), None)))
    monkeypatch.setattr(voice, "get_piper", lambda name: FakeVoice())

    clip, sentences = voice.respeak(tmp_path / "call.mp4")

    assert [text[0] for _start, _end, text in sentences] == ["a", "b", "c"]
    with wave.open(io.BytesIO(clip)) as wav_file:
        assert wav_file.getframerate() == 100
        audio = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype=np.int16)
    levels = np.round(audio / 32767, 1)
    assert set(levels[100:150]) == {0.1}  # on time, natural pace (50 samples)
    assert set(levels[300:400]) == {0.2}  # 110 samples, sped up to fit its second
    assert set(levels[400:480]) == {0.3}  # after it rather than on top, sped up at most 1.25x
    assert not levels[:100].any() and not levels[150:300].any() and not levels[480:].any()
    assert len(audio) == 1000  # as long as the original


def test_convert_tab_asks_for_a_recording(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from research_analyst.config import PROJECT_ROOT

    monkeypatch.setattr(voice, "respeak", lambda path: pytest.fail("nothing to convert"))
    app = AppTest.from_file(str(PROJECT_ROOT / "pages" / "3_Text_to_Speech.py"), default_timeout=60).run()
    next(b for b in app.button if b.label == "Convert to my voice").click().run()
    assert not app.exception
    assert [w.value for w in app.warning] == ["Choose a recording first."]
