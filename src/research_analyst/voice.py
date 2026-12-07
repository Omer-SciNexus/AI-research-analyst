"""Voice: local speech-to-text and text-to-speech for Document Chat.

STT is faster-whisper (CTranslate2, CPU, int8) - spoken questions (Korean by
default) are translated to English text before going through the normal RAG
pipeline. TTS is Piper
(ONNX, CPU) - answers are synthesized to a WAV clip for playback. Both
models run fully offline once downloaded.
"""

import io
import wave
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

import numpy as np
from faster_whisper import WhisperModel
from piper import PiperVoice, SynthesisConfig

from research_analyst.config import settings
from research_analyst.voice_dataset import load_audio, to_wav


@lru_cache
def get_whisper() -> WhisperModel:
    # Prefer a pre-downloaded copy (scripts/download_voice_models.sh) over the hub's auto-download.
    local = settings.models_dir / f"faster-whisper-{settings.stt_model}"
    model = str(local) if (local / "model.bin").exists() else settings.stt_model
    return WhisperModel(model, device="cpu", compute_type="int8", download_root=str(settings.models_dir))


def load_wav(audio: BinaryIO, rate: int = 16000) -> np.ndarray:
    """16-bit PCM WAV -> mono float32 at `rate` Hz, the input Whisper expects."""
    with wave.open(audio, "rb") as wav_file:
        source_rate, channels = wav_file.getframerate(), wav_file.getnchannels()
        frames = wav_file.readframes(wav_file.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    samples = samples.reshape(-1, channels).mean(axis=1)
    if source_rate != rate:
        positions = np.arange(0, len(samples), source_rate / rate)
        samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
    return samples


def transcribe(audio: BinaryIO) -> str:
    """Speech in `settings.stt_language` -> English text (Whisper's translate task)."""
    # Decoded here rather than by faster-whisper: its PyAV decoder breaks on av>=16.
    segments, _info = get_whisper().transcribe(load_wav(audio), task="translate", language=settings.stt_language)
    return " ".join(segment.text.strip() for segment in segments).strip()


DEFAULT_TTS_VOICE = "en_US-lessac-low"  # fetched by scripts/download_voice_models.sh


def tts_voice() -> str:
    """The configured Piper voice, or the default one while its files aren't in models_dir yet."""
    model = settings.models_dir / f"{settings.tts_voice}.onnx"
    if model.exists() and model.with_name(f"{model.name}.json").exists():
        return settings.tts_voice
    return DEFAULT_TTS_VOICE


@lru_cache
def get_piper(voice: str) -> PiperVoice:
    return PiperVoice.load(settings.models_dir / f"{voice}.onnx")


def synthesize(text: str) -> bytes:
    """Render `text` to a WAV clip (bytes), ready for st.audio()."""
    # Looked up on every call, so a voice copied into models_dir is used without a restart.
    chunks = list(get_piper(tts_voice()).synthesize(text))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(chunks[0].sample_channels if chunks else 1)
        wav_file.setsampwidth(chunks[0].sample_width if chunks else 2)
        wav_file.setframerate(chunks[0].sample_rate if chunks else 22050)
        for chunk in chunks:
            wav_file.writeframes(chunk.audio_int16_bytes)
    return buffer.getvalue()


FASTEST = 0.8  # length scale floor: a sentence is sped up at most 1.25x to stay in its slot
WHISPER_RATE = 16000


def _speak(voice: PiperVoice, text: str, length_scale: float | None = None) -> np.ndarray:
    chunks = voice.synthesize(text, syn_config=SynthesisConfig(length_scale=length_scale))
    arrays = [chunk.audio_float_array for chunk in chunks]
    return np.concatenate(arrays) if arrays else np.zeros(0, dtype=np.float32)


def respeak(path: Path) -> tuple[bytes, list[tuple[float, float, str]]]:
    """Someone's recording (any audio or video file) -> the same words in the configured voice.

    Whisper writes down each sentence (translated to English, from any language) and Piper
    says it at the moment it was said in the original, a little faster when it would run into
    the next one. Returns the WAV clip and the (start, end, text) sentences.
    """
    samples = load_audio(path, WHISPER_RATE)
    segments, _info = get_whisper().transcribe(samples, task="translate", vad_filter=True)
    voice = get_piper(tts_voice())
    rate = voice.config.sample_rate

    placed, sentences, cursor = [], [], 0
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        clip = _speak(voice, text)
        start = max(int(segment.start * rate), cursor)  # never on top of the previous sentence
        slot = int(segment.end * rate) - start
        if 0 < slot < len(clip):
            clip = _speak(voice, text, voice.config.length_scale * max(FASTEST, slot / len(clip)))
        placed.append((start, clip))
        sentences.append((segment.start, segment.end, text))
        cursor = start + len(clip)

    audio = np.zeros(max(cursor, int(len(samples) / WHISPER_RATE * rate)), dtype=np.float32)
    for start, clip in placed:
        audio[start : start + len(clip)] = clip
    buffer = io.BytesIO()
    to_wav(audio, buffer, rate)
    return buffer.getvalue(), sentences
