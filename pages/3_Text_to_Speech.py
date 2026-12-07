"""Hear text, or someone else's recording, in the configured Piper voice, and download the clip."""

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from research_analyst.voice import respeak, synthesize, tts_voice

MAX_CHARACTERS = 5000  # a few minutes of speech; Piper runs on the CPU, so more takes a while
RECORDING_TYPES = ["wav", "mp3", "m4a", "ogg", "flac", "mp4", "mov", "mkv", "webm"]

st.set_page_config(page_title="Text to Speech", page_icon="🔊", layout="wide")
st.title("🔊 Text to Speech")
st.caption(f"Speaks in the Piper voice **{tts_voice()}** (`TTS_VOICE` in `.env`).")

type_tab, convert_tab = st.tabs(["Type text", "Convert a recording"])

with type_tab:
    with st.form("speak"):
        text = st.text_area(
            "Text", height=220, max_chars=MAX_CHARACTERS, placeholder="Type or paste what you want to hear…"
        )
        spoken = st.form_submit_button("Speak", type="primary")
    if spoken:
        if text.strip():
            with st.spinner("Speaking… the first time takes a few seconds longer while the voice loads"):
                st.session_state.speech = synthesize(text.strip())
        else:
            st.warning("Type some text first.")
    # Kept in session state so the clip stays on the page when the download button reruns it.
    if "speech" in st.session_state:
        st.audio(st.session_state.speech, format="audio/wav", autoplay=spoken)
        st.download_button("Download WAV", st.session_state.speech, file_name="speech.wav", mime="audio/wav")

with convert_tab:
    st.write(
        "Upload someone's recording (audio or video). Their words are written down and spoken again "
        "in your voice, each sentence at the same moment as in the original. Speech in another "
        "language comes out in English. The tone follows your voice, not theirs."
    )
    with st.form("convert"):
        upload = st.file_uploader("Recording", type=RECORDING_TYPES)
        converted = st.form_submit_button("Convert to my voice", type="primary")
    if converted:
        if upload is None:
            st.warning("Choose a recording first.")
        else:
            with st.spinner("Listening and re-speaking… about as long as the recording itself on this CPU"):
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / f"recording{Path(upload.name).suffix}"
                    path.write_bytes(upload.getvalue())
                    st.session_state.conversion = (Path(upload.name).stem, *respeak(path))
    if "conversion" in st.session_state:
        name, clip, sentences = st.session_state.conversion
        if not sentences:
            st.info("No speech was found in that recording.")
        else:
            st.audio(clip, format="audio/wav", autoplay=converted)
            st.download_button(
                "Download WAV", clip, file_name=f"{name}_my_voice.wav", mime="audio/wav", key="download-conversion"
            )
            stamp = lambda seconds: f"{int(seconds // 60)}:{seconds % 60:04.1f}"  # noqa: E731
            st.dataframe(
                pd.DataFrame([(stamp(s), stamp(e), t) for s, e, t in sentences], columns=["From", "To", "Said"]),
                hide_index=True,
                width="stretch",
            )
