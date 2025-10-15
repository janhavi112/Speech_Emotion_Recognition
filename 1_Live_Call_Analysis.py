# dashboard/pages/1_Live_Call_Analysis.py

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import librosa
import pandas as pd
import os
from typing import List

# Attempt to import Whisper
try:
    import whisper
    whisper_available = True
except ImportError:
    whisper_available = False

# Attempt to import webrtc for recording
try:
    from streamlit_webrtc import webrtc_streamer, AudioProcessorBase, WebRtcMode
    import av
    webrtc_available = True
except ImportError:
    webrtc_available = False

# --- CONSTANTS & PATHS ---
N_MELS = 64
TIME_STEPS = 128
WHISPER_SAMPLE_RATE = 16000
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MODEL_WEIGHTS = os.path.join(BASE_DIR, "models", "emotion_model_best.pth")
label_map = {0: 'Neutral', 1: 'Happy', 2: 'Sad', 3: 'Angry', 4: 'Fear', 5: 'Disgust'}
NEGATIVE_EMOTIONS = {2, 3, 4, 5}

# --- MODEL DEFINITION ---
class Attention(nn.Module):
    def __init__(self, feature_dim, step_dim, **kwargs):
        super(Attention, self).__init__(**kwargs)
        self.feature_dim, self.step_dim = feature_dim, step_dim
        weight = torch.zeros(feature_dim, 1); nn.init.xavier_uniform_(weight)
        self.weight = nn.Parameter(weight)
        self.b = nn.Parameter(torch.zeros(step_dim))
    def forward(self, x, mask=None):
        eij = torch.mm(x.contiguous().view(-1, self.feature_dim), self.weight).view(-1, self.step_dim) + self.b
        eij = torch.tanh(eij); a = torch.exp(eij)
        if mask is not None: a = a * mask
        a = a / (torch.sum(a, 1, keepdim=True) + 1e-10)
        return torch.sum(x * torch.unsqueeze(a, -1), 1)

class EmotionModel(nn.Module):
    def __init__(self, n_mels, time_steps, num_classes=6):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Dropout(0.4)
        )
        cnn_out_mels, cnn_out_time = n_mels // 8, time_steps // 8
        lstm_hidden = 128
        self.lstm = nn.LSTM(128 * cnn_out_mels, lstm_hidden, 2, batch_first=True, bidirectional=True, dropout=0.4)
        self.attention = Attention(lstm_hidden * 2, cnn_out_time)
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)
    def forward(self, x):
        x = self.cnn(x); b, c, m, t = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(b, t, c * m)
        lstm_out, _ = self.lstm(x)
        return self.fc(self.attention(lstm_out))

# --- CACHED HELPER FUNCTIONS ---
@st.cache_resource
def load_models():
    emotion_model = EmotionModel(n_mels=N_MELS, time_steps=TIME_STEPS)
    try: emotion_model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location='cpu')); emotion_model.eval()
    except FileNotFoundError: st.error(f"FATAL: Model weights not found."); st.stop()
    
    whisper_model = whisper.load_model("tiny") if whisper_available else None
    return emotion_model, whisper_model

emotion_model, whisper_model = load_models()

# --- ANALYSIS FUNCTIONS ---
@st.cache_data
def transcribe_audio(_y, _sr):
    if whisper_model is None: return "Transcription unavailable."
    if np.max(np.abs(_y)) < 1e-6: return "Audio appears to be silent."
    if _sr != WHISPER_SAMPLE_RATE: _y = librosa.resample(y=_y, orig_sr=_sr, target_sr=WHISPER_SAMPLE_RATE)
    return whisper_model.transcribe(_y, fp16=False)["text"]

def extract_logmelspec(y, sr):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=512)
    log_S = librosa.power_to_db(S, ref=np.max)
    log_S_norm = (log_S - log_S.min()) / (log_S.max() - log_S.min() + 1e-6)
    if log_S_norm.shape[1] < TIME_STEPS: log_S_norm = np.pad(log_S_norm, ((0, 0), (0, TIME_STEPS - log_S_norm.shape[1])), mode='constant')
    else: log_S_norm = log_S_norm[:, :TIME_STEPS]
    return log_S_norm.astype(np.float32)

def predict_emotion_segments(model, y, sr, segment_sec=3):
    segment_samples = int(segment_sec * sr)
    emotion_preds = []
    for start in range(0, len(y), segment_samples):
        y_segment = y[start : start + segment_samples]
        if len(y_segment) < 1000: continue
        feature = extract_logmelspec(y_segment, sr)
        x = torch.tensor(feature).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            output = model(x); pred = torch.argmax(output, dim=1).item()
            emotion_preds.append(pred)
    return emotion_preds

# --- MAIN APP ---
st.set_page_config(page_title="Live Call Analysis", layout="wide")
st.title("🎙️ Live Call Analysis")

if "audio_data" not in st.session_state:
    st.session_state.audio_data = None
    st.session_state.sample_rate = None

st.sidebar.header("Audio Input")
if st.sidebar.button("Clear and Reset"):
    st.session_state.audio_data = None
    st.session_state.sample_rate = None
    st.rerun()

input_method = st.sidebar.radio("Choose your input method", ["Upload Audio File", "Record Audio"])

if input_method == "Upload Audio File":
    uploaded_file = st.sidebar.file_uploader("Upload an audio file", type=["wav", "mp3", "ogg"])
    if uploaded_file:
        try:
            y, sr = librosa.load(uploaded_file, sr=None, mono=True)
            st.session_state.audio_data = y
            st.session_state.sample_rate = sr
        except Exception as e:
            st.error(f"Error loading audio file: {e}")

elif input_method == "Record Audio":
    if not webrtc_available:
        st.sidebar.error("Recording is not available.")
    else:
        st.sidebar.info("Click 'Start', talk, and then click 'Stop'.")
        
        class AudioRecorder(AudioProcessorBase):
            def __init__(self): self.audio_chunks = []
            def recv_queued(self, frames: List[av.AudioFrame]) -> av.AudioFrame:
                for frame in frames: self.audio_chunks.append(frame.to_ndarray())
                return frames

        webrtc_ctx = webrtc_streamer(
            key="audio-recorder",
            mode=WebRtcMode.SENDONLY,
            audio_processor_factory=AudioRecorder,
            # --- THIS IS THE FIX ---
            # Explicitly tell webrtc to use a public STUN server for better connectivity.
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            }
            # ---------------------
        )

        if not webrtc_ctx.state.playing and webrtc_ctx.audio_processor:
            if webrtc_ctx.audio_processor.audio_chunks:
                st.sidebar.success("Recording finished! Processing...")
                raw_audio = np.concatenate(webrtc_ctx.audio_processor.audio_chunks, axis=1)
                max_val = np.iinfo(raw_audio.dtype).max
                normalized_audio = raw_audio.astype(np.float32) / max_val
                st.session_state.audio_data = librosa.to_mono(normalized_audio)
                st.session_state.sample_rate = 48000
                webrtc_ctx.audio_processor.audio_chunks = []
                # Debug output
                st.write(f"[DEBUG] Recorded audio shape: {raw_audio.shape}, dtype: {raw_audio.dtype}")
                st.write(f"[DEBUG] Normalized audio shape: {normalized_audio.shape}, min: {normalized_audio.min()}, max: {normalized_audio.max()}")
                st.write(f"[DEBUG] Mono audio shape: {st.session_state.audio_data.shape}")
                st.write(f"[DEBUG] Sample rate: {st.session_state.sample_rate}")
                import streamlit as st
                st.experimental_rerun()

# --- ANALYSIS & DISPLAY ---
if st.session_state.audio_data is not None:
    st.sidebar.success("Audio loaded! Displaying analysis.")
    st.sidebar.audio(st.session_state.audio_data, sample_rate=st.session_state.sample_rate)
    st.divider()

    with st.spinner("Analyzing audio..."):
        transcription = transcribe_audio(st.session_state.audio_data, st.session_state.sample_rate)
        emotion_preds = predict_emotion_segments(emotion_model, st.session_state.audio_data, st.session_state.sample_rate)
        
    if not emotion_preds:
        st.warning("Analysis failed. Audio may be too short or silent.")
    else:
        emotion_names = [label_map[e] for e in emotion_preds]
        neg_count = sum(1 for e in emotion_preds if e in NEGATIVE_EMOTIONS)
        st.subheader("Call Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Overall Mood", "Negative" if neg_count > len(emotion_preds) / 2 else "Positive")
        col2.metric("Negative Segments", f"{neg_count} / {len(emotion_preds)}")
        if neg_count >= max(2, len(emotion_preds) / 3): col3.error("🚨 Escalation Recommended")
        else: col3.success("✅ No Escalation Needed")
        with st.expander("Show Call Transcription", expanded=True):
            st.markdown(f"> *{transcription}*")
        tab1, tab2 = st.tabs(["🎭 Emotion Analysis", "📈 Acoustic Analysis"])
        with tab1:
            st.subheader("Emotion Timeline"); st.line_chart(emotion_preds, width='stretch')
            st.write(f"**Detected Sequence:** `{' → '.join(emotion_names)}`")
            from collections import Counter
            st.bar_chart(Counter(emotion_names), width='stretch')
        with tab2:
            st.subheader("Vocal Features Over Time")
            y, sr = st.session_state.audio_data, st.session_state.sample_rate
            f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
            rms = librosa.feature.rms(y=y)[0]
            df_acoustics = pd.DataFrame({'Time (s)': np.linspace(0, len(y)/sr, len(f0)), 'Pitch (Hz)': f0}).set_index('Time (s)')
            df_energy = pd.DataFrame({'Time (s)': np.linspace(0, len(y)/sr, len(rms)), 'Energy': rms}).set_index('Time (s)')
            st.write("Pitch (Fundamental Frequency)"); st.line_chart(df_acoustics['Pitch (Hz)'].fillna(0))
            st.write("Energy (Root Mean Square)"); st.line_chart(df_energy)
else:
    st.info("Choose an input method from the sidebar to begin analysis.")