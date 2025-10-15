# dashboard/app.py

import streamlit as st

st.set_page_config(
    page_title="Emotion-Aware Assistant",
    page_icon="🗣️",
    layout="wide"
)

st.title("Welcome to the Emotion-Aware Call Center Assistant")
st.markdown("---")

st.header("What this tool does")
st.write(
    """
    This application leverages machine learning to analyze the emotional sentiment of audio from call center interactions. 
    It provides real-time insights into customer emotion, generates transcriptions, and offers actionable feedback to improve agent performance and customer satisfaction.
    """
)

st.info("👈 **Select 'Live Call Analysis' from the sidebar to begin.**")

st.header("Features")
col1, col2 = st.columns(2)

with col1:
    st.subheader("🗣️ Emotion Recognition")
    st.write("Detects a range of emotions (Happy, Sad, Angry, etc.) from audio, segmented over time.")
    
    st.subheader("📝 Transcription")
    st.write("Uses OpenAI's Whisper to provide a full text transcription of the call.")

with col2:
    st.subheader("📈 Acoustic Analysis")
    st.write("Visualizes key vocal features like pitch and energy to provide context for the emotional analysis.")

    st.subheader(" actionable Insights")
    st.write("Offers recommendations for call escalation and agent feedback based on detected negative emotions.")