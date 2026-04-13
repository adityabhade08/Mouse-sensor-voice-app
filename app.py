import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd
import torch

from model import load_model
from utils import generate_signal, low_pass_filter, extract_features

st.set_page_config(page_title="Mouse Voice Reconstruction", layout="centered")

st.title("🖱️ Mouse Sensor Voice Reconstruction App")

st.write("Simulating vibration-based voice reconstruction using AI")

# Load model
model = load_model()

if st.button("🎙️ Capture Signal"):
    
    st.info("Capturing simulated mouse vibration signal...")

    signal = generate_signal()
    filtered = low_pass_filter(signal)

    st.success("Signal Captured!")

    # Plot waveform
    st.subheader("📊 Signal Waveform")
    fig, ax = plt.subplots()
    ax.plot(filtered)
    st.pyplot(fig)

    # Extract features
    features = extract_features(filtered)
    features_tensor = torch.tensor(features, dtype=torch.float32)

    # Run model
    output = model(features_tensor)

    st.subheader("🤖 Model Output (Simulated)")
    st.write(output.detach().numpy()[:10])

    # Play sound
    st.subheader("🔊 Reconstructed Audio")
    sd.play(filtered, samplerate=22050)

    st.success("Playback started!")

st.markdown("---")
st.caption("Developed for Cyber Security & AI Demonstration Project")