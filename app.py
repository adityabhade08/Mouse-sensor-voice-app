import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import torch
import io
import soundfile as sf
import librosa

st.title("🖱️ Mouse Sensor Voice Reconstruction App")

st.write("Simulating vibration-based voice reconstruction using AI")

if st.button("🎙️ Capture Signal"):

    try:
        # Generate signal
        t = np.linspace(0, 1, 22050)
        signal = np.sin(2 * np.pi * 220 * t)
        noise = np.random.normal(0, 0.2, 22050)
        signal = signal + noise

        # Plot waveform
        st.subheader("📊 Signal Waveform")
        fig, ax = plt.subplots()
        ax.plot(signal)
        st.pyplot(fig)

        # Extract MFCC
        mfcc = librosa.feature.mfcc(y=signal, sr=22050, n_mfcc=13)

        st.subheader("📈 MFCC Features")
        fig2, ax2 = plt.subplots()
        ax2.imshow(mfcc, aspect='auto')
        st.pyplot(fig2)

        # Dummy AI output
        output = np.mean(mfcc, axis=1)
        st.subheader("🤖 AI Output (Simulated)")
        st.write(output)

        # Audio playback
        st.subheader("🔊 Reconstructed Audio")
        buf = io.BytesIO()
        sf.write(buf, signal, 22050, format='WAV')
        st.audio(buf)

        st.success("Full pipeline working 🚀")

    except Exception as e:
        st.error(f"Error: {e}")
