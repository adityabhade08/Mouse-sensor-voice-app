import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Mouse Voice App")

st.title("🖱️ Mouse Sensor Voice Reconstruction App")

st.write("If you see this, app is working ✅")

if st.button("Run Demo"):

    # Generate signal
    t = np.linspace(0, 1, 1000)
    signal = np.sin(2 * np.pi * 5 * t)

    st.subheader("📊 Signal Graph")

    fig, ax = plt.subplots()
    ax.plot(signal)
    st.pyplot(fig)

    st.success("App is working perfectly 🚀")