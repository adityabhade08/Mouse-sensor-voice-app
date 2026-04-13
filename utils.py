import numpy as np
import librosa
from scipy.signal import butter, lfilter

# Simulate mouse vibration signal
def generate_signal():
    t = np.linspace(0, 1, 22050)
    signal = np.sin(2 * np.pi * 220 * t)  # base tone
    noise = np.random.normal(0, 0.2, 22050)
    return signal + noise

# Filter signal
def low_pass_filter(data):
    b, a = butter(5, 0.1)
    return lfilter(b, a, data)

# Extract MFCC features
def extract_features(signal):
    mfcc = librosa.feature.mfcc(y=signal, sr=22050, n_mfcc=13)
    return mfcc.T