import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

audio_path = "audio/sample_voice.wav"

signal, sr = librosa.load(audio_path)

# Waveform
plt.figure(figsize=(10,4))
librosa.display.waveshow(signal, sr=sr)
plt.title("Voice Waveform")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.show()

# Spectrogram
X = librosa.stft(signal)
Xdb = librosa.amplitude_to_db(abs(X))

plt.figure(figsize=(10,4))
librosa.display.specshow(Xdb, sr=sr, x_axis='time', y_axis='hz')
plt.colorbar()
plt.title("Spectrogram")
plt.show()