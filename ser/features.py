"""Feature extraction.

* `handcrafted()`  -> fixed-length vector of prosodic + spectral statistics (classical model)
* `log_mel()`      -> 2-D log-mel spectrogram (CNN)
"""
from __future__ import annotations

import librosa
import numpy as np

from .config import FMAX, FMIN, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE


def _stats(m: np.ndarray) -> list[np.ndarray]:
    return [m.mean(axis=1), m.std(axis=1)]


def handcrafted(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """~200-dim utterance-level descriptor.

    Spectral envelope (MFCC + deltas), voice quality (spectral contrast, flatness,
    ZCR), energy (RMS) and prosody (pitch statistics) - the classic acoustic
    correlates of emotion in speech.
    """
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    power = S ** 2
    mel = librosa.feature.melspectrogram(S=power, sr=sr, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=40)
    d_mfcc = librosa.feature.delta(mfcc, mode="nearest")

    chroma = librosa.feature.chroma_stft(S=power, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    spectral = np.vstack([
        librosa.feature.spectral_centroid(S=S, sr=sr),
        librosa.feature.spectral_bandwidth(S=S, sr=sr),
        librosa.feature.spectral_rolloff(S=S, sr=sr),
        librosa.feature.spectral_flatness(S=S),
        librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP_LENGTH),
    ])
    rms = librosa.feature.rms(S=S, frame_length=N_FFT)

    # Prosody: fundamental frequency over voiced (sufficiently loud) frames.
    f0 = librosa.yin(y, fmin=65, fmax=500, sr=sr, frame_length=1024, hop_length=HOP_LENGTH)
    n = min(len(f0), rms.shape[1])
    voiced = rms[0, :n] > 0.1 * rms.max()
    f0v = f0[:n][voiced] if voiced.any() else f0[:n]
    f0_semitones = 12 * np.log2(f0v / 100.0)
    pitch = np.array([
        f0_semitones.mean(), f0_semitones.std(),
        np.percentile(f0_semitones, 10), np.percentile(f0_semitones, 90),
        np.percentile(f0_semitones, 90) - np.percentile(f0_semitones, 10),
        voiced.mean(),
    ])
    energy = np.array([rms.mean(), rms.std(), rms.max(),
                       np.mean(np.abs(np.diff(rms[0]))) if rms.shape[1] > 1 else 0.0])

    vec = np.concatenate(
        _stats(mfcc) + _stats(d_mfcc) + [chroma.mean(axis=1)] + _stats(contrast)
        + _stats(spectral) + [pitch, energy]
    )
    return np.nan_to_num(vec).astype(np.float32)


def log_mel(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Log-mel spectrogram in dB, shape (N_MELS, frames)."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
                                         n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    return librosa.power_to_db(mel, ref=np.max, top_db=80.0).astype(np.float32)
