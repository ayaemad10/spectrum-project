"""
stft.py - Short-Time Fourier Transform for IQ signal analysis.
Fixed params: nfft=256, hop=128 (as required by the model pipeline).
"""

import numpy as np
from scipy.signal import get_window
from typing import Tuple, Optional


# Project-wide STFT constants
NFFT     = 256
HOP      = 128
WINDOW   = "hann"


def compute_stft(
    samples: np.ndarray,
    nfft: int = NFFT,
    hop: int = HOP,
    window: str = WINDOW,
    center: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Short-Time Fourier Transform of an IQ signal.

    Args:
        samples: Complex64 IQ array (1-D).
        nfft:    FFT size (default 256).
        hop:     Hop length in samples (default 128).
        window:  Window type for scipy.signal (default 'hann').
        center:  If True, pad signal so frames are centered on samples.

    Returns:
        (freqs, times, magnitude_db)
          freqs        : 1-D array of normalized frequencies [-0.5, 0.5]
          times        : 1-D array of frame time positions (in samples)
          magnitude_db : 2-D float32 array of shape (nfft, n_frames)
                         values in dB (log power spectrum)
    """
    samples = np.asarray(samples, dtype=np.complex64)

    win = get_window(window, nfft, fftbins=True).astype(np.float32)
    win_norm = win.sum() or 1.0   # prevent /0

    if center:
        # Reflect-pad by nfft//2 on both sides
        pad = nfft // 2
        samples = np.pad(samples, pad, mode="reflect")

    n_frames = 1 + (len(samples) - nfft) // hop
    if n_frames < 1:
        raise ValueError(
            f"Signal too short for STFT: len={len(samples)}, nfft={nfft}, hop={hop}"
        )

    # Build frame matrix: shape (nfft, n_frames)
    frames = np.lib.stride_tricks.as_strided(
        samples,
        shape=(nfft, n_frames),
        strides=(samples.strides[0], samples.strides[0] * hop),
    ).copy()

    # Apply window and compute FFT column-wise
    frames *= win[:, np.newaxis]
    spectrum = np.fft.fftshift(np.fft.fft(frames, n=nfft, axis=0), axes=0)

    # Power in dB, clipped to avoid -inf
    power_db = 10.0 * np.log10(np.abs(spectrum) ** 2 + 1e-10)

    # Frequency axis: normalized to [-0.5, 0.5]
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft)).astype(np.float32)

    # Time axis: center sample index of each frame
    times = np.arange(n_frames) * hop
    if center:
        times = times - nfft // 2   # undo padding offset

    return freqs, times.astype(np.float32), power_db.astype(np.float32)


def stft_magnitude(
    samples: np.ndarray,
    nfft: int = NFFT,
    hop: int = HOP,
    window: str = WINDOW,
) -> np.ndarray:
    """
    Shortcut: return only the magnitude (dB) matrix.

    Returns:
        float32 array of shape (nfft, n_frames).
    """
    _, _, mag = compute_stft(samples, nfft=nfft, hop=hop, window=window)
    return mag
