"""
filters.py - Signal filtering utilities (Low-pass, High-pass, Band-pass)
"""

import numpy as np
from scipy.signal import butter, filtfilt, freqz
from typing import Union


def _butter_filter(
    signal: np.ndarray,
    cutoff: Union[float, list],
    sample_rate: float,
    filter_type: str,
    order: int = 5,
) -> np.ndarray:
    """
    Core Butterworth filter builder + applier.
    Uses zero-phase filtfilt to avoid phase distortion.
    """
    nyq = sample_rate / 2.0

    if isinstance(cutoff, list):
        norm_cutoff = [c / nyq for c in cutoff]
    else:
        norm_cutoff = cutoff / nyq

    b, a = butter(order, norm_cutoff, btype=filter_type, analog=False)
    filtered = filtfilt(b, a, signal)
    return filtered.astype(np.complex64 if np.iscomplexobj(signal) else np.float32)


def low_pass_filter(
    signal: np.ndarray,
    cutoff_hz: float,
    sample_rate: float,
    order: int = 5,
) -> np.ndarray:
    """
    Apply low-pass Butterworth filter.

    Args:
        signal:      Input IQ or real signal array.
        cutoff_hz:   Cutoff frequency in Hz.
        sample_rate: Sampling rate in Hz.
        order:       Filter order (default 5).

    Returns:
        Filtered signal as np.ndarray (same dtype).
    """
    if np.iscomplexobj(signal):
        # Filter real and imaginary parts separately
        real_f = _butter_filter(signal.real, cutoff_hz, sample_rate, "low", order)
        imag_f = _butter_filter(signal.imag, cutoff_hz, sample_rate, "low", order)
        return (real_f + 1j * imag_f).astype(np.complex64)

    return _butter_filter(signal, cutoff_hz, sample_rate, "low", order)


def high_pass_filter(
    signal: np.ndarray,
    cutoff_hz: float,
    sample_rate: float,
    order: int = 5,
) -> np.ndarray:
    """
    Apply high-pass Butterworth filter.

    Args:
        signal:      Input IQ or real signal array.
        cutoff_hz:   Cutoff frequency in Hz.
        sample_rate: Sampling rate in Hz.
        order:       Filter order (default 5).

    Returns:
        Filtered signal as np.ndarray.
    """
    if np.iscomplexobj(signal):
        real_f = _butter_filter(signal.real, cutoff_hz, sample_rate, "high", order)
        imag_f = _butter_filter(signal.imag, cutoff_hz, sample_rate, "high", order)
        return (real_f + 1j * imag_f).astype(np.complex64)

    return _butter_filter(signal, cutoff_hz, sample_rate, "high", order)


def band_pass_filter(
    signal: np.ndarray,
    low_hz: float,
    high_hz: float,
    sample_rate: float,
    order: int = 5,
) -> np.ndarray:
    """
    Apply band-pass Butterworth filter.

    Args:
        signal:      Input IQ or real signal array.
        low_hz:      Lower cutoff frequency in Hz.
        high_hz:     Upper cutoff frequency in Hz.
        sample_rate: Sampling rate in Hz.
        order:       Filter order (default 5).

    Returns:
        Filtered signal as np.ndarray.
    """
    cutoff = [low_hz, high_hz]

    if np.iscomplexobj(signal):
        real_f = _butter_filter(signal.real, cutoff, sample_rate, "bandpass", order)
        imag_f = _butter_filter(signal.imag, cutoff, sample_rate, "bandpass", order)
        return (real_f + 1j * imag_f).astype(np.complex64)

    return _butter_filter(signal, cutoff, sample_rate, "bandpass", order)


def get_filter_response(
    cutoff: Union[float, list],
    sample_rate: float,
    filter_type: str = "low",
    order: int = 5,
    num_points: int = 512,
) -> tuple:
    """
    Return frequency response of a Butterworth filter (for debugging/plotting).

    Returns:
        (frequencies_hz, magnitude_db) as tuple of np.ndarray.
    """
    nyq = sample_rate / 2.0

    if isinstance(cutoff, list):
        norm_cutoff = [c / nyq for c in cutoff]
    else:
        norm_cutoff = cutoff / nyq

    b, a = butter(order, norm_cutoff, btype=filter_type, analog=False)
    w, h = freqz(b, a, worN=num_points)

    freqs_hz = (w / np.pi) * nyq
    magnitude_db = 20 * np.log10(np.abs(h) + 1e-12)
    return freqs_hz, magnitude_db
