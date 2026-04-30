"""
signal_generator.py - Generate synthetic IQ test signals (no SDR needed).
Supports Normal, Jamming, and Drone signal types.
"""

import numpy as np
from typing import Optional


def generate_signal(
    label: str,
    num_samples: int = 65536,
    sample_rate: float = 2.4e6,
    snr_db: float = 20.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a synthetic IQ signal for a given class label.

    Args:
        label:       One of 'normal', 'jamming', 'drone'.
        num_samples: Number of IQ samples to produce.
        sample_rate: Sampling rate in Hz.
        snr_db:      Signal-to-noise ratio in dB.
        seed:        Random seed for reproducibility.

    Returns:
        Complex64 numpy array of shape (num_samples,).
    """
    rng = np.random.default_rng(seed)
    t   = np.arange(num_samples) / sample_rate

    label = label.lower().strip()

    if label == "normal":
        signal = _generate_normal(t, rng, sample_rate)
    elif label == "jamming":
        signal = _generate_jamming(t, rng, sample_rate)
    elif label == "drone":
        signal = _generate_drone(t, rng, sample_rate)
    else:
        raise ValueError(f"Unknown label '{label}'. Use: normal | jamming | drone")

    # Add AWGN noise at the requested SNR
    signal = _add_awgn(signal, snr_db, rng)
    return signal.astype(np.complex64)


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------

def _generate_normal(t: np.ndarray, rng, sample_rate: float) -> np.ndarray:
    """
    BPSK-like normal signal: single carrier with slow phase modulation.
    """
    fc = sample_rate * 0.1                     # carrier at 10 % of fs
    phase_data = rng.choice([-1, 1], size=len(t))  # BPSK symbols
    signal = phase_data * np.exp(2j * np.pi * fc * t)
    return signal


def _generate_jamming(t: np.ndarray, rng, sample_rate: float) -> np.ndarray:
    """
    Chirp-sweep jamming: frequency sweeping across the band.
    """
    f0   = -sample_rate * 0.4   # start frequency
    f1   =  sample_rate * 0.4   # end frequency
    k    = (f1 - f0) / t[-1]    # chirp rate
    inst_freq = f0 + k * t
    signal    = np.exp(2j * np.pi * np.cumsum(inst_freq) / sample_rate)

    # Add a second static jammer tone for realism
    fc2    = sample_rate * 0.15
    signal = signal + 0.6 * np.exp(2j * np.pi * fc2 * t)
    return signal


def _generate_drone(t: np.ndarray, rng, sample_rate: float) -> np.ndarray:
    """
    Drone-like signal: frequency-hopping across several channels.
    """
    num_hops   = 8
    hop_len    = len(t) // num_hops
    freqs      = rng.uniform(-sample_rate * 0.35, sample_rate * 0.35, size=num_hops)
    signal     = np.zeros(len(t), dtype=np.complex128)

    for i, freq in enumerate(freqs):
        start = i * hop_len
        end   = start + hop_len if i < num_hops - 1 else len(t)
        seg_t = t[start:end]
        # Short ramp-up / ramp-down to reduce spectral splatter
        win   = np.hanning(end - start)
        signal[start:end] = win * np.exp(2j * np.pi * freq * seg_t)

    return signal


def _add_awgn(signal: np.ndarray, snr_db: float, rng) -> np.ndarray:
    """Add complex AWGN noise at the specified SNR."""
    sig_power   = np.mean(np.abs(signal) ** 2)
    noise_power = sig_power / (10 ** (snr_db / 10.0))
    noise       = rng.standard_normal(len(signal)) + 1j * rng.standard_normal(len(signal))
    noise      *= np.sqrt(noise_power / 2.0)
    return signal + noise

