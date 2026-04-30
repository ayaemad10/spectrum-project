"""
iq_processor.py - Read and preprocess raw IQ samples from SDR hardware or files.
"""

import numpy as np
import logging
from pathlib import Path
from typing import Optional, Union
from .filters import low_pass_filter, band_pass_filter

logger = logging.getLogger(__name__)

# Default SDR parameters
DEFAULT_SAMPLE_RATE = 2.4e6   # 2.4 MHz
DEFAULT_CENTER_FREQ = 433e6   # 433 MHz
DEFAULT_CHUNK_SIZE  = 1024 * 256  # samples per read


class IQProcessor:
    """
    Handles acquisition and preprocessing of raw IQ samples.

    Supports:
      - Live capture via RTL-SDR (rtlsdr library)
      - Loading from .bin / .npy / .dat files
      - Normalization, DC offset removal, filtering
    """

    def __init__(
        self,
        sample_rate: float = DEFAULT_SAMPLE_RATE,
        center_freq: float = DEFAULT_CENTER_FREQ,
        gain: Union[str, float] = "auto",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ):
        self.sample_rate  = sample_rate
        self.center_freq  = center_freq
        self.gain         = gain
        self.chunk_size   = chunk_size
        self._sdr         = None   # rtlsdr device handle

    # ------------------------------------------------------------------
    # Hardware interface
    # ------------------------------------------------------------------

    def open_sdr(self) -> bool:
        """
        Open RTL-SDR device.

        Returns:
            True if device opened successfully, False otherwise.
        """
        try:
            from rtlsdr import RtlSdr
            self._sdr = RtlSdr()
            self._sdr.sample_rate = self.sample_rate
            self._sdr.center_freq = self.center_freq
            self._sdr.gain        = self.gain
            logger.info("RTL-SDR opened: fs=%.1f MHz, fc=%.1f MHz",
                        self.sample_rate / 1e6, self.center_freq / 1e6)
            return True
        except Exception as exc:
            logger.warning("Cannot open RTL-SDR: %s", exc)
            return False

    def close_sdr(self) -> None:
        """Release RTL-SDR device."""
        if self._sdr is not None:
            try:
                self._sdr.close()
            except Exception:
                pass
            self._sdr = None
            logger.info("RTL-SDR closed.")

    def read_samples(self, num_samples: Optional[int] = None) -> np.ndarray:
        """
        Read IQ samples from the open SDR device.

        Args:
            num_samples: How many samples to read (default: chunk_size).

        Returns:
            Complex64 numpy array of IQ samples.

        Raises:
            RuntimeError: If SDR is not open.
        """
        if self._sdr is None:
            raise RuntimeError("SDR not open. Call open_sdr() first.")

        n = num_samples or self.chunk_size
        samples = self._sdr.read_samples(n)
        return np.array(samples, dtype=np.complex64)

    # ------------------------------------------------------------------
    # File loading
    # ------------------------------------------------------------------

    def load_from_file(self, path: Union[str, Path]) -> np.ndarray:
        """
        Load IQ samples from a file.

        Supported formats:
          .npy  - numpy array (complex64 or float32 interleaved)
          .bin / .dat - raw interleaved float32 (I0, Q0, I1, Q1 ...)

        Args:
            path: Path to the file.

        Returns:
            Complex64 numpy array.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if path.suffix == ".npy":
            data = np.load(path)
            if np.iscomplexobj(data):
                return data.astype(np.complex64)
            # Assume interleaved float32
            return self._interleaved_to_complex(data)

        # Raw binary (interleaved float32)
        raw = np.fromfile(str(path), dtype=np.float32)
        return self._interleaved_to_complex(raw)

    @staticmethod
    def _interleaved_to_complex(data: np.ndarray) -> np.ndarray:
        """Convert interleaved [I, Q, I, Q, ...] float32 to complex64."""
        if data.ndim != 1 or data.size % 2 != 0:
            raise ValueError("Interleaved data must be 1-D with even length.")
        iq = data.reshape(-1, 2)
        return (iq[:, 0] + 1j * iq[:, 1]).astype(np.complex64)

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def remove_dc_offset(self, samples: np.ndarray) -> np.ndarray:
        """Subtract mean to remove DC bias."""
        return (samples - samples.mean()).astype(np.complex64)

    def normalize(self, samples: np.ndarray) -> np.ndarray:
        """
        Normalize IQ samples so the maximum amplitude equals 1.
        Avoids division by zero for silent captures.
        """
        peak = np.max(np.abs(samples))
        if peak < 1e-12:
            return samples
        return (samples / peak).astype(np.complex64)

    def apply_lpf(self, samples: np.ndarray, cutoff_hz: float) -> np.ndarray:
        """Convenience wrapper: low-pass filter the IQ samples."""
        return low_pass_filter(samples, cutoff_hz, self.sample_rate)

    def apply_bpf(self, samples: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
        """Convenience wrapper: band-pass filter the IQ samples."""
        return band_pass_filter(samples, low_hz, high_hz, self.sample_rate)

    def preprocess(
        self,
        samples: np.ndarray,
        remove_dc: bool = True,
        lpf_cutoff: Optional[float] = None,
    ) -> np.ndarray:
        """
        Full preprocessing pipeline:
          1. Remove DC offset (optional)
          2. Apply low-pass filter (optional)
          3. Normalize amplitude

        Args:
            samples:    Raw IQ samples.
            remove_dc:  Whether to subtract DC component.
            lpf_cutoff: Low-pass cutoff in Hz (None = skip).

        Returns:
            Preprocessed complex64 array.
        """
        if remove_dc:
            samples = self.remove_dc_offset(samples)

        if lpf_cutoff is not None:
            samples = self.apply_lpf(samples, lpf_cutoff)

        samples = self.normalize(samples)
        return samples

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self):
        self.open_sdr()
        return self

    def __exit__(self, *_):
        self.close_sdr()
      
