"""
simulator.py - SDR simulator: generates signals and mimics the IQProcessor API.
Use this to test the full pipeline without physical SDR hardware.
"""

import numpy as np
import logging
from typing import Optional, Iterator
from .signal_generator import generate_signal

logger = logging.getLogger(__name__)

LABELS = ["normal", "jamming", "drone"]


class SignalSimulator:
    """
    Drop-in replacement for IQProcessor when no RTL-SDR is connected.

    Usage:
        sim = SignalSimulator(label="jamming", snr_db=15)
        samples = sim.read_samples()     # same API as IQProcessor
        samples = sim.preprocess(samples)
    """

    def __init__(
        self,
        label: str = "normal",
        sample_rate: float = 2.4e6,
        center_freq: float = 433e6,
        chunk_size: int = 1024 * 256,
        snr_db: float = 20.0,
        seed: Optional[int] = None,
    ):
        if label.lower() not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")

        self.label       = label.lower()
        self.sample_rate = sample_rate
        self.center_freq = center_freq
        self.chunk_size  = chunk_size
        self.snr_db      = snr_db
        self._seed       = seed
        self._counter    = 0   # incremented so each call yields unique data

    # ------------------------------------------------------------------
    # IQProcessor-compatible API
    # ------------------------------------------------------------------

    def open_sdr(self) -> bool:
        logger.info("Simulator active — no hardware needed.")
        return True

    def close_sdr(self) -> None:
        pass

    def read_samples(self, num_samples: Optional[int] = None) -> np.ndarray:
        """
        Generate a chunk of synthetic IQ samples.

        Args:
            num_samples: Number of samples (default: chunk_size).

        Returns:
            Complex64 array.
        """
        n    = num_samples or self.chunk_size
        seed = None if self._seed is None else self._seed + self._counter
        self._counter += 1
        return generate_signal(self.label, num_samples=n,
                               sample_rate=self.sample_rate,
                               snr_db=self.snr_db, seed=seed)

    def preprocess(
        self,
        samples: np.ndarray,
        remove_dc: bool = True,
        lpf_cutoff: Optional[float] = None,
    ) -> np.ndarray:
        """Minimal preprocessing (same interface as IQProcessor)."""
        if remove_dc:
            samples = samples - samples.mean()
        peak = np.max(np.abs(samples))
        if peak > 1e-12:
            samples = samples / peak
        return samples.astype(np.complex64)

    # ------------------------------------------------------------------
    # Extra: stream mode
    # ------------------------------------------------------------------

    def stream(self, num_chunks: int = 10) -> Iterator[np.ndarray]:
        """
        Yield successive chunks of preprocessed IQ samples.

        Args:
            num_chunks: How many chunks to yield.

        Yields:
            Preprocessed complex64 arrays.
        """
        for _ in range(num_chunks):
            raw = self.read_samples()
            yield self.preprocess(raw)

    # ------------------------------------------------------------------
    # Random-label factory
    # ------------------------------------------------------------------

    @classmethod
    def random_label(cls, **kwargs) -> "SignalSimulator":
        """Create a simulator with a randomly chosen label."""
        label = np.random.choice(LABELS)
        logger.debug("Simulator: random label = %s", label)
        return cls(label=label, **kwargs)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        self.open_sdr()
        return self

    def __exit__(self, *_):
        self.close_sdr()

    def __repr__(self) -> str:
        return (f"SignalSimulator(label={self.label!r}, "
                f"fs={self.sample_rate/1e6:.1f} MHz, snr={self.snr_db} dB)")
