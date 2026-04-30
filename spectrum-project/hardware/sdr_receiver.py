"""hardware/sdr_receiver.py - RTL-SDR receiver interface."""
import numpy as np
from utils.logger import get_logger
logger = get_logger("hardware.sdr")

class SDRReceiver:
    """
    Interface to RTL-SDR hardware.
    Falls back to simulator if no hardware present.
    """
    def __init__(self, center_freq_mhz: float = 433.0, sample_rate: float = 2.4e6, gain: float = 40.0):
        self.center_freq = center_freq_mhz * 1e6
        self.sample_rate = sample_rate
        self.gain = gain
        self._sdr = None
        self._connect()

    def _connect(self):
        try:
            import rtlsdr
            self._sdr = rtlsdr.RtlSdr()
            self._sdr.center_freq = self.center_freq
            self._sdr.sample_rate = self.sample_rate
            self._sdr.gain = self.gain
            logger.info("RTL-SDR hardware connected")
        except Exception as e:
            logger.warning(f"RTL-SDR unavailable ({e}), using simulator")

    def read_samples(self, n: int = 65536) -> np.ndarray:
        if self._sdr:
            return self._sdr.read_samples(n)
        from signal_processing.signal_generator import generate_signal
        return generate_signal("normal", num_samples=n)

    def close(self):
        if self._sdr:
            self._sdr.close()
