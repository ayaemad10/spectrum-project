"""
spectrogram.py - Convert IQ samples → spectrogram image (224×224×3, float32, [0,1]).
Output is ready for EfficientNet-B0 (predict.py) without further transforms.
"""

import numpy as np
from typing import Optional, Tuple
from .stft import compute_stft, NFFT, HOP

# Target dimensions required by the AI model
IMG_H = 224
IMG_W = 224
IMG_C = 3      # RGB channels


def generate_spectrogram(
    samples: np.ndarray,
    nfft: int = NFFT,
    hop: int = HOP,
    img_size: Tuple[int, int] = (IMG_H, IMG_W),
) -> np.ndarray:
    """
    Full pipeline: IQ samples → (224, 224, 3) float32 RGB image.

    Steps:
        1. STFT → log-power matrix (nfft × n_frames)
        2. Resize to img_size using bilinear interpolation
        3. Min-Max normalize to [0, 1]
        4. Stack 3 identical channels → shape (H, W, 3)

    Args:
        samples:  Complex64 IQ array.
        nfft:     FFT size (default 256).
        hop:      Hop length (default 128).
        img_size: Output (height, width) — default (224, 224).

    Returns:
        float32 array of shape (H, W, 3), values in [0, 1].
    """
    # Step 1: STFT
    _, _, mag_db = compute_stft(samples, nfft=nfft, hop=hop)

    # Step 2: resize
    resized = _resize_bilinear(mag_db, img_size[0], img_size[1])

    # Step 3: Min-Max normalize to [0, 1]
    normalized = _minmax_normalize(resized)

    # Step 4: duplicate to 3 channels → (H, W, 3)
    rgb = np.stack([normalized, normalized, normalized], axis=-1)

    return rgb.astype(np.float32)


def spectrogram_to_model_input(
    samples: np.ndarray,
    nfft: int = NFFT,
    hop: int = HOP,
) -> np.ndarray:
    """
    Generate spectrogram AND reshape to model input format.

    Returns:
        float32 array of shape (1, 3, 224, 224)  ← PyTorch CHW + batch dim
        Values in [0, 1] (Min-Max normalized).
    """
    img = generate_spectrogram(samples, nfft=nfft, hop=hop)  # (224, 224, 3)
    # HWC → CHW, add batch dim
    chw = np.transpose(img, (2, 0, 1))                       # (3, 224, 224)
    return chw[np.newaxis, ...].astype(np.float32)            # (1, 3, 224, 224)


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------

def _resize_bilinear(matrix: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """
    Bilinear resize of a 2-D float array using numpy (no cv2/PIL dependency).
    """
    in_h, in_w = matrix.shape
    # Grid of target pixel coordinates mapped back to source
    row_idx = np.linspace(0, in_h - 1, out_h)
    col_idx = np.linspace(0, in_w - 1, out_w)

    r0 = np.floor(row_idx).astype(np.int32).clip(0, in_h - 2)
    c0 = np.floor(col_idx).astype(np.int32).clip(0, in_w - 2)
    r1 = (r0 + 1).clip(0, in_h - 1)
    c1 = (c0 + 1).clip(0, in_w - 1)

    dr = (row_idx - r0).astype(np.float32)   # (out_h,)
    dc = (col_idx - c0).astype(np.float32)   # (out_w,)

    # Bilinear interpolation
    tl = matrix[r0[:, None], c0[None, :]]   # top-left
    tr = matrix[r0[:, None], c1[None, :]]   # top-right
    bl = matrix[r1[:, None], c0[None, :]]   # bottom-left
    br = matrix[r1[:, None], c1[None, :]]   # bottom-right

    top    = tl + dc[None, :] * (tr - tl)
    bottom = bl + dc[None, :] * (br - bl)
    result = top + dr[:, None] * (bottom - top)
    return result.astype(np.float32)


def _minmax_normalize(arr: np.ndarray) -> np.ndarray:
    """Scale array to [0, 1] using global min and max."""
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)
