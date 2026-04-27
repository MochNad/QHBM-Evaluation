"""
core/reconstruction.py — Speech reconstruction from frequency domain.

BLOK 7 — IFFT, synthesis window, overlap-add (OLA).
"""

import numpy as np


def apply_gain_and_phase(gain: np.ndarray,
                         magnitude: np.ndarray,
                         phase: np.ndarray) -> np.ndarray:
    """
    Reconstruct a complex spectrum from gain, magnitude, and phase.

    S'(k) = G(k) × |Y(k)| × e^(jφ(k))
    """
    return gain * magnitude * np.exp(1j * phase)


def ifft_frame(spectrum: np.ndarray) -> np.ndarray:
    """
    Inverse FFT (from half-spectrum back to time domain).

    ŝ(n, m) = IFFT{S'(k, m)}

    Uses np.fft.irfft for real-valued output.
    """
    return np.fft.irfft(spectrum)


def synthesis_window(analysis_window: np.ndarray,
                     hop_size: int) -> np.ndarray:
    """
    Compute the COLA-normalised synthesis window.

    w_syn(n) = w(n) / Σ_l w²(n − l × hop_size)

    This ensures perfect reconstruction under OLA when the analysis
    window is applied twice (analysis × synthesis).
    """
    n_frame = len(analysis_window)
    w_sq_sum = np.zeros(n_frame, dtype=np.float64)

    # Accumulate squared windows shifted by multiples of hop_size
    n_overlaps = n_frame // hop_size
    for l in range(-n_overlaps, n_overlaps + 1):
        shift = l * hop_size
        for n in range(n_frame):
            idx = n - shift
            if 0 <= idx < n_frame:
                w_sq_sum[n] += analysis_window[idx] ** 2

    # Avoid division by zero
    w_sq_sum = np.maximum(w_sq_sum, 1e-10)
    return analysis_window / w_sq_sum


def overlap_add(frames: np.ndarray,
                hop_size: int,
                synthesis_win: np.ndarray) -> np.ndarray:
    """
    Overlap-add reconstruction.

    ŝ(n) = Σ_m ŝ(n, m) × w_syn(n − m × hop_size)

    Parameters
    ----------
    frames        : 2-D array (n_frames, n_frame) of time-domain frames.
    hop_size      : hop between successive frames.
    synthesis_win : synthesis window of length n_frame.

    Returns
    -------
    signal : 1-D reconstructed signal.
    """
    n_frames, n_frame = frames.shape
    output_length = (n_frames - 1) * hop_size + n_frame
    output = np.zeros(output_length, dtype=np.float64)

    for m in range(n_frames):
        start = m * hop_size
        output[start:start + n_frame] += frames[m] * synthesis_win

    return output
