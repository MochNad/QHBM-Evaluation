"""
core/dsp.py — DSP primitives: Hamming window, framing, FFT/IFFT, PSD.

BLOK 2 — Pre-processing (Hamming Window & FFT)
All functions are pure: numpy arrays in, numpy arrays out.
"""

import numpy as np


def hamming_window(n_frame: int) -> np.ndarray:
    """
    Generate a Hamming window of length *n_frame*.

    w(n) = 0.54 − 0.46 × cos(2πn / (N_frame − 1)),  n = 0 … N_frame−1
    """
    n = np.arange(n_frame)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (n_frame - 1))


def frame_signal(signal: np.ndarray, n_frame: int, hop_size: int) -> np.ndarray:
    """
    Chop a 1-D signal into overlapping frames.

    Parameters
    ----------
    signal   : 1-D array of length L.
    n_frame  : samples per frame.
    hop_size : hop between successive frames.

    Returns
    -------
    frames : 2-D array of shape (n_frames, n_frame).
    """
    # Pad signal so that the last frame is full
    n_samples = len(signal)
    n_frames = 1 + (n_samples - n_frame) // hop_size
    # Ensure we have enough samples
    pad_len = (n_frames - 1) * hop_size + n_frame - n_samples
    if pad_len > 0:
        signal = np.pad(signal, (0, pad_len), mode='constant')
        n_frames = 1 + (len(signal) - n_frame) // hop_size

    indices = (
        np.arange(n_frame)[None, :]
        + np.arange(n_frames)[:, None] * hop_size
    )
    return signal[indices]


def apply_window(frame: np.ndarray, window: np.ndarray) -> np.ndarray:
    """
    Apply an analysis window to a frame (element-wise multiply).

    y_w(n, m) = y(n, m) × w(n)
    """
    return frame * window


def fft_frame(windowed_frame: np.ndarray) -> np.ndarray:
    """
    Compute the real FFT of a windowed frame.

    Y(k, m) = FFT{y_w(n, m)}

    Returns complex spectrum of length N_frame//2 + 1.
    """
    return np.fft.rfft(windowed_frame)


def compute_psd(spectrum: np.ndarray) -> np.ndarray:
    """
    Compute Power Spectral Density.

    P_Y(k, m) = |Y(k, m)|²
    """
    return np.abs(spectrum) ** 2


def extract_phase(spectrum: np.ndarray) -> np.ndarray:
    """
    Extract the phase angle from a complex spectrum.

    φ(k, m) = angle(Y(k, m))
    """
    return np.angle(spectrum)


def extract_magnitude(spectrum: np.ndarray) -> np.ndarray:
    """
    Extract the magnitude from a complex spectrum.

    |Y(k, m)|
    """
    return np.abs(spectrum)
