"""
io_handler/file_io.py — File-based audio I/O (read/write WAV, normalise, resample).
"""

import numpy as np
import soundfile as sf
from scipy.signal import resample as scipy_resample


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """
    Read a WAV file and return (signal, sample_rate).

    The signal is converted to mono float64 in the range [-1, 1].
    """
    data, sr = sf.read(path, dtype='float64')
    # If stereo, mix down to mono
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return data, sr


def write_wav(path: str, signal: np.ndarray, sample_rate: int) -> None:
    """
    Write a 1-D float signal to a WAV file.
    """
    # Clip to [-1, 1] to prevent clipping artefacts
    signal = np.clip(signal, -1.0, 1.0)
    sf.write(path, signal, sample_rate)


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """
    Peak-normalise a signal to [-1, 1].
    """
    peak = np.max(np.abs(signal))
    if peak < 1e-10:
        return signal
    return signal / peak


def resample(signal: np.ndarray,
             orig_sr: int,
             target_sr: int) -> np.ndarray:
    """
    Resample a signal from *orig_sr* to *target_sr*.
    """
    if orig_sr == target_sr:
        return signal
    n_target = int(len(signal) * target_sr / orig_sr)
    return scipy_resample(signal, n_target)
