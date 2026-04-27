"""
evaluation/metrics.py — Quality and performance metrics.

BLOK 8 — PESQ, STOI, LSD, latency, jitter.
"""

import numpy as np

try:
    from pesq import pesq as _pesq_fn
    _HAS_PESQ = True
except ImportError:
    _HAS_PESQ = False

try:
    from pystoi import stoi as _stoi_fn
    _HAS_STOI = True
except ImportError:
    _HAS_STOI = False


# ---------------------------------------------------------------------------
#  Offline metrics
# ---------------------------------------------------------------------------

def compute_pesq(clean: np.ndarray,
                 enhanced: np.ndarray,
                 fs: int) -> float:
    """
    Perceptual Evaluation of Speech Quality (ITU-T P.862).

    Returns PESQ MOS-LQO score (1.0–4.5).
    Requires the ``pesq`` package.
    """
    if not _HAS_PESQ:
        raise RuntimeError("pesq package is required for compute_pesq(). "
                           "Install with: pip install pesq")
    # pesq supports 8000 and 16000 Hz
    mode = 'wb' if fs == 16000 else 'nb'
    return float(_pesq_fn(fs, clean, enhanced, mode))


def compute_stoi(clean: np.ndarray,
                 enhanced: np.ndarray,
                 fs: int) -> float:
    """
    Short-Time Objective Intelligibility (Taal et al. 2011).

    Returns STOI score (0–1).
    Requires the ``pystoi`` package.
    """
    if not _HAS_STOI:
        raise RuntimeError("pystoi package is required for compute_stoi(). "
                           "Install with: pip install pystoi")
    return float(_stoi_fn(clean, enhanced, fs, extended=False))


def compute_lsd(clean_spectrum: np.ndarray,
                enhanced_spectrum: np.ndarray) -> float:
    """
    Log-Spectral Distance (dB) on spectra.

    LSD = √( (1/K) × Σ (10 × log₁₀(|S(k)|² / |S'(k)|²))² )
    """
    clean_psd = np.maximum(np.abs(clean_spectrum) ** 2, 1e-30)
    enh_psd   = np.maximum(np.abs(enhanced_spectrum) ** 2, 1e-30)

    log_diff = 10.0 * np.log10(clean_psd / enh_psd)
    return float(np.sqrt(np.mean(log_diff ** 2)))


def compute_lsd_framewise(clean: np.ndarray,
                          enhanced: np.ndarray,
                          n_frame: int = 320,
                          hop_size: int = 160) -> float:
    """
    Frame-wise Log-Spectral Distance (dB).

    Computes LSD per frame and averages across all frames.
    This avoids length-mismatch issues from computing FFT on full signals.

    LSD_frame = √( (1/K) × Σ (10 × log₁₀(|S(k)|² / |S'(k)|²))² )
    LSD = mean(LSD_frame)
    """
    # Ensure same length
    min_len = min(len(clean), len(enhanced))
    clean = clean[:min_len]
    enhanced = enhanced[:min_len]

    n_frames = 1 + (min_len - n_frame) // hop_size
    if n_frames <= 0:
        return 0.0

    window = np.hamming(n_frame)
    lsd_values = []

    for m in range(n_frames):
        start = m * hop_size
        end = start + n_frame

        clean_frame = clean[start:end] * window
        enh_frame = enhanced[start:end] * window

        # FFT (half-spectrum)
        S = np.fft.rfft(clean_frame)
        S_prime = np.fft.rfft(enh_frame)

        clean_psd = np.maximum(np.abs(S) ** 2, 1e-30)
        enh_psd = np.maximum(np.abs(S_prime) ** 2, 1e-30)

        log_diff = np.clip(10.0 * np.log10(clean_psd / enh_psd), -100.0, 100.0)
        lsd_frame = float(np.sqrt(np.mean(log_diff ** 2)))
        lsd_values.append(lsd_frame)

    return float(np.mean(lsd_values))


def compute_delta_pesq(pesq_enhanced: float, pesq_noisy: float) -> float:
    """ΔPESQ = PESQ(enhanced) − PESQ(noisy)."""
    return pesq_enhanced - pesq_noisy


def compute_delta_stoi(stoi_enhanced: float, stoi_noisy: float) -> float:
    """ΔSTOI = STOI(enhanced) − STOI(noisy)."""
    return stoi_enhanced - stoi_noisy


# ---------------------------------------------------------------------------
#  Realtime metrics
# ---------------------------------------------------------------------------

def compute_latency(t_input: float, t_output: float) -> float:
    """
    Per-frame latency.

    T_latency(m) = t_output(m) − t_input(m)
    """
    return t_output - t_input


def compute_jitter(latencies: np.ndarray) -> np.ndarray:
    """
    Jitter: absolute difference between consecutive latencies.

    J(m) = |T_latency(m) − T_latency(m−1)|
    """
    return np.abs(np.diff(latencies))


def compute_mean_jitter(jitters: np.ndarray) -> float:
    """
    Mean jitter.

    J_mean = (1/M) × Σ J(m)
    """
    if len(jitters) == 0:
        return 0.0
    return float(np.mean(jitters))
