"""
core/vad.py — Voice Activity Detection & noise-change analysis.

BLOK 3 — Noise Analysis & VAD
"""

import numpy as np


def compute_frame_energy(spectrum: np.ndarray) -> float:
    """
    Compute average energy of a frame from its complex spectrum.

    E(m) = (1/K) × Σ[k=0→K-1] |Y(k, m)|²
    """
    return float(np.mean(np.abs(spectrum) ** 2))


def compute_sfm(spectrum: np.ndarray) -> float:
    """
    Compute Spectral Flatness Measure (SFM).

    SFM(m) = geometric_mean(|Y(k)|²) / arithmetic_mean(|Y(k)|²)

    Returns a value in [0, 1].  Values near 1 ⇒ flat (white noise),
    near 0 ⇒ tonal (speech).
    """
    psd = np.abs(spectrum) ** 2
    # Avoid log of zero
    psd = np.maximum(psd, 1e-30)
    K = len(psd)
    log_geometric_mean = np.mean(np.log(psd))
    geometric_mean = np.exp(log_geometric_mean)
    arithmetic_mean = np.mean(psd)
    if arithmetic_mean < 1e-30:
        return 0.0
    sfm = geometric_mean / arithmetic_mean
    return float(np.clip(sfm, 0.0, 1.0))


def compute_sfm_db(sfm: float) -> float:
    """
    Convert SFM to dB scale.

    SFM_dB(m) = 10 × log₁₀(SFM(m))
    """
    if sfm <= 0:
        return -100.0  # floor value
    return float(10.0 * np.log10(sfm))


def vad_decision(energy: float, threshold: float) -> bool:
    """
    Binary VAD decision.

    VAD(m) = 1 if E(m) ≥ threshold, else 0
    """
    return energy >= threshold


def compute_delta_snr(snr_current: float, snr_prev: float) -> float:
    """
    ΔSNR(m) = |SNR(m) − SNR(m−1)|
    """
    return abs(snr_current - snr_prev)


def compute_delta_sfm(sfm_current: float, sfm_prev: float) -> float:
    """
    ΔSFM(m) = |SFM(m) − SFM(m−1)|
    """
    return abs(sfm_current - sfm_prev)


def should_trigger_qhbm(delta_snr: float, delta_sfm: float,
                         snr_threshold: float = 3.0,
                         sfm_threshold: float = 0.15) -> bool:
    """
    Determine whether QHBM optimisation should be triggered.

    Trigger if  ΔSNR > 3 dB  OR  ΔSFM > 0.15
    """
    return (delta_snr > snr_threshold) or (delta_sfm > sfm_threshold)


def estimate_noise_threshold(noise_psd: np.ndarray, factor: float = 1.5) -> float:
    """
    Compute an adaptive VAD threshold from a noise PSD estimate.

    T_P = factor × mean(noise_psd)
    """
    return float(factor * np.mean(noise_psd))
