"""
core/triggering.py — Dynamic triggering mechanism.

BLOK 6 — Determines when to re-run QHBM optimisation and when
to stop early.
"""

import numpy as np


def compute_spectral_mean(spectrum: np.ndarray) -> float:
    """
    Mean spectral magnitude.

    γ̂(m) = (1/K) × Σ[k=0→K-1] |Y(k, m)|
    """
    return float(np.mean(np.abs(spectrum)))


def compute_delta_y(gamma_current: float, gamma_prev: float) -> float:
    """
    Spectral change metric.

    ΔY(m) = γ̂(m) − γ̂(m−1)
    """
    return gamma_current - gamma_prev


def should_trigger(delta_y: float,
                   delta_threshold: float,
                   delta_snr: float,
                   delta_sfm: float,
                   snr_threshold: float = 3.0,
                   sfm_threshold: float = 0.15) -> bool:
    """
    Decide whether to trigger QHBM optimisation.

    BLOK 6 — Dynamic Triggering Mechanism:
        (|ΔY| > δ  AND  ΔSNR ≥ 3 dB)
        OR
        ΔSFM > 0.15
    """
    condition_spectral = (abs(delta_y) > delta_threshold) and (delta_snr >= snr_threshold)
    condition_sfm = delta_sfm > sfm_threshold
    return condition_spectral or condition_sfm


def should_stop(epsilon: float,
                iteration: int,
                eps_threshold: float = 0.001,
                max_iter: int = 10) -> bool:
    """
    QHBM early-stopping condition.

    Stop if:
        ε < 0.001   (fitness convergence)
        OR
        t ≥ 10      (max iterations reached)
    """
    return (epsilon < eps_threshold) or (iteration >= max_iter)
