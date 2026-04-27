"""
core/wiener.py — Parametric Wiener filter with minimum-statistics noise estimation
and decision-directed a priori SNR.

BLOK 4 — Noise Suppression (Wiener Filter)
"""

import numpy as np


def minimum_statistics_noise_est(psd_history: np.ndarray) -> np.ndarray:
    """
    Estimate noise PSD via minimum statistics.

    P_D(k, m) = min{P_Y(k, l)}  for l ∈ [m−L+1, m]

    Parameters
    ----------
    psd_history : 2-D array of shape (L, K) — last L frames of PSD values.

    Returns
    -------
    noise_psd : 1-D array of shape (K,).
    """
    return np.min(psd_history, axis=0)


def compute_posteriori_snr(psd_signal: np.ndarray,
                           psd_noise: np.ndarray) -> np.ndarray:
    """
    A posteriori SNR.

    γ(k, m) = P_Y(k, m) / P_D(k, m)
    """
    safe_noise = np.maximum(psd_noise, 1e-30)
    return psd_signal / safe_noise


def decision_directed_snr(prev_gain: np.ndarray,
                          prev_gamma: np.ndarray,
                          curr_gamma: np.ndarray,
                          alpha: float) -> np.ndarray:
    """
    Decision-directed a priori SNR estimation.

    ξ(k,m) = α × |G(k,m−1)|² × γ(k,m−1) + (1−α) × max(γ(k,m)−1, 0)

    Block 8 (new diagram) adds upper clamp:
      ξ̂_max(k,m) = max(γ(k,m), 3.0)
      ξ(k,m)     = min(ξ(k,m), ξ̂_max(k,m))

    Prevents previous clean frames from producing unrealistically large ξ
    in a current noisy frame, which would set gain ≈ 1 and suppress nothing.

    Parameters
    ----------
    prev_gain  : |G(k, m-1)|  (magnitude of previous Wiener gain)
    prev_gamma : γ(k, m-1)
    curr_gamma : γ(k, m)
    alpha      : smoothing factor  (0 < α < 1)

    Returns
    -------
    xi : a priori SNR estimate, shape (K,)
    """
    xi = (alpha * (prev_gain ** 2) * prev_gamma
          + (1.0 - alpha) * np.maximum(curr_gamma - 1.0, 0.0))
    xi = np.maximum(xi, 1e-10)
    # ξ̂_max clamp — Block 8, new diagram
    xi_max = np.maximum(curr_gamma, 3.0)
    return np.minimum(xi, xi_max)


def wiener_gain(xi: np.ndarray) -> np.ndarray:
    """
    Classic Wiener gain.

    G(k, m) = ξ(k, m) / (ξ(k, m) + 1)
    """
    return xi / (xi + 1.0)


def apply_wiener_filter(spectrum: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """
    Apply Wiener gain to a complex spectrum.

    S'(k, m) = G(k, m) × Y(k, m)
    """
    return spectrum * gain


def wiener_gain_parameterised(xi: np.ndarray,
                              beta: float,
                              eta: float) -> np.ndarray:
    """
    QHBM-parameterised Wiener gain.

    G(k) = max( ξ(k) / (ξ(k) + β) ,  η )

    Parameters
    ----------
    xi   : a priori SNR (array).
    beta : over-subtraction factor (noise overestimation).
    eta  : spectral floor / minimum gain constraint.

    Returns
    -------
    gain : clipped Wiener gain.
    """
    raw = xi / (xi + beta)
    return np.maximum(raw, eta)


def smooth_noise_psd(prev_smooth: np.ndarray,
                     curr_psd: np.ndarray,
                     alpha_m: float) -> np.ndarray:
    """
    Exponential smoothing for noise PSD estimation (Block 5, new diagram).

    P̂_Y(k,m) = α_M × P̂_Y(k,m-1) + (1-α_M) × |Y(k,m)|²
    """
    return alpha_m * prev_smooth + (1.0 - alpha_m) * curr_psd


def bias_compensated_min_stats(psd_smooth_history: np.ndarray,
                               b_min: float = 1.5) -> np.ndarray:
    """
    Bias-compensated minimum statistics (Block 5, new diagram).

    λ̂_d(k,m) = B_min × min_n P̂_Y(k,n)

    Parameters
    ----------
    psd_smooth_history : 2-D array of shape (L, K) — smoothed PSD history.
    b_min              : bias compensation factor (default 1.5).
    """
    return b_min * np.min(psd_smooth_history, axis=0)


def wiener_gain_with_floor(xi: np.ndarray, beta_floor: float) -> np.ndarray:
    """
    Standard Wiener gain with minimum floor (Block 10, new diagram).

    G(k) = max(β_floor, ξ(k) / (1 + ξ(k)))

    Replaces wiener_gain_parameterised — removes β over-subtraction factor,
    using β_floor purely as a minimum gain constraint.
    """
    return np.maximum(xi / (xi + 1.0), beta_floor)


def smooth_gain_temporal(prev_gain: np.ndarray,
                         curr_gain: np.ndarray,
                         alpha_smooth: float) -> np.ndarray:
    """
    Temporal gain smoothing to reduce musical noise at frame boundaries.

    G_smooth(k,m) = α_smooth × G(k,m-1) + (1-α_smooth) × G_raw(k,m)
    """
    return alpha_smooth * prev_gain + (1.0 - alpha_smooth) * curr_gain
