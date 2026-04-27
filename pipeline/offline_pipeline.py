"""
pipeline/offline_pipeline.py — Offline processing pipeline.

Orchestrates BLOK 1–8 for both deterministic and stochastic sub-modes.
"""

import os
import time
import logging
import numpy as np

from core.dsp import (
    hamming_window, frame_signal, apply_window,
    fft_frame, compute_psd, extract_phase, extract_magnitude,
)
from core.wiener import (
    compute_posteriori_snr,
    decision_directed_snr,
    wiener_gain_with_floor,
    smooth_gain_temporal,
)
from core.qhbm import QHBMOptimizer
from core.reconstruction import (
    apply_gain_and_phase, ifft_frame,
    synthesis_window, overlap_add,
)

from io_handler.file_io import read_wav, write_wav, normalize_signal, resample
from utils.noise_generator import generate_wiener_synthetic_noise
from evaluation.metrics import (
    compute_pesq, compute_stoi, compute_lsd_framewise,
    compute_delta_pesq, compute_delta_stoi,
)
from evaluation.visualization import plot_comparison
from evaluation.report import generate_offline_report

logger = logging.getLogger("qhbm")


# Number of initial frames where QHBM is forced to run
_QHBM_WARMUP_FRAMES = 10

# Number of leading frames used to bootstrap noise estimation
_NOISE_BOOTSTRAP_FRAMES = 15


# -----------------------------------------------------------------------
#  Shared frame-level processor
# -----------------------------------------------------------------------

def _process_frames(noisy: np.ndarray,
                    clean: np.ndarray,
                    noise: np.ndarray,
                    n_frame: int,
                    hop_size: int) -> np.ndarray:
    """
    Run BLOK 2–7 on every frame of *noisy* and return the enhanced signal.

    Parameters
    ----------
    noisy       : 1-D noisy signal.
    clean       : 1-D clean signal (used for QHBM fitness; same length).
    noise       : 1-D noise signal (used for noise PSD estimation; same length).
    n_frame     : frame size in samples.
    hop_size    : hop size in samples.
    sample_rate : fs.

    Returns
    -------
    enhanced : 1-D enhanced signal (same length as noisy).
    """
    original_len = len(noisy)

    # -- BLOK 2: window & framing --
    window = hamming_window(n_frame)
    frames = frame_signal(noisy, n_frame, hop_size)
    clean_frames = frame_signal(clean, n_frame, hop_size)
    noise_frames = frame_signal(noise, n_frame, hop_size)
    n_frames = frames.shape[0]

    # ---- Noise PSD estimation (offline: full-signal access) ----
    K = n_frame // 2 + 1

    # Pre-compute per-frame noise PSDs
    noise_psds_all = np.zeros((n_frames, K))
    for m in range(n_frames):
        noise_w = apply_window(noise_frames[m], window)
        noise_psds_all[m] = compute_psd(fft_frame(noise_w))

    # Symmetric-window noise estimate: use ±_NOISE_BOOTSTRAP_FRAMES//2 frames
    # around each frame (both past AND future — offline advantage).
    # Far more accurate than causal exponential smoothing alone.
    _HALF = _NOISE_BOOTSTRAP_FRAMES // 2          # 7 → ±140 ms window
    noise_psds_sym = np.zeros((n_frames, K))
    for m in range(n_frames):
        s = max(0, m - _HALF)
        e = min(n_frames, m + _HALF + 1)
        noise_psds_sym[m] = np.mean(noise_psds_all[s:e], axis=0)

    # State variables
    prev_gain = np.ones(K)
    prev_gamma = np.ones(K)
    theta_star = np.array([0.92, 0.85, 0.50, 0.05])  # [α_M, λ_DD, α_smooth, β_floor]

    # Offline QHBM: no real-time constraint → larger budget, every-frame optimisation.
    qhbm = QHBMOptimizer(n_workers=30, max_iter=30, dim=4, time_limit_ms=100.0)

    # Tracks gain_raw (un-clamped) so speech onset after silence is not suppressed.
    prev_gain_smooth = np.ones(K)

    reconstructed_frames = np.zeros((n_frames, n_frame))

    for m in range(n_frames):
        # -- BLOK 2: windowing + FFT --
        windowed = apply_window(frames[m], window)
        spectrum = fft_frame(windowed)
        psd = compute_psd(spectrum)

        clean_windowed = apply_window(clean_frames[m], window)
        clean_spectrum = fft_frame(clean_windowed)

        # -- BLOK 5: symmetric-window noise PSD (offline: past + future frames)
        noise_psd = noise_psds_sym[m]

        # Frame SNR for QHBM dynamic weights
        signal_psd_est = np.maximum(psd - noise_psd, 0)
        safe_noise = np.maximum(np.mean(noise_psd), 1e-30)
        snr = float(10.0 * np.log10(np.mean(signal_psd_est) / safe_noise + 1e-30))

        # -- BLOK 9: QHBM — every frame (offline has no real-time constraint)
        theta_star = qhbm.optimize(
            clean_spectrum, spectrum, noise_psd,
            prev_gain, prev_gamma, snr=snr,
        )
        alpha_m, lambda_dd, alpha_smooth, beta_floor = theta_star

        # -- BLOK 7/8: a-posteriori SNR → decision-directed a-priori SNR
        curr_gamma = compute_posteriori_snr(psd, noise_psd)
        xi = decision_directed_snr(prev_gain, prev_gamma, curr_gamma, lambda_dd)

        # -- BLOK 10: G(k) = max(β_floor, ξ(k)/(1+ξ(k)))
        gain_raw = wiener_gain_with_floor(xi, beta_floor)
        gain = smooth_gain_temporal(prev_gain_smooth, gain_raw, alpha_smooth)

        # -- BLOK 11: Enhanced spectrum
        enhanced_spectrum = apply_gain_and_phase(gain, extract_magnitude(spectrum),
                                                  extract_phase(spectrum))

        # -- BLOK 13: IFFT
        reconstructed_frames[m] = ifft_frame(enhanced_spectrum)

        prev_gain = gain.copy()
        prev_gain_smooth = gain_raw.copy()
        prev_gamma = curr_gamma.copy()

    # -- BLOK 7: OLA --
    # w_syn(n) = w(n) / Σ_l w²(n − l × hop_size)
    syn_win = synthesis_window(window, hop_size)
    # ŝ(n) = Σ_m ŝ(n, m) × w_syn(n − m × hop_size)
    enhanced = overlap_add(reconstructed_frames, hop_size, syn_win)
    return enhanced[:original_len]


# -----------------------------------------------------------------------
#  Public pipeline entry points
# -----------------------------------------------------------------------

def run_offline_deterministic(clean_path: str,
                              noise_path: str,
                              output_dir: str = "./output",
                              sample_rate: int = 16000) -> None:
    """
    Offline deterministic pipeline.

    noisy(n) = clean(n) + noise(n)
    """
    logger.info("=== Offline Deterministic ===")

    # ---- BLOK 1: Input Acquisition ----
    clean, sr_clean = read_wav(clean_path)
    noise, sr_noise = read_wav(noise_path)

    # Resample if necessary
    if sr_clean != sample_rate:
        clean = resample(clean, sr_clean, sample_rate)
    if sr_noise != sample_rate:
        noise = resample(noise, sr_noise, sample_rate)

    # Match lengths
    min_len = min(len(clean), len(noise))
    clean = clean[:min_len]
    noise = noise[:min_len]

    # Form noisy signal: y(n) = s(n) + d(n)
    noisy = clean + noise

    # Compute frame parameters: T_frame = 20 ms
    n_frame = int(sample_rate * 0.02)  # 20 ms frame
    hop = n_frame // 2  # 50% overlap

    logger.info("Sample rate: %d Hz, frame: %d samples, hop: %d", sample_rate, n_frame, hop)

    # ---- BLOK 2–7: Process ----
    t0 = time.perf_counter()
    enhanced = _process_frames(noisy, clean, noise, n_frame, hop)
    elapsed = time.perf_counter() - t0
    logger.info("Processing time: %.3f s", elapsed)

    # ---- Align lengths for metrics (BUG 4 fix) ----
    # Ensure clean, noisy, enhanced are all the same length before metrics
    eval_len = min(len(clean), len(noisy), len(enhanced))
    clean_eval = clean[:eval_len]
    noisy_eval = noisy[:eval_len]
    enhanced_eval = enhanced[:eval_len]

    # ---- BLOK 8: Evaluation (before normalization to preserve scale) ----
    metrics = {}
    try:
        metrics['pesq'] = compute_pesq(clean_eval, enhanced_eval, sample_rate)
        metrics['pesq_noisy'] = compute_pesq(clean_eval, noisy_eval, sample_rate)
        metrics['delta_pesq'] = compute_delta_pesq(metrics['pesq'], metrics['pesq_noisy'])
    except Exception as e:
        logger.warning("PESQ computation failed: %s", e)
        metrics['pesq'] = 'N/A'
        metrics['pesq_noisy'] = 'N/A'
        metrics['delta_pesq'] = 'N/A'

    try:
        metrics['stoi'] = compute_stoi(clean_eval, enhanced_eval, sample_rate)
        metrics['stoi_noisy'] = compute_stoi(clean_eval, noisy_eval, sample_rate)
        metrics['delta_stoi'] = compute_delta_stoi(metrics['stoi'], metrics['stoi_noisy'])
    except Exception as e:
        logger.warning("STOI computation failed: %s", e)
        metrics['stoi'] = 'N/A'
        metrics['stoi_noisy'] = 'N/A'
        metrics['delta_stoi'] = 'N/A'

    try:
        metrics['lsd'] = compute_lsd_framewise(clean_eval, enhanced_eval, n_frame, hop)
    except Exception as e:
        logger.warning("LSD computation failed: %s", e)
        metrics['lsd'] = 'N/A'

    # ---- Normalize for saving (after metrics) ----
    enhanced_norm = normalize_signal(enhanced)
    noisy_norm = normalize_signal(noisy)

    # ---- Save enhanced audio ----
    enh_dir = os.path.join(output_dir, "enhanced")
    os.makedirs(enh_dir, exist_ok=True)
    enh_path = os.path.join(enh_dir, "enhanced_deterministic.wav")
    write_wav(enh_path, enhanced_norm, sample_rate)
    logger.info("Enhanced audio saved: %s", enh_path)

    # Also save noisy for reference
    noisy_path = os.path.join(enh_dir, "noisy_deterministic.wav")
    write_wav(noisy_path, noisy_norm, sample_rate)

    # Plots (use normalized for visual consistency)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plot_comparison(clean_eval, noisy_eval, enhanced_eval, sample_rate, plots_dir)
    logger.info("Plots saved: %s", plots_dir)

    # Report
    reports_dir = os.path.join(output_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "report_deterministic.txt")
    report = generate_offline_report(metrics, plots_dir, report_path)
    print(report.encode('ascii', errors='replace').decode('ascii'))


def run_offline_stochastic(clean_path: str,
                           noise_path: str,
                           output_dir: str = "./output",
                           sample_rate: int = 16000) -> None:
    """
    Offline stochastic pipeline.

    noisy_synth(n) = clean(n) + wiener_synthetic_noise(n)
    """
    logger.info("=== Offline Stochastic ===")

    # ---- BLOK 1: Input Acquisition ----
    clean, sr_clean = read_wav(clean_path)
    noise, sr_noise = read_wav(noise_path)

    if sr_clean != sample_rate:
        clean = resample(clean, sr_clean, sample_rate)
    if sr_noise != sample_rate:
        noise = resample(noise, sr_noise, sample_rate)

    min_len = min(len(clean), len(noise))
    clean = clean[:min_len]
    noise = noise[:min_len]

    # Frame parameters: T_frame = 20 ms
    n_frame = int(sample_rate * 0.02)
    hop = n_frame // 2

    # Generate Wiener synthetic noise
    # D_synth(k) = G_wiener(k) × |D(k)| × e^(jφ_random(k))
    logger.info("Generating Wiener synthetic noise ...")
    synthetic_noise = generate_wiener_synthetic_noise(noise, clean, n_frame, hop)

    # Form synthetic noisy signal: y(n) = s(n) + d_synth(n)
    noisy = clean + synthetic_noise

    logger.info("Sample rate: %d Hz, frame: %d samples, hop: %d", sample_rate, n_frame, hop)

    # ---- BLOK 2–7: Process ----
    t0 = time.perf_counter()
    enhanced = _process_frames(noisy, clean, synthetic_noise, n_frame, hop)
    elapsed = time.perf_counter() - t0
    logger.info("Processing time: %.3f s", elapsed)

    # ---- Align lengths for metrics (BUG 4 fix) ----
    eval_len = min(len(clean), len(noisy), len(enhanced))
    clean_eval = clean[:eval_len]
    noisy_eval = noisy[:eval_len]
    enhanced_eval = enhanced[:eval_len]

    # ---- BLOK 8: Evaluation (before normalization) ----
    metrics = {}
    try:
        metrics['pesq'] = compute_pesq(clean_eval, enhanced_eval, sample_rate)
        metrics['pesq_noisy'] = compute_pesq(clean_eval, noisy_eval, sample_rate)
        metrics['delta_pesq'] = compute_delta_pesq(metrics['pesq'], metrics['pesq_noisy'])
    except Exception as e:
        logger.warning("PESQ computation failed: %s", e)
        metrics['pesq'] = 'N/A'
        metrics['pesq_noisy'] = 'N/A'
        metrics['delta_pesq'] = 'N/A'

    try:
        metrics['stoi'] = compute_stoi(clean_eval, enhanced_eval, sample_rate)
        metrics['stoi_noisy'] = compute_stoi(clean_eval, noisy_eval, sample_rate)
        metrics['delta_stoi'] = compute_delta_stoi(metrics['stoi'], metrics['stoi_noisy'])
    except Exception as e:
        logger.warning("STOI computation failed: %s", e)
        metrics['stoi'] = 'N/A'
        metrics['stoi_noisy'] = 'N/A'
        metrics['delta_stoi'] = 'N/A'

    try:
        metrics['lsd'] = compute_lsd_framewise(clean_eval, enhanced_eval, n_frame, hop)
    except Exception as e:
        logger.warning("LSD computation failed: %s", e)
        metrics['lsd'] = 'N/A'

    # ---- Normalize for saving (after metrics) ----
    enhanced_norm = normalize_signal(enhanced)
    noisy_norm = normalize_signal(noisy)

    # ---- Save ----
    enh_dir = os.path.join(output_dir, "enhanced")
    os.makedirs(enh_dir, exist_ok=True)
    enh_path = os.path.join(enh_dir, "enhanced_stochastic.wav")
    write_wav(enh_path, enhanced_norm, sample_rate)
    logger.info("Enhanced audio saved: %s", enh_path)

    noisy_path = os.path.join(enh_dir, "noisy_stochastic.wav")
    write_wav(noisy_path, noisy_norm, sample_rate)

    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plot_comparison(clean_eval, noisy_eval, enhanced_eval, sample_rate, plots_dir)
    logger.info("Plots saved: %s", plots_dir)

    reports_dir = os.path.join(output_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "report_stochastic.txt")
    report = generate_offline_report(metrics, plots_dir, report_path)
    print(report.encode('ascii', errors='replace').decode('ascii'))
