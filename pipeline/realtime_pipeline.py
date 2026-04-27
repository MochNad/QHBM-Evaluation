"""
pipeline/realtime_pipeline.py — Realtime streaming pipeline.

Captures from microphone, processes frame-by-frame, plays to speaker.
"""

import time
import logging
import numpy as np

from core.dsp import (
    hamming_window, apply_window, fft_frame, compute_psd,
    extract_phase, extract_magnitude,
)
from core.vad import (
    compute_frame_energy, compute_sfm, vad_decision,
    compute_delta_snr, compute_delta_sfm, estimate_noise_threshold,
)
from core.wiener import (
    compute_posteriori_snr,
    decision_directed_snr,
    smooth_noise_psd,
    bias_compensated_min_stats,
    wiener_gain_with_floor,
    smooth_gain_temporal,
)
from core.qhbm import QHBMOptimizer
from core.triggering import (
    compute_spectral_mean, compute_delta_y, should_trigger,
)
from core.reconstruction import (
    apply_gain_and_phase, ifft_frame, synthesis_window,
)

from io_handler.device_io import AudioStream
from io_handler.codec import opus_encode, opus_decode
from evaluation.metrics import compute_latency, compute_jitter, compute_mean_jitter
from evaluation.visualization import plot_realtime_spectrogram, plot_realtime_waveform
from evaluation.report import generate_realtime_report

logger = logging.getLogger("qhbm")


def run_realtime(input_device: int,
                 output_device: int,
                 sample_rate: int = 48000,
                 frame_size: int = 960,
                 overlap: float = 0.5) -> None:
    """
    Realtime speech enhancement loop.

    Captures frame → BLOK 2–7 → playback, with latency/jitter monitoring.

    Press Ctrl+C to stop.
    """
    n_frame = frame_size
    hop_size = int(n_frame * (1 - overlap))

    logger.info("=== Realtime Mode ===")
    logger.info("Input device: %d, Output device: %d", input_device, output_device)
    logger.info("Sample rate: %d Hz, frame: %d samples", sample_rate, n_frame)

    window = hamming_window(n_frame)
    syn_win = synthesis_window(window, hop_size)

    # State
    L = 15
    prev_gain = None
    prev_gamma = None
    prev_spectral_mean = 0.0
    prev_snr = 0.0
    prev_sfm = 0.5
    theta_star = np.array([0.97, 0.92, 0.60, 0.03])   # [α_M, λ_DD, α_smooth, β_floor]
    delta_threshold = 0.1

    qhbm = QHBMOptimizer(n_workers=20, max_iter=10, dim=4, time_limit_ms=16.0)

    latencies = []
    # Smoothed PSD history for bias-compensated min-stats (Block 5, new diagram)
    psd_smooth_history: list = []
    noise_psd_smooth = None       # shape (K,), initialised on first frame
    prev_gain_smooth = None       # temporal smoothing state: tracks gain_raw

    # Buffer for overlap-add (simple: output the centre of the frame)
    prev_frame_tail = np.zeros(hop_size)

    # Open streams
    stream = AudioStream(input_device, output_device, sample_rate, n_frame)
    stream.start()

    logger.info("Streaming started. Press Ctrl+C to stop.")
    session_start = time.perf_counter()
    frame_count = 0
    viz_counter = 0
    display_buffer = np.zeros(0)

    try:
        while True:
            t_input = time.perf_counter()

            # Capture
            in_frame = stream.read()

            # BLOK 2: Windowing + FFT
            windowed = apply_window(in_frame, window)
            spectrum = fft_frame(windowed)
            psd = compute_psd(spectrum)

            # BLOK 3: Noise Analysis & VAD
            energy = compute_frame_energy(spectrum)
            sfm = compute_sfm(spectrum)

            alpha_m, lambda_dd, alpha_smooth, beta_floor = theta_star

            # Block 5 (new): exponential PSD smoothing → bias-compensated min-stats
            if noise_psd_smooth is None:
                noise_psd_smooth = psd.copy()
            noise_psd_smooth = smooth_noise_psd(noise_psd_smooth, psd, alpha_m)
            psd_smooth_history.append(noise_psd_smooth.copy())
            if len(psd_smooth_history) > L:
                psd_smooth_history.pop(0)

            psd_smooth_stack = np.array(psd_smooth_history)
            noise_psd = bias_compensated_min_stats(psd_smooth_stack, b_min=1.5)

            signal_psd_est = np.maximum(psd - noise_psd, 0)
            safe_noise = np.maximum(np.mean(noise_psd), 1e-30)
            snr = float(10.0 * np.log10(np.mean(signal_psd_est) / safe_noise + 1e-30))

            vad_thr = estimate_noise_threshold(noise_psd)
            is_speech = vad_decision(energy, vad_thr)

            delta_snr = compute_delta_snr(snr, prev_snr)
            delta_sfm_val = compute_delta_sfm(sfm, prev_sfm)
            spectral_mean = compute_spectral_mean(spectrum)
            d_y = compute_delta_y(spectral_mean, prev_spectral_mean)

            # BLOK 6: Dynamic triggering
            trigger = should_trigger(d_y, delta_threshold, snr, delta_sfm_val)

            # BLOK 9: QHBM (realtime — no clean reference)
            if trigger and is_speech:
                theta_star = qhbm.optimize(
                    None, spectrum, noise_psd,
                    prev_gain, prev_gamma, snr=snr,
                )
                alpha_m, lambda_dd, alpha_smooth, beta_floor = theta_star

            # BLOK 8/10: Wiener filter with new gain formula
            curr_gamma = compute_posteriori_snr(psd, noise_psd)

            if prev_gain is None:
                prev_gain = np.ones_like(curr_gamma)
                prev_gamma = curr_gamma.copy()
            if prev_gain_smooth is None:
                prev_gain_smooth = np.ones_like(curr_gamma)

            xi = decision_directed_snr(prev_gain, prev_gamma, curr_gamma, lambda_dd)
            gain_raw = wiener_gain_with_floor(xi, beta_floor)
            # Use prev_gain_smooth (tracks gain_raw) so speech onset after silence
            # is not suppressed by the VAD-clamped output of the previous frame.
            gain = smooth_gain_temporal(prev_gain_smooth, gain_raw, alpha_smooth)

            magnitude = extract_magnitude(spectrum)
            phase = extract_phase(spectrum)
            enhanced_spectrum = apply_gain_and_phase(gain, magnitude, phase)

            # BLOK 7: IFFT
            out_frame = ifft_frame(enhanced_spectrum)

            # Simple cross-fade with previous tail
            out_frame[:hop_size] = (
                out_frame[:hop_size] * syn_win[:hop_size]
                + prev_frame_tail * syn_win[hop_size:]
            )
            prev_frame_tail = out_frame[hop_size:].copy()

            # Playback
            stream.write(np.clip(out_frame, -1.0, 1.0))

            t_output = time.perf_counter()
            lat = compute_latency(t_input, t_output)
            latencies.append(lat)

            # Update state
            prev_gain = gain.copy()
            prev_gain_smooth = gain_raw.copy()   # un-clamped Wiener gain for temporal smoothing
            prev_gamma = curr_gamma.copy()
            prev_spectral_mean = spectral_mean
            prev_snr = snr
            prev_sfm = sfm
            frame_count += 1

            # Periodic live visualisation (every ~50 frames)
            viz_counter += 1
            display_buffer = np.concatenate([display_buffer, out_frame])
            if len(display_buffer) > sample_rate * 2:
                display_buffer = display_buffer[-sample_rate * 2:]
            if viz_counter % 50 == 0:
                try:
                    plot_realtime_spectrogram(display_buffer, sample_rate)
                    plot_realtime_waveform(display_buffer, sample_rate)
                except Exception:
                    pass  # no display — silently skip

    except KeyboardInterrupt:
        logger.info("Ctrl+C received — stopping.")
    finally:
        stream.stop()

    # Session report
    session_duration = time.perf_counter() - session_start
    lat_arr = np.array(latencies)
    jit_arr = compute_jitter(lat_arr) if len(lat_arr) > 1 else np.array([])

    report = generate_realtime_report(lat_arr, jit_arr, session_duration)
    print(report)
