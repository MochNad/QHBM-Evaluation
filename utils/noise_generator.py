"""
utils/noise_generator.py — Wiener synthetic noise generation for stochastic mode.

Generates synthetic noise from noise spectral profile with random phase.
"""

import numpy as np

from core.dsp import (
    hamming_window, frame_signal, apply_window,
    fft_frame, compute_psd, extract_magnitude,
)
from core.wiener import wiener_gain
from core.reconstruction import ifft_frame, synthesis_window, overlap_add


def generate_wiener_synthetic_noise(noise: np.ndarray,
                                    clean: np.ndarray,
                                    n_frame: int = 960,
                                    hop_size: int = 480) -> np.ndarray:
    """
    Generate Wiener synthetic noise for stochastic mode.

    1. Estimate Wiener gain from clean+noise.
    2. Apply gain to noise spectrum.
    3. Replace phase with uniform random phase ∈ [0, 2π).
    4. IFFT + OLA to reconstruct synthetic noise.

    D_synth(k) = G_wiener(k) × |D(k)| × e^(jφ_random(k))
    d_synth(n) = IFFT{D_synth(k)}

    Parameters
    ----------
    noise    : 1-D noise signal.
    clean    : 1-D clean signal (same length as noise).
    n_frame  : frame length in samples.
    hop_size : hop size in samples.

    Returns
    -------
    synthetic_noise : 1-D synthetic noise signal (same length as noise).
    """
    original_len = len(noise)

    window = hamming_window(n_frame)

    # Frame both signals
    noise_frames = frame_signal(noise, n_frame, hop_size)
    clean_frames = frame_signal(clean, n_frame, hop_size)

    n_frames = noise_frames.shape[0]
    synth_frames = np.zeros_like(noise_frames)

    for m in range(n_frames):
        # Window
        noise_w = apply_window(noise_frames[m], window)
        clean_w = apply_window(clean_frames[m], window)

        # FFT
        N_spec = fft_frame(noise_w)
        S_spec = fft_frame(clean_w)

        # PSD
        psd_noise = compute_psd(N_spec)
        psd_clean = compute_psd(S_spec)

        # A priori SNR proxy (clean / noise)
        safe_noise = np.maximum(psd_noise, 1e-30)
        xi = psd_clean / safe_noise

        # Wiener gain
        gain = wiener_gain(xi)

        # Apply gain to noise magnitude, randomise phase
        noise_mag = extract_magnitude(N_spec)
        random_phase = np.random.uniform(0, 2 * np.pi, size=noise_mag.shape)

        D_synth = gain * noise_mag * np.exp(1j * random_phase)

        # IFFT
        synth_frames[m] = ifft_frame(D_synth)

    # Overlap-add
    syn_win = synthesis_window(window, hop_size)
    synthetic_noise = overlap_add(synth_frames, hop_size, syn_win)

    # Trim to original length
    synthetic_noise = synthetic_noise[:original_len]

    return synthetic_noise
