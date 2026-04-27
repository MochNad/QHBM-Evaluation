"""
evaluation/visualization.py — Spectrogram & waveform plotting.

Supports both offline (static) and realtime (live-updating) modes.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for file saves
import matplotlib.pyplot as plt


def plot_spectrogram(signal: np.ndarray,
                     fs: int,
                     title: str = "Spectrogram",
                     save_path: str | None = None) -> None:
    """
    Plot and optionally save a spectrogram of *signal*.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.specgram(signal, Fs=fs, NFFT=1024, noverlap=512, cmap='inferno')
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_waveform(signal: np.ndarray,
                  fs: int,
                  title: str = "Waveform",
                  save_path: str | None = None) -> None:
    """
    Plot and optionally save a waveform of *signal*.
    """
    t = np.arange(len(signal)) / fs
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, signal, linewidth=0.4, color='#2196F3')
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(t[0], t[-1])
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_comparison(clean: np.ndarray,
                    noisy: np.ndarray,
                    enhanced: np.ndarray,
                    fs: int,
                    save_dir: str) -> None:
    """
    Plot 3-panel comparison: clean vs noisy vs enhanced.

    Uses scipy.signal.spectrogram with:
      - Shared colour range across all panels for fair visual comparison
      - Silence rendered as black (low dB floor), not white holes.

    Generates:
      - spectrogram_comparison.png
      - waveform_comparison.png
    """
    import os
    from scipy.signal import spectrogram as scipy_spectrogram
    os.makedirs(save_dir, exist_ok=True)

    # ---------------------------------------------------------------
    #  Spectrogram comparison (shared dB scale)
    # ---------------------------------------------------------------
    nfft = 1024
    noverlap = 512
    titles = ["Clean", "Noisy", "Enhanced"]
    signals = [clean, noisy, enhanced]

    # Compute spectrograms for all three signals first
    spectrograms = []
    t_axes = []
    f_axes = []
    for sig in signals:
        f, t, Sxx = scipy_spectrogram(sig, fs=fs, nperseg=nfft,
                                      noverlap=noverlap, window='hamming')
        # Convert to dB with a floor so silence → black, not -inf → white
        Sxx_db = 10.0 * np.log10(np.maximum(Sxx, 1e-14))
        spectrograms.append(Sxx_db)
        t_axes.append(t)
        f_axes.append(f)

    # Shared colour scale across all 3 panels
    all_db = np.concatenate([s.ravel() for s in spectrograms])
    vmin = np.percentile(all_db, 1)   # 1st percentile as floor
    vmax = np.percentile(all_db, 99)  # 99th percentile as ceiling

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                             constrained_layout=True)
    for ax, Sxx_db, t, f, ttl in zip(axes, spectrograms,
                                      t_axes, f_axes, titles):
        im = ax.pcolormesh(t, f, Sxx_db, shading='gouraud',
                           cmap='inferno', vmin=vmin, vmax=vmax)
        ax.set_title(ttl, fontsize=13, fontweight='bold')
        ax.set_ylabel("Freq (Hz)")
        ax.set_ylim(0, fs / 2)

    axes[-1].set_xlabel("Time (s)")

    # Shared colourbar
    cbar = fig.colorbar(im, ax=axes, orientation='vertical',
                        fraction=0.02, pad=0.02)
    cbar.set_label("Power (dB)")

    fig.savefig(os.path.join(save_dir, "spectrogram_comparison.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------
    #  Waveform comparison
    # ---------------------------------------------------------------
    t_clean = np.arange(len(clean)) / fs
    t_noisy = np.arange(len(noisy)) / fs
    t_enh   = np.arange(len(enhanced)) / fs

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    colors = ['#4CAF50', '#F44336', '#2196F3']
    for ax, sig, t, ttl, c in zip(axes, signals,
                                    [t_clean, t_noisy, t_enh],
                                    titles, colors):
        ax.plot(t, sig, linewidth=0.4, color=c)
        ax.set_title(ttl, fontsize=13, fontweight='bold')
        ax.set_ylabel("Amplitude")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "waveform_comparison.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Realtime (live-updating) helpers — require interactive backend
# ---------------------------------------------------------------------------

_rt_fig = None
_rt_axes = None


def plot_realtime_spectrogram(buffer: np.ndarray, fs: int) -> None:
    """
    Update a live spectrogram figure with the latest audio buffer.

    Call repeatedly from the realtime loop.
    """
    global _rt_fig, _rt_axes
    try:
        plt.switch_backend('TkAgg')
    except Exception:
        return  # no display available — skip

    if _rt_fig is None:
        plt.ion()
        _rt_fig, _rt_axes = plt.subplots(2, 1, figsize=(10, 6))
        _rt_fig.suptitle("Realtime Monitor")

    ax = _rt_axes[0]
    ax.clear()
    ax.specgram(buffer, Fs=fs, NFFT=1024, noverlap=512, cmap='inferno')
    ax.set_title("Spectrogram")
    ax.set_ylabel("Freq (Hz)")

    _rt_fig.canvas.draw_idle()
    _rt_fig.canvas.flush_events()


def plot_realtime_waveform(buffer: np.ndarray, fs: int) -> None:
    """
    Update a live waveform figure with the latest audio buffer.
    """
    global _rt_fig, _rt_axes
    if _rt_fig is None or _rt_axes is None:
        return

    ax = _rt_axes[1]
    ax.clear()
    t = np.arange(len(buffer)) / fs
    ax.plot(t, buffer, linewidth=0.5, color='#2196F3')
    ax.set_title("Waveform")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")

    _rt_fig.canvas.draw_idle()
    _rt_fig.canvas.flush_events()
