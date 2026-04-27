"""
evaluation/report.py — Report generation for offline & realtime modes.
"""

import os
import numpy as np
from datetime import datetime


def generate_offline_report(metrics: dict,
                            plots_dir: str,
                            output_path: str | None = None) -> str:
    """
    Generate a text report for offline evaluation.

    Parameters
    ----------
    metrics    : dict with keys like 'pesq', 'stoi', 'lsd',
                 'delta_pesq', 'delta_stoi', 'pesq_noisy', 'stoi_noisy'.
    plots_dir  : path to directory containing saved plots.
    output_path: optional file path to write the report to.

    Returns
    -------
    report : formatted report string.
    """
    lines = [
        "=" * 60,
        "  QHBM Speech Enhancement — Offline Evaluation Report",
        "=" * 60,
        f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "-" * 60,
        "",
        "  Quality Metrics",
        "  ───────────────",
        f"  PESQ (enhanced)  : {metrics.get('pesq', 'N/A'):.4f}" if isinstance(metrics.get('pesq'), (int, float)) else f"  PESQ (enhanced)  : {metrics.get('pesq', 'N/A')}",
        f"  PESQ (noisy)     : {metrics.get('pesq_noisy', 'N/A'):.4f}" if isinstance(metrics.get('pesq_noisy'), (int, float)) else f"  PESQ (noisy)     : {metrics.get('pesq_noisy', 'N/A')}",
        f"  ΔPESQ            : {metrics.get('delta_pesq', 'N/A'):.4f}" if isinstance(metrics.get('delta_pesq'), (int, float)) else f"  ΔPESQ            : {metrics.get('delta_pesq', 'N/A')}",
        "",
        f"  STOI (enhanced)  : {metrics.get('stoi', 'N/A'):.4f}" if isinstance(metrics.get('stoi'), (int, float)) else f"  STOI (enhanced)  : {metrics.get('stoi', 'N/A')}",
        f"  STOI (noisy)     : {metrics.get('stoi_noisy', 'N/A'):.4f}" if isinstance(metrics.get('stoi_noisy'), (int, float)) else f"  STOI (noisy)     : {metrics.get('stoi_noisy', 'N/A')}",
        f"  ΔSTOI            : {metrics.get('delta_stoi', 'N/A'):.4f}" if isinstance(metrics.get('delta_stoi'), (int, float)) else f"  ΔSTOI            : {metrics.get('delta_stoi', 'N/A')}",
        "",
        f"  LSD (dB)         : {metrics.get('lsd', 'N/A'):.4f}" if isinstance(metrics.get('lsd'), (int, float)) else f"  LSD (dB)         : {metrics.get('lsd', 'N/A')}",
        "",
        "  Plots saved to:",
        f"    {plots_dir}",
        "",
        "=" * 60,
    ]
    report = "\n".join(lines)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)

    return report


def generate_realtime_report(latencies: np.ndarray,
                             jitters: np.ndarray,
                             duration: float,
                             output_path: str | None = None) -> str:
    """
    Generate a text report for realtime evaluation.

    Parameters
    ----------
    latencies   : 1-D array of per-frame latencies (seconds).
    jitters     : 1-D array of per-frame jitter values (seconds).
    duration    : total session duration (seconds).
    output_path : optional file path to write the report to.

    Returns
    -------
    report : formatted report string.
    """
    lat_ms = latencies * 1000 if len(latencies) > 0 else np.array([])
    jit_ms = jitters * 1000 if len(jitters) > 0 else np.array([])

    lines = [
        "=" * 60,
        "  QHBM Speech Enhancement — Realtime Evaluation Report",
        "=" * 60,
        f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Duration  : {duration:.2f} s",
        f"  Frames    : {len(latencies)}",
        "-" * 60,
        "",
        "  Latency (ms)",
        "  ─────────────",
        f"  Mean   : {np.mean(lat_ms):.2f}" if len(lat_ms) > 0 else "  Mean   : N/A",
        f"  Median : {np.median(lat_ms):.2f}" if len(lat_ms) > 0 else "  Median : N/A",
        f"  Max    : {np.max(lat_ms):.2f}" if len(lat_ms) > 0 else "  Max    : N/A",
        f"  Min    : {np.min(lat_ms):.2f}" if len(lat_ms) > 0 else "  Min    : N/A",
        "",
        "  Jitter (ms)",
        "  ────────────",
        f"  Mean   : {np.mean(jit_ms):.2f}" if len(jit_ms) > 0 else "  Mean   : N/A",
        f"  Max    : {np.max(jit_ms):.2f}" if len(jit_ms) > 0 else "  Max    : N/A",
        "",
        "=" * 60,
    ]
    report = "\n".join(lines)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)

    return report
