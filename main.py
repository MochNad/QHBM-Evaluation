#!/usr/bin/env python3
"""
main.py — Entry point CLI for the QHBM Speech Enhancement System.

Usage:
    python main.py offline  --clean-path ... --noise-path ... [--deterministic | --stochastic]
    python main.py realtime --input-device ID --output-device ID
    python main.py realtime --list-devices

See DESIGN.md §3 for full argument reference.
"""

import argparse
import sys

from utils.logger import setup_logger


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with offline/realtime sub-commands."""

    parser = argparse.ArgumentParser(
        prog="main.py",
        description="QHBM Speech Enhancement System",
    )

    # Global options
    parser.add_argument(
        "--frame-size", type=int, default=960,
        help="Ukuran frame dalam sampel (default: 960)",
    )
    parser.add_argument(
        "--overlap", type=float, default=0.5,
        help="Rasio overlap (default: 0.5)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Mode verbose logging",
    )

    subparsers = parser.add_subparsers(dest="mode", help="Mode operasi")

    # ---- Offline sub-command ----
    offline = subparsers.add_parser("offline", help="Mode offline")
    offline.add_argument(
        "--clean-path", type=str, required=True,
        help="Path ke file audio bersih (WAV)",
    )
    offline.add_argument(
        "--noise-path", type=str, required=True,
        help="Path ke file audio noise (WAV)",
    )

    sub_mode = offline.add_mutually_exclusive_group(required=True)
    sub_mode.add_argument(
        "--deterministic", action="store_true",
        help="Mode deterministik: clean + noise = noisy",
    )
    sub_mode.add_argument(
        "--stochastic", action="store_true",
        help="Mode stokastik: clean + synthetic wiener noise = noisy",
    )

    offline.add_argument(
        "--output-dir", type=str, default="./output",
        help="Direktori output (default: ./output)",
    )
    offline.add_argument(
        "--sample-rate", type=int, default=16000,
        help="Sample rate (default: 16000)",
    )

    # ---- Realtime sub-command ----
    realtime = subparsers.add_parser("realtime", help="Mode realtime")
    realtime.add_argument(
        "--input-device", type=int, default=None,
        help="Device ID perangkat input (microphone)",
    )
    realtime.add_argument(
        "--output-device", type=int, default=None,
        help="Device ID perangkat output (speaker)",
    )
    realtime.add_argument(
        "--sample-rate", type=int, default=48000,
        help="Sample rate (default: 48000)",
    )
    realtime.add_argument(
        "--list-devices", action="store_true",
        help="Tampilkan daftar perangkat audio yang tersedia",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Setup logging
    logger = setup_logger(verbose=args.verbose)

    if args.mode is None:
        parser.print_help()
        sys.exit(1)

    # ---- Offline ----
    if args.mode == "offline":
        from pipeline.offline_pipeline import (
            run_offline_deterministic,
            run_offline_stochastic,
        )

        if args.deterministic:
            run_offline_deterministic(
                clean_path=args.clean_path,
                noise_path=args.noise_path,
                output_dir=args.output_dir,
                sample_rate=args.sample_rate,
            )
        else:
            run_offline_stochastic(
                clean_path=args.clean_path,
                noise_path=args.noise_path,
                output_dir=args.output_dir,
                sample_rate=args.sample_rate,
            )

    # ---- Realtime ----
    elif args.mode == "realtime":
        if args.list_devices:
            from io_handler.device_io import list_audio_devices
            print(list_audio_devices())
            sys.exit(0)

        if args.input_device is None or args.output_device is None:
            print("ERROR: --input-device dan --output-device harus diberikan "
                  "untuk mode realtime.\n"
                  "Gunakan --list-devices untuk melihat perangkat yang tersedia.")
            sys.exit(1)

        from pipeline.realtime_pipeline import run_realtime

        run_realtime(
            input_device=args.input_device,
            output_device=args.output_device,
            sample_rate=args.sample_rate,
            frame_size=args.frame_size,
            overlap=args.overlap,
        )


if __name__ == "__main__":
    main()
