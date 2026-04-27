"""
io_handler/codec.py — OPUS encoder / decoder wrapper.

Falls back to pass-through if opuslib or libopus is unavailable.
"""

import struct
import numpy as np

try:
    import opuslib
    _HAS_OPUS = True
except Exception:
    _HAS_OPUS = False


# ---------------------------------------------------------------------------
# Encoder / Decoder singletons (lazy-init)
# ---------------------------------------------------------------------------
_encoders: dict = {}
_decoders: dict = {}


def _get_encoder(sample_rate: int, channels: int = 1):
    key = (sample_rate, channels)
    if key not in _encoders:
        _encoders[key] = opuslib.Encoder(sample_rate, channels, opuslib.APPLICATION_VOIP)
    return _encoders[key]


def _get_decoder(sample_rate: int, channels: int = 1):
    key = (sample_rate, channels)
    if key not in _decoders:
        _decoders[key] = opuslib.Decoder(sample_rate, channels)
    return _decoders[key]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def opus_encode(pcm_frame: np.ndarray, sample_rate: int) -> bytes:
    """
    Encode a PCM frame to OPUS.

    Parameters
    ----------
    pcm_frame   : 1-D float64 array.
    sample_rate : sample rate (must be 8000/12000/16000/24000/48000).

    Returns
    -------
    encoded : OPUS-encoded bytes, or raw PCM bytes if opuslib unavailable.
    """
    if not _HAS_OPUS:
        # Fallback: pack as raw int16 little-endian
        pcm_int16 = np.clip(pcm_frame * 32767, -32768, 32767).astype(np.int16)
        return pcm_int16.tobytes()

    enc = _get_encoder(sample_rate)
    pcm_int16 = np.clip(pcm_frame * 32767, -32768, 32767).astype(np.int16)
    return enc.encode(pcm_int16.tobytes(), len(pcm_int16))


def opus_decode(encoded: bytes,
                sample_rate: int,
                frame_size: int = 960) -> np.ndarray:
    """
    Decode OPUS bytes back to a PCM float64 array.

    Parameters
    ----------
    encoded     : OPUS-encoded bytes (or raw int16 bytes if fallback).
    sample_rate : sample rate.
    frame_size  : expected number of samples per frame.

    Returns
    -------
    pcm_frame : 1-D float64 array.
    """
    if not _HAS_OPUS:
        # Fallback: unpack raw int16
        pcm_int16 = np.frombuffer(encoded, dtype=np.int16)
        return pcm_int16.astype(np.float64) / 32767.0

    dec = _get_decoder(sample_rate)
    pcm_bytes = dec.decode(encoded, frame_size)
    pcm_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
    return pcm_int16.astype(np.float64) / 32767.0
