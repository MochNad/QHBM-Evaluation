"""
io_handler/device_io.py — Real-time audio device I/O via sounddevice.
"""

import numpy as np

try:
    import sounddevice as sd
    _HAS_SD = True
except ImportError:
    _HAS_SD = False


def list_audio_devices() -> str:
    """
    Return a human-readable listing of available audio devices.
    """
    if not _HAS_SD:
        return "sounddevice not installed — cannot list devices."
    return str(sd.query_devices())


def capture_frame(device_id: int,
                  n_frame: int,
                  sample_rate: int) -> np.ndarray:
    """
    Capture a single frame (blocking) from the given input device.

    Returns a 1-D float64 array of length *n_frame*.
    """
    if not _HAS_SD:
        raise RuntimeError("sounddevice is required for realtime capture.")
    recording = sd.rec(n_frame,
                       samplerate=sample_rate,
                       channels=1,
                       device=device_id,
                       dtype='float64')
    sd.wait()
    return recording.flatten()


def playback_frame(frame: np.ndarray,
                   device_id: int,
                   sample_rate: int) -> None:
    """
    Play a single frame (blocking) on the given output device.
    """
    if not _HAS_SD:
        raise RuntimeError("sounddevice is required for realtime playback.")
    sd.play(frame, samplerate=sample_rate, device=device_id)
    sd.wait()


class AudioStream:
    """
    Wrapper around sounddevice for duplex (input+output) streaming.

    Usage
    -----
        stream = AudioStream(input_device, output_device, sr, frame_size)
        stream.start()
        ...
        in_frame = stream.read()
        stream.write(out_frame)
        ...
        stream.stop()
    """

    def __init__(self,
                 input_device: int,
                 output_device: int,
                 sample_rate: int,
                 frame_size: int):
        if not _HAS_SD:
            raise RuntimeError("sounddevice is required for AudioStream.")
        self.input_device = input_device
        self.output_device = output_device
        self.sample_rate = sample_rate
        self.frame_size = frame_size

        self._input_stream = None
        self._output_stream = None

    def start(self) -> None:
        """Open and start the input/output streams."""
        self._input_stream = sd.InputStream(
            device=self.input_device,
            samplerate=self.sample_rate,
            channels=1,
            blocksize=self.frame_size,
            dtype='float64',
        )
        self._output_stream = sd.OutputStream(
            device=self.output_device,
            samplerate=self.sample_rate,
            channels=1,
            blocksize=self.frame_size,
            dtype='float64',
        )
        self._input_stream.start()
        self._output_stream.start()

    def read(self) -> np.ndarray:
        """Read one frame from the input stream."""
        data, _ = self._input_stream.read(self.frame_size)
        return data.flatten()

    def write(self, frame: np.ndarray) -> None:
        """Write one frame to the output stream."""
        self._output_stream.write(frame.reshape(-1, 1))

    def stop(self) -> None:
        """Stop and close streams."""
        if self._input_stream is not None:
            self._input_stream.stop()
            self._input_stream.close()
        if self._output_stream is not None:
            self._output_stream.stop()
            self._output_stream.close()

    @property
    def active(self) -> bool:
        """True if streams are running."""
        if self._input_stream is None:
            return False
        return self._input_stream.active and self._output_stream.active
