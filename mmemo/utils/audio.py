# mmemo/utils/audio.py
from __future__ import annotations
import wave
import struct
import numpy as np
from typing import Tuple

def read_wav_mono_16k(path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Load a mono WAV file with Python stdlib. If not mono/16k, rudimentary conversion.
    Returns float32 waveform in [-1, 1] and sample rate.
    """
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        frames = wf.readframes(n_frames)

    if sampwidth == 2:
        dtype = np.int16
        audio = np.frombuffer(frames, dtype=dtype).astype(np.float32)
        audio /= 32768.0
    else:
        # Fallback: assume 16-bit-like scaling
        audio = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128.0) / 128.0

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    if framerate != target_sr:
        # Very simple linear resample
        x_old = np.linspace(0, 1, len(audio), endpoint=False)
        x_new = np.linspace(0, 1, int(len(audio) * target_sr / framerate), endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        framerate = target_sr

    return audio, framerate

def write_wav_mono_16k(path: str, audio: np.ndarray, sr: int = 16000) -> None:
    """Write mono 16-bit PCM WAV via stdlib."""
    audio = np.clip(audio, -1.0, 1.0)
    pcm16 = (audio * 32767.0).astype(np.int16).tobytes()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16)
