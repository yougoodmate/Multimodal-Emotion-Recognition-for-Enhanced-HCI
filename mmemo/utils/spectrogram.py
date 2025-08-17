# mmemo/utils/spectrogram.py
from __future__ import annotations
import torch
import numpy as np

def hz_to_mel(f):
    return 2595.0 * torch.log10(torch.tensor(1.0) + f / 700.0)

def mel_to_hz(m):
    return 700.0 * (10**(m/2595.0) - 1.0)

def mel_filterbank(n_fft: int, n_mels: int, sr: int, fmin: float = 0.0, fmax: float | None = None) -> torch.Tensor:
    if fmax is None:
        fmax = sr / 2
    m_min = 2595 * torch.log10(torch.tensor(1.0) + torch.tensor(fmin) / 700)
    m_max = 2595 * torch.log10(torch.tensor(1.0) + torch.tensor(fmax) / 700)
    m_points = torch.linspace(m_min, m_max, n_mels + 2)
    f_points = 700 * (10**(m_points/2595) - 1)
    bins = torch.floor((n_fft + 1) * f_points / sr).long()

    fb = torch.zeros(n_mels, n_fft//2 + 1)
    for m in range(1, n_mels + 1):
        f_m_minus = bins[m - 1].item()
        f_m = bins[m].item()
        f_m_plus = bins[m + 1].item()

        if f_m_minus == f_m: f_m -= 1
        if f_m == f_m_plus: f_m_plus += 1

        for k in range(f_m_minus, f_m):
            fb[m-1, k] = (k - f_m_minus) / max(1, f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            fb[m-1, k] = (f_m_plus - k) / max(1, f_m_plus - f_m)
    return fb

def log_mel_spectrogram(waveform: torch.Tensor, sr: int, n_fft: int = 512, hop_length: int = 160, win_length: int = 400, n_mels: int = 64) -> torch.Tensor:
    """waveform: (T,) float32 in [-1,1]. Returns (n_mels, time)."""
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    window = torch.hann_window(win_length)
    spec = torch.stft(waveform, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window, center=True, return_complex=True)
    power = (spec.real**2 + spec.imag**2)
    power = power[:, :n_fft//2+1, :]
    fb = mel_filterbank(n_fft, n_mels, sr).to(power.device)
    mel = torch.matmul(fb, power.squeeze(0))
    mel = torch.clamp(mel, min=1e-10)
    logmel = torch.log(mel)
    return logmel
