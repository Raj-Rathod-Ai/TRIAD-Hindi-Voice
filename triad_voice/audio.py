import math
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

def load_wave(path, rate):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError(f"Invalid recording: {path}")
    x = torch.from_numpy(x.mean(axis=1))
    if sr != rate:
        size = max(1, round(x.numel() * rate / sr))
        x = F.interpolate(x[None, None], size=size, mode="linear", align_corners=False)[0, 0]
    if x.abs().max() < 1e-5:
        raise ValueError(f"Silent recording: {path}")
    return x / x.abs().max().clamp_min(0.1) * 0.9

def spectrogram(wave, cfg):
    n, h = cfg["n_fft"], cfg["hop"]
    if wave.numel() <= n // 2:
        raise ValueError("Recording too short")
    win = torch.hann_window(n, device=wave.device)
    mag = torch.stft(wave, n_fft=n, hop_length=h, window=win,
                     return_complex=True).abs()
    return ((mag.clamp_min(1e-5).log10() + 5.0) / 8.0).clamp(0, 1).T.contiguous()

@torch.no_grad()
def reconstruct(spec, cfg):
    n, h = cfg["n_fft"], cfg["hop"]
    if spec.ndim != 2 or spec.shape[0] < 2:
        raise ValueError("Expected at least two spectrogram frames")
    mag = torch.pow(10.0, spec.T.float().clamp(0, 1) * 8.0 - 5.0)
    win = torch.hann_window(n, device=mag.device)
    phase = torch.rand_like(mag) * (2 * math.pi)
    estimate = torch.polar(mag, phase)
    length = (mag.shape[1] - 1) * h
    for _ in range(cfg["griffin_lim_iters"]):
        wave = torch.istft(estimate, n_fft=n, hop_length=h, window=win, length=length)
        rebuilt = torch.stft(wave, n_fft=n, hop_length=h, window=win, return_complex=True,
                             pad_mode="constant")
        estimate = mag * rebuilt / rebuilt.abs().clamp_min(1e-8)
    wave = torch.istft(estimate, n_fft=n, hop_length=h, window=win, length=length)
    if not torch.isfinite(wave).all():
        raise RuntimeError("Invalid reconstructed waveform")
    return wave / wave.abs().max().clamp_min(1e-6) * 0.9
