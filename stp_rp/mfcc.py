"""48 kHz mono PCM to 100 x 32 MFCC with valid-frame tracking."""

import math
import numpy as np
from scipy import fft, signal


def mel_filter():
    freqs = np.arange(201) * 40
    edges = 700 * np.expm1(np.linspace(0, np.log1p(8000 / 700), 66))
    down = (freqs[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
    up = (edges[2:, None] - freqs[None, :]) / (edges[2:, None] - edges[1:-1, None])
    return (np.maximum(np.minimum(up, down), 0) * (2 / (edges[2:] - edges[:-2]))[:, None]).astype(
        "f"
    )


hann = signal.windows.hann(400, sym=False).astype("f")
mel = mel_filter()


def extract(raw):
    if not 0 < len(raw) <= 48000:
        raise ValueError("Expected at most one second of 48 kHz mono samples")
    sig = signal.resample_poly(raw, 1, 3)
    end = math.ceil(len(sig) / 160)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(sig, (0, 16240 - len(sig))), 400)[
        ::160
    ]
    power = np.abs(fft.rfft(frames * hann, axis=-1)) ** 2
    mf = fft.dct(np.log(np.maximum(power @ mel.T, 1e-10)), type=2, norm="ortho", axis=-1)[:, :32]
    return mf[:end]
