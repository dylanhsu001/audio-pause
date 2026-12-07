"""窗函數、STFT / ISTFT、overlap-add 工具。"""

from __future__ import annotations

import numpy as np
from scipy.signal import get_window


def hann(n: int) -> np.ndarray:
    """週期性 Hann 窗（適合 overlap-add）。"""
    return get_window("hann", n, fftbins=True)


def frame_before(x: np.ndarray, end: int, n: int) -> np.ndarray:
    """取 x[end-n:end]，不看 end 之後的樣本；前面不夠長就補零。"""
    end = int(np.clip(end, 0, len(x)))
    start = end - n
    if start >= 0:
        return x[start:end].astype(float)
    out = np.zeros(n)
    out[-end or n:] = x[:end]
    return out


class OverlapAdder:
    """串流式 overlap-add：每 push 一個 frame，吐出 hop 個已經疊完的樣本。"""

    def __init__(self, n_fft: int, hop: int):
        self.n_fft = n_fft
        self.hop = hop
        self._buf = np.zeros(n_fft)

    def push(self, frame: np.ndarray) -> np.ndarray:
        self._buf += frame
        out = self._buf[: self.hop].copy()
        self._buf[: -self.hop] = self._buf[self.hop :]
        self._buf[-self.hop :] = 0.0
        return out
