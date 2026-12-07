"""雜訊：頻域遮掉峰值主瓣的殘差、頻譜包絡、隨機相位合成。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d


def noise_psd(
    spectra: list[np.ndarray],
    window: np.ndarray,
    fs: int,
    sine_freqs: np.ndarray,
    mask_bins: float = 4.0,
    smooth_hz: float = 100.0,
    clip: float | None = None,
    median_hz: float = 300.0,
) -> np.ndarray:
    """從分析用的頻譜估雜訊的功率包絡，不做時域相減。

    1. 各 frame 的功率取平均。
    2. 遮掉每個正弦主瓣（左右各 mask_bins 個未補零的 bin，Blackman-Harris 的主瓣剛好是 4），
       用兩側的值在 log 域內插補上。
    3. 頻軸移動平均把包絡抹平（對功率平均，能量不變）。
    沒被當成正弦的峰會留在包絡裡變成窄頻雜訊，能量不會不見。
    clip 不是 None 時，在抹平之前把超過局部中位數 clip 倍的窄峰壓回去（會丟掉能量，預設不用）。
    回傳和頻譜同樣解析度的陣列，單位是「每個樣本的變異數」：變異數 s2 的白雜訊會得到平的 s2。
    """
    P = np.mean([np.abs(X) ** 2 for X in spectra], axis=0) / np.sum(window**2)
    nb = len(P)
    nfft = 2 * (nb - 1)
    df = fs / nfft
    pad = nfft // len(window)

    valid = np.ones(nb, dtype=bool)
    half = int(round(mask_bins * pad))
    for k in np.round(np.asarray(sine_freqs) / df).astype(int):
        valid[max(0, k - half) : k + half + 1] = False
    idx = np.arange(nb)
    if valid.any() and not valid.all():
        logp = np.interp(idx, idx[valid], np.log(P[valid] + 1e-30))
        P = np.exp(logp)

    if clip is not None:
        size = max(3, int(median_hz / df) | 1)
        P = np.minimum(P, clip * median_filter(P, size=size, mode="nearest"))
    return uniform_filter1d(P, size=max(1, int(smooth_hz / df)), mode="nearest")


def envelope_on_grid(psd: np.ndarray, n_fft: int) -> np.ndarray:
    """把功率包絡換成 n_fft 點 rfft 格點上的振幅包絡（每個樣本的標準差），shape (n_fft//2+1,)。"""
    src = np.linspace(0.0, 1.0, len(psd))
    dst = np.linspace(0.0, 1.0, n_fft // 2 + 1)
    return np.sqrt(np.interp(dst, src, psd))
