"""暫態：onset 偵測、往回找穩態片段。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stft import hann


def onset_times(
    x: np.ndarray,
    fs: int,
    t_start: float,
    t_end: float,
    n: int = 1024,
    hop: int = 256,
    lag: int = 2,
    n_bands: int = 32,
    min_rise_db: float = 2.0,
    floor_db: float = 60.0,
) -> np.ndarray:
    """回傳 [t_start, t_end] 內的 onset 時間（秒）。

    把頻譜分成 n_bands 個對數頻帶，算每個頻帶的能量（dB）比 lag 個 frame 之前上升多少，
    只算上升的部分再對頻帶取平均，並扣掉這段時間的中位數當基準。
    鼓、爆破音會讓很多頻帶同時上升。比基準高 min_rise_db 以上的局部最大值算一個 onset。
    比最大值低 floor_db 以上的頻帶能量不計（避免把底噪的起伏當成上升）。
    """
    a = max(0, int(t_start * fs) - n)
    b = min(len(x), int(t_end * fs))
    if b - a < n + (lag + 1) * hop:
        return np.zeros(0)
    seg = x[a:b]
    starts = np.arange(0, len(seg) - n + 1, hop)
    frames = seg[starts[:, None] + np.arange(n)[None, :]] * hann(n)[None, :]
    P = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    # 頻帶邊界：對數間距，但每個頻帶至少 4 個 bin（太窄的頻帶能量起伏大，雜訊也會被當成上升）
    edges = [2]
    for e in np.round(np.geomspace(2, P.shape[1] - 1, n_bands + 1)).astype(int)[1:]:
        if e - edges[-1] >= 4:
            edges.append(int(e))
    edges = np.array(edges)
    bands = np.add.reduceat(P[:, edges[0] : edges[-1]], edges[:-1] - edges[0], axis=1)
    if bands.max() <= 0.0:
        return np.zeros(0)
    db = 10.0 * np.log10(np.maximum(bands, bands.max() * 10.0 ** (-floor_db / 10.0)))
    rise = np.maximum(db[lag:] - db[:-lag], 0.0).mean(axis=1)
    rise = rise - np.median(rise)  # 穩定的雜訊也有約 1 dB 的平均「上升」，扣掉這個基準
    k = np.flatnonzero((rise[1:-1] > rise[:-2]) & (rise[1:-1] >= rise[2:]) & (rise[1:-1] > min_rise_db)) + 1
    # frame k+lag 的中心大約落在 onset 之後四分之一個窗
    t = (a + starts[k + lag] + n // 2 - n // 4) / fs
    return t[(t >= t_start) & (t <= t_end)]


@dataclass
class SteadyPoint:
    t: float  # 分析要結束的時間（秒）
    n_frames: int  # 可以用幾個 frame（相隔 hop）而不碰到 onset
    onset: float | None  # 造成調整的 onset 時間；沒有就是 None
    moved: bool  # 分析點是否被往前移（t < t0）


def steady_point(
    x: np.ndarray,
    fs: int,
    t0: float,
    n_fft: int,
    hop: int,
    n_frames: int,
    min_frames: int = 1,
    guard_before_s: float = 0.03,
    guard_after_s: float = 0.03,
    lookback_s: float = 1.0,
) -> SteadyPoint:
    """決定分析要用哪一段，讓分析窗裡沒有 onset。

    分析用的是結束在某個時間點、往前 n_frames 個 frame（窗長 n_fft、間隔 hop）。
    1. t0 前面夠乾淨：照原樣。
    2. onset 在分析範圍內、但離 t0 還有一段：分析仍結束在 t0，只是少用幾個 frame，
       全部落在 onset 之後。這樣保留了 onset 帶進來的新音符。
    3. onset 離 t0 太近（連 min_frames 個 frame 都放不下）：分析點移到 onset 之前，
       凍結的是暫態發生前的穩態聲音。前面還有 onset 就繼續往前找，最多找 lookback_s 秒。
    """

    def span(nf: int) -> float:
        return (n_fft + (nf - 1) * hop) / fs

    onsets = onset_times(x, fs, max(0.0, t0 - lookback_s - span(n_frames)), t0)
    if len(onsets) == 0:
        return SteadyPoint(t0, n_frames, None, False)

    def fit(t_end: float) -> tuple[int, float | None]:
        """分析結束在 t_end 時，最多可以用幾個 frame；以及擋住它的 onset。"""
        before = onsets[onsets < t_end]
        if len(before) == 0:
            return n_frames, None
        room = t_end - (before[-1] + guard_after_s)
        nf = n_frames
        while nf >= 1 and span(nf) > room:
            nf -= 1
        return nf, float(before[-1])

    nf, blocker = fit(t0)
    if nf == n_frames:
        return SteadyPoint(t0, n_frames, None, False)
    if nf >= min_frames:
        return SteadyPoint(t0, nf, blocker, False)
    t = t0
    first = blocker
    while blocker is not None and nf < min_frames:
        t = blocker - guard_before_s
        if t < max(t0 - lookback_s, span(min_frames)):
            return SteadyPoint(t0, n_frames, first, False)  # 找不到穩態片段，照原樣
        nf, blocker = fit(t)
    return SteadyPoint(t, max(nf, min_frames), first, True)
