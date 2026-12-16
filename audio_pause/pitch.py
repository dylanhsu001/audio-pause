"""扒譜模式：為了「這一刻有哪些音」而設定的凍結。

和一般凍結的差別：
- 只留有音高的正弦，雜訊和微擾動都關掉；停在暫態上時往後取（transient="ahead"）。
- 低頻改用較長的分析窗。4096 點（約 0.09 秒）分不開低音密集的泛音；
  但窗太長會跨過下一次撥弦，所以每次挑「放得進前後兩個 onset 之間」的最長窗。
分析最多用到 t0 之後 LOOKAHEAD_S 秒，找下一個 onset 則看到 0.7 秒；播放檔案時沒問題，麥克風即時輸入時拿不到。
"""

from __future__ import annotations

import numpy as np

from .freeze import SineNoiseFreezer
from .sinusoidal import analyze_sines
from .transient import onset_times

LONG_WINDOWS = (16384, 12288, 8192, 6144)  # 從長的開始試
SPLIT_HZ = 1000.0  # 低於這個頻率用長窗的結果，以上用原本的短窗
LOOKAHEAD_S = 0.45
GUARD_S = 0.03  # 離 onset 至少這麼遠


def clear_span(x: np.ndarray, fs: int, t0: float) -> tuple[float, float]:
    """t0 所在、前後都沒有 onset 的區間（秒），兩端各留 GUARD_S。"""
    end = len(x) / fs
    onsets = onset_times(x, fs, max(0.0, t0 - 1.0), min(end, t0 + 0.7))
    before, after = onsets[onsets <= t0], onsets[onsets > t0]
    return (float(before[-1]) + GUARD_S if len(before) else 0.0), (min(end, float(after[0]) - GUARD_S) if len(after) else end)


def long_window_sines(x: np.ndarray, fs: int, t0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """用放得下的最長窗分析，回傳 (頻率, 振幅, 外推到 t0 的相位)；連最短的都放不下就回傳 None。"""
    lo, hi = clear_span(x, fs, t0)
    for n in LONG_WINDOWS:
        for n_frames in (2, 1):
            t_end = max(t0, lo + (n + (n_frames - 1) * (n // 4)) / fs)
            if t_end > min(hi, t0 + LOOKAHEAD_S):
                continue
            n_end = int(t_end * fs)
            f, a, ph, _, _ = analyze_sines(x, fs, n_end, n=n, n_frames=n_frames)
            lead = int(round(t0 * fs)) - n_end
            return f, a, np.mod(ph + 2.0 * np.pi * f * lead / fs, 2.0 * np.pi)
    return None


def pitch_freezer(x: np.ndarray, fs: int, t0: float, seed: int | None = 0) -> SineNoiseFreezer:
    """扒譜用的 Freezer。找音名用它的 state.sine_freqs、state.sine_amps，播放用 render。"""
    f = SineNoiseFreezer(x, fs, t0, transient="ahead", drift_cents=0.0, am_db=0.0, noise_gain=0.0, seed=seed)
    low = long_window_sines(x, fs, t0)
    if low is not None:
        s = f.state
        a, b = low[0] < SPLIT_HZ, s.sine_freqs >= SPLIT_HZ
        s.sine_freqs, s.sine_amps, s.sine_phases = (
            np.concatenate([lo[a], hi[b]]) for lo, hi in zip(low, (s.sine_freqs, s.sine_amps, s.sine_phases))
        )
    return f
