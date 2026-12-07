"""凍結的統一介面：FreezeState（分析結果）與 Freezer（串流合成）。

三種方法共用同一個介面，方便批次輸出比較：
- RandomPhaseFreezer（Baseline A）
- PhaseVocoderFreezer（Baseline B）
- SineNoiseFreezer（Proposed）
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FreezeState:
    """t0 那一刻的聲音模型。分析只做一次，合成、音名判讀、移調都讀這份資料。

    目前只處理 mono；之後做立體聲時每個陣列在最前面加聲道軸。
    """

    fs: int
    t0: float  # 實際分析的時間（秒）；遇到暫態時可能比使用者給的 t0 早
    n_fft: int
    sine_freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))  # Hz，shape (K,)
    sine_amps: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 線性振幅，shape (K,)
    sine_phases: np.ndarray = field(default_factory=lambda: np.zeros(0))  # t0 的相位（rad），shape (K,)
    noise_env: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 雜訊 magnitude 包絡，shape (n_fft//2+1,)


class Freezer:
    """在 t0 附近分析，之後可以無限次呼叫 render 產生凍結的聲音。

    render 有狀態（振盪器相位、overlap-add 的尾端），連續呼叫的輸出首尾相接。
    """

    name = "base"

    def __init__(self, x: np.ndarray, fs: int, t0: float, **params):
        if x.ndim != 1:
            raise ValueError("目前只支援 mono，x 必須是一維陣列")
        if not 0.0 <= t0 <= len(x) / fs:
            raise ValueError("t0 超出訊號長度")
        self.x = x
        self.fs = fs
        self.t0 = t0
        self.params = params

    def render(self, n_samples: int) -> np.ndarray:
        """產生接下來 n_samples 個樣本，shape (n_samples,)。"""
        raise NotImplementedError
