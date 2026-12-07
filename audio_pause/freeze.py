"""凍結的統一介面：FreezeState（分析結果）與 Freezer（串流合成）。

三種方法共用同一個介面，方便批次輸出比較：
- RandomPhaseFreezer（Baseline A）
- PhaseVocoderFreezer（Baseline B）
- SineNoiseFreezer（Proposed）
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .stft import OverlapAdder, frame_before, hann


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


class RandomPhaseFreezer(Freezer):
    """Baseline A：t0 前一個 frame 的 magnitude，每個合成 frame 配新的隨機相位（Paulstretch 式）。

    只看 t0 之前的樣本。增益依窗函數算出，讓凍結段的功率等於 t0 附近的功率：
    隨機相位的 frame 彼此不相干，疊加的是功率而不是振幅。
    """

    name = "random_phase"

    def __init__(self, x, fs, t0, n_fft: int = 4096, overlap: int = 4, seed=None, **params):
        super().__init__(x, fs, t0, **params)
        self.n_fft = n_fft
        self.hop = n_fft // overlap
        self.window = hann(n_fft)
        frame = frame_before(x, int(round(t0 * fs)), n_fft)
        self.mag = np.abs(np.fft.rfft(frame * self.window))
        w2 = self.window**2
        # 分析窗讓 frame 功率變成 mean(w^2) 倍；合成窗不相干疊加再乘 sum(w^2)/hop 倍
        self.gain = 1.0 / np.sqrt(w2.mean() * w2.sum() / self.hop)
        self._rng = np.random.default_rng(seed)
        self._ola = OverlapAdder(n_fft, self.hop)
        self._fifo = np.zeros(0)
        for _ in range(overlap - 1):  # 預熱，讓第一個輸出樣本就有完整的重疊
            self._ola.push(self._next_frame())

    def _next_frame(self) -> np.ndarray:
        phase = self._rng.uniform(0.0, 2.0 * np.pi, len(self.mag))
        phase[0] = 0.0
        phase[-1] = 0.0
        y = np.fft.irfft(self.mag * np.exp(1j * phase), n=self.n_fft)
        return y * self.window * self.gain

    def render(self, n_samples: int) -> np.ndarray:
        chunks = [self._fifo]
        have = len(self._fifo)
        while have < n_samples:
            out = self._ola.push(self._next_frame())
            chunks.append(out)
            have += len(out)
        buf = np.concatenate(chunks)
        self._fifo = buf[n_samples:]
        return buf[:n_samples]


FREEZERS = {cls.name: cls for cls in (RandomPhaseFreezer,)}
