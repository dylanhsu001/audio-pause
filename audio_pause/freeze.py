"""凍結的統一介面：FreezeState（分析結果）與 Freezer（串流合成）。

三種方法共用同一個介面，方便批次輸出比較：
- RandomPhaseFreezer（Baseline A）
- PhaseVocoderFreezer（Baseline B）
- SineNoiseFreezer（Proposed）
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .noise import envelope_on_grid, noise_psd
from .sinusoidal import Lfo, analyze_sines, merge_close, render_sines
from .stft import OverlapAdder, frame_before, hann
from .transient import SteadyPoint, steady_point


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
    # 進入凍結時建議的 crossfade：輸出和原音相位接得上用 linear，不相干用 equal_power
    pause_fade = "equal_power"

    def __init__(self, x: np.ndarray, fs: int, t0: float, **params):
        if x.ndim != 1:
            raise ValueError("目前只支援 mono，x 必須是一維陣列")
        if not 0.0 <= t0 <= len(x) / fs:
            raise ValueError("t0 超出訊號長度")
        self.x = x
        self.fs = fs
        self.t0 = t0
        self.params = params
        self.steady = SteadyPoint(t0, 0, None, False)

    def _analysis_point(self, transient: bool, n_fft: int, hop: int, n_frames: int, min_frames: int) -> tuple[int, int]:
        """回傳 (分析要結束在第幾個樣本, 可以用幾個 frame)。

        transient=True 時避開 onset（見 transient.steady_point）；結果存在 self.steady 供查看。
        """
        self.steady = SteadyPoint(self.t0, n_frames, None, False)
        if transient:
            self.steady = steady_point(self.x, self.fs, self.t0, n_fft, hop, n_frames, min_frames=min_frames)
        return int(round(self.steady.t * self.fs)), self.steady.n_frames

    def render(self, n_samples: int) -> np.ndarray:
        """產生接下來 n_samples 個樣本，shape (n_samples,)。"""
        raise NotImplementedError

    def render_split(self, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        """回傳 (相位接續原音的部分, 和原音不相干的部分)，兩者相加就是 render 的輸出。

        播放器進入凍結時對前者用 linear crossfade、對後者用 equal_power。
        """
        y = self.render(n_samples)
        zeros = np.zeros(n_samples)
        return (y, zeros) if self.pause_fade == "linear" else (zeros, y)


class _FrameFreezer(Freezer):
    """一次合成一個 frame、用 overlap-add 串起來的 Freezer。子類別實作 _next_frame。"""

    def _start(self, n_fft: int, overlap: int) -> None:
        self.n_fft = n_fft
        self.overlap = overlap
        self.hop = n_fft // overlap
        self.window = hann(n_fft)

    def _reset(self) -> None:
        self._ola = OverlapAdder(self.n_fft, self.hop)
        self._fifo = np.zeros(0)
        for _ in range(self.overlap - 1):  # 預熱，讓第一個輸出樣本就有完整的重疊
            self._ola.push(self._next_frame())

    def _next_frame(self) -> np.ndarray:
        raise NotImplementedError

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


class RandomPhaseFreezer(_FrameFreezer):
    """Baseline A：t0 前一個 frame 的 magnitude，每個合成 frame 配新的隨機相位（Paulstretch 式）。

    只看 t0 之前的樣本。增益依窗函數算出，讓凍結段的功率等於 t0 附近的功率：
    隨機相位的 frame 彼此不相干，疊加的是功率而不是振幅。
    """

    name = "random_phase"
    pause_fade = "equal_power"

    def __init__(self, x, fs, t0, n_fft: int = 4096, overlap: int = 4, transient: bool = True, seed=None, **params):
        super().__init__(x, fs, t0, **params)
        self._start(n_fft, overlap)
        n_a, _ = self._analysis_point(transient, n_fft, self.hop, 1, 1)
        frame = frame_before(x, n_a, n_fft)
        self.mag = np.abs(np.fft.rfft(frame * self.window))
        w2 = self.window**2
        # 分析窗讓 frame 功率變成 mean(w^2) 倍；合成窗不相干疊加再乘 sum(w^2)/hop 倍
        self.gain = 1.0 / np.sqrt(w2.mean() * w2.sum() / self.hop)
        self._rng = np.random.default_rng(seed)
        self._reset()

    def _next_frame(self) -> np.ndarray:
        phase = self._rng.uniform(0.0, 2.0 * np.pi, len(self.mag))
        phase[0] = 0.0
        phase[-1] = 0.0
        y = np.fft.irfft(self.mag * np.exp(1j * phase), n=self.n_fft)
        return y * self.window * self.gain


def peak_owner(mag: np.ndarray) -> np.ndarray:
    """identity phase locking 用：回傳每個 bin 所屬的峰值 bin。

    峰值是比左右各兩個 bin 都大的 bin；兩個峰之間以中點為界（Laroche & Dolson 1999）。
    沒有峰值時每個 bin 屬於自己。
    """
    m = mag
    is_peak = np.zeros(len(m), dtype=bool)
    is_peak[2:-2] = (m[2:-2] > m[1:-3]) & (m[2:-2] > m[:-4]) & (m[2:-2] >= m[3:-1]) & (m[2:-2] >= m[4:])
    peaks = np.flatnonzero(is_peak)
    if len(peaks) == 0:
        return np.arange(len(m))
    bounds = (peaks[:-1] + peaks[1:] + 1) // 2
    return peaks[np.searchsorted(bounds, np.arange(len(m)), side="right")]


class PhaseVocoderFreezer(_FrameFreezer):
    """Baseline B：magnitude 固定，每個 bin 的相位依瞬時頻率持續前進。

    瞬時頻率由 t0 前相隔一個 hop 的兩個 frame 的相位差估計。
    phase_lock=True 時做 identity phase locking：峰值附近的 bin 跟著峰值一起轉，
    保住主瓣內的相位關係。
    輸出的相位從 t0 接續下去，所以進入凍結用 linear crossfade。
    match_rms=True 時把音量校正到和 t0 前一個 frame 相同（雜訊成分各 bin 各自轉，音量會偏低）。
    """

    name = "phase_vocoder"
    pause_fade = "linear"

    def __init__(
        self,
        x,
        fs,
        t0,
        n_fft: int = 4096,
        overlap: int = 4,
        phase_lock: bool = True,
        match_rms: bool = True,
        transient: bool = True,
        seed=None,
        **params,
    ):
        super().__init__(x, fs, t0, **params)
        self._start(n_fft, overlap)
        n0, _ = self._analysis_point(transient, n_fft, self.hop, 2, 2)  # 分析結束的位置，可能比 t0 早
        # 分析點往前移時，相位要多轉 (t0 - 分析點) 那段時間，輸出才接得上 t0
        self._m0 = 1.0 + (int(round(t0 * fs)) - n0) / self.hop
        w = self.window
        X1 = np.fft.rfft(frame_before(x, n0, n_fft) * w)
        X0 = np.fft.rfft(frame_before(x, n0 - self.hop, n_fft) * w)
        omega_bin = 2.0 * np.pi * np.arange(len(X1)) / n_fft
        dphi = np.angle(X1) - np.angle(X0) - omega_bin * self.hop
        dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
        omega = omega_bin + dphi / self.hop  # 瞬時頻率（rad/sample）
        if phase_lock:
            omega = omega[peak_owner(np.abs(X1))]
        self._X = X1
        self._rot = omega * self.hop  # 每個 frame 各 bin 要多轉的角度
        self.gain = self.hop / np.sum(w**2)  # 相干疊加時 sum(w^2)/hop 倍
        self._reset()
        if match_rms:
            target = np.sum(np.abs(frame_before(x, n0, n_fft) * w) ** 2) / np.sum(w**2)
            probe = self.render(32 * self.hop)
            got = np.mean(probe**2)
            if got > 0.0 and target > 0.0:
                self.gain *= np.sqrt(target / got)
            self._reset()

    def _reset(self) -> None:
        # frame 0 就是分析 frame。分析結束在 t0 時從 1 開始數，預熱丟掉 overlap-1 個 hop 之後，
        # 第一個輸出樣本剛好接在 t0 的相位上。
        self._m = self._m0
        super()._reset()

    def _next_frame(self) -> np.ndarray:
        Y = self._X * np.exp(1j * self._m * self._rot)
        self._m += 1
        return np.fft.irfft(Y, n=self.n_fft) * self.window * self.gain


def band_weight(f: np.ndarray, lo: float, hi: float, slope_db: float = 12.0) -> np.ndarray:
    """頻段內是 1，低於 lo 或高於 hi 每個八度衰減 slope_db 的振幅倍率。"""
    f = np.maximum(np.asarray(f, dtype=float), 1e-3)
    octaves = np.maximum(np.log2(lo / f), 0.0) + np.maximum(np.log2(f / hi), 0.0)
    return 10.0 ** (-slope_db * octaves / 20.0)


def analyze(x: np.ndarray, fs: int, t0: float, n_fft: int = 4096, n_syn: int = 2048, **sine_params) -> FreezeState:
    """S+N 分析：t0 之前的穩定正弦＋雜訊包絡。n_fft 是分析窗長，n_syn 是雜訊合成的 frame 長。"""
    n0 = int(round(t0 * fs))
    f, a, ph, spectra, w = analyze_sines(x, fs, n0, n=n_fft, **sine_params)
    psd = noise_psd(spectra, w, fs, f)
    return FreezeState(fs=fs, t0=t0, n_fft=n_syn, sine_freqs=f, sine_amps=a, sine_phases=ph, noise_env=envelope_on_grid(psd, n_syn))


class SineNoiseFreezer(_FrameFreezer):
    """Proposed：正弦用振盪器（相位從 t0 接續），雜訊用包絡乘隨機相位。

    sine_gain、noise_gain 是凍結後可以分開調的音量（線性倍率）。
    """

    name = "sine_noise"
    pause_fade = "linear"

    def __init__(
        self,
        x,
        fs,
        t0,
        n_fft: int = 4096,
        n_syn: int = 2048,
        overlap: int = 4,
        sine_gain: float = 1.0,
        noise_gain: float = 1.0,
        drift_cents: float = 2.0,
        am_db: float = 1.0,
        mod_rate_hz: float = 3.0,
        transient: bool | str = "back",
        n_frames: int = 6,
        focus_hz: tuple[float, float] | None = None,
        focus_slope_db: float = 12.0,
        merge_cents: float = 0.0,
        seed=None,
        **sine_params,
    ):
        super().__init__(x, fs, t0)
        # transient：False 不處理；True 或 "back" 整個分析避開 onset；
        # "split" 只有 S+N 做得到：onset 緊貼 t0 時，正弦仍取 t0 那一刻（保留跟著 onset 進來的新音符），
        # 雜訊包絡取 onset 之前的穩態（不把鼓、爆破音的寬頻能量凍住）。
        n_a, nf = self._analysis_point(bool(transient), n_fft, n_fft // 4, n_frames, 2)
        self.state = analyze(x, fs, n_a / fs, n_fft=n_fft, n_syn=n_syn, n_frames=nf, **sine_params)
        if transient == "split" and self.steady.moved:
            now = analyze(x, fs, t0, n_fft=n_fft, n_syn=n_syn, n_frames=2, **sine_params)
            now.noise_env = self.state.noise_env
            self.state = now
            n_a = int(round(t0 * fs))
        elif transient == "ahead" and self.steady.onset is not None:
            # "ahead"：正弦改取 onset 之後第一段放得下 3 個 frame 的地方，必要時超過 t0（最多約 0.2 秒）。
            # 這已經不是「暫停不看未來」，是給扒譜用的：停在鼓點上時想知道的是鼓點帶進來的和弦。
            t_end = self.steady.onset + 0.03 + (n_fft + 2 * (n_fft // 4)) / fs
            t_end = min(max(t_end, t0), len(x) / fs)
            now = analyze(x, fs, t_end, n_fft=n_fft, n_syn=n_syn, n_frames=3, **sine_params)
            now.noise_env = self.state.noise_env
            self.state = now
            n_a = int(round(t_end * fs))
        # merge_cents > 0：把頻率差不到這麼多音分的正弦併成一個，避免它們凍住後一直互相干涉（聽起來像跳針）。
        # 預設關閉；試聽時用 40（不到半音的一半，不會把兩個不同的音併掉）。
        s = self.state
        s.sine_freqs, s.sine_amps, s.sine_phases = merge_close(s.sine_freqs, s.sine_amps, s.sine_phases, merge_cents)
        # 分析點比 t0 早時，把相位外推到 t0，進入凍結時仍接得上
        lead = (int(round(t0 * fs)) - n_a) / fs
        self.state.sine_phases = np.mod(self.state.sine_phases + 2.0 * np.pi * self.state.sine_freqs * lead, 2.0 * np.pi)
        # focus_hz=(低, 高)：只留這個頻段，外面每個八度衰減 focus_slope_db。
        # 試驗用（2026-12-07 聽感回饋：凍結時持續的低頻、高頻雜訊聽起來吵，只留中頻比較舒服）。
        if focus_hz is not None:
            s = self.state
            s.sine_amps = s.sine_amps * band_weight(s.sine_freqs, focus_hz[0], focus_hz[1], focus_slope_db)
            s.noise_env = s.noise_env * band_weight(np.arange(len(s.noise_env)) * fs / n_syn, focus_hz[0], focus_hz[1], focus_slope_db)
        self.sine_gain = sine_gain
        self.noise_gain = noise_gain
        # 微擾動：整體音高漂移 drift_cents、各 partial 振幅起伏 am_db，都慢於 mod_rate_hz。
        # 預設 2 cents、1 dB（2026-12-07 聽過靜止／輕微／較強三種後選定）；兩個都設 0 就是完全靜止。
        self.drift_cents = drift_cents
        self.am_db = am_db
        rng_mod = np.random.default_rng(None if seed is None else [seed, 1])
        self._drift_lfo = Lfo.random(rng_mod, (), mod_rate_hz)
        self._am_lfo = Lfo.random(rng_mod, (len(self.state.sine_freqs),), mod_rate_hz)
        self._n = 0  # 已經產生的樣本數；正弦的相位直接由它算出
        self._start(n_syn, overlap)
        # 平的包絡 s 要合成出標準差 s 的雜訊：frame 功率 M^2/N，不相干疊加乘 sum(w^2)/hop
        self._mag = self.state.noise_env * np.sqrt(n_syn * self.hop / np.sum(self.window**2))
        self._rng = np.random.default_rng(seed)
        self._reset()

    def _next_frame(self) -> np.ndarray:
        phase = self._rng.uniform(0.0, 2.0 * np.pi, len(self._mag))
        phase[0] = 0.0
        phase[-1] = 0.0
        return np.fft.irfft(self._mag * np.exp(1j * phase), n=self.n_fft) * self.window

    def render_split(self, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        s = self.state
        sines = render_sines(
            s.sine_freqs,
            s.sine_amps,
            s.sine_phases,
            self._n,
            n_samples,
            self.fs,
            drift_cents=self.drift_cents,
            drift_lfo=self._drift_lfo,
            am_db=self.am_db,
            am_lfo=self._am_lfo,
        )
        self._n += n_samples
        noise = _FrameFreezer.render(self, n_samples)
        return self.sine_gain * sines, self.noise_gain * noise

    def render(self, n_samples: int) -> np.ndarray:
        sines, noise = self.render_split(n_samples)
        return sines + noise


FREEZERS = {cls.name: cls for cls in (RandomPhaseFreezer, PhaseVocoderFreezer, SineNoiseFreezer)}
