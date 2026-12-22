"""正弦分析與合成：peak picking、拋物線內插、partial 匹配、oscillator bank。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import percentile_filter
from scipy.signal import get_window

from .stft import frame_before


def bh_window(n: int) -> np.ndarray:
    """Blackman-Harris 窗：旁瓣約 -92 dB，不會把旁瓣當成峰值；主瓣寬 8 個 bin。"""
    return get_window("blackmanharris", n, fftbins=True)


def zero_phase_spectrum(frame: np.ndarray, window: np.ndarray, pad: int) -> np.ndarray:
    """加窗、補零 pad 倍、把 frame 中心移到時間原點再做 rfft。

    這樣量到的相位是 frame 中心那個樣本的相位，而且在正弦的主瓣內是平的。
    """
    n = len(frame)
    fw = frame * window
    buf = np.zeros(n * pad)
    buf[: n - n // 2] = fw[n // 2 :]
    buf[-(n // 2) :] = fw[: n // 2]
    return np.fft.rfft(buf)


@dataclass
class Peaks:
    freqs: np.ndarray  # Hz，由小到大
    amps: np.ndarray  # 線性振幅（正弦的峰值振幅）
    phases: np.ndarray  # frame 中心的相位（rad）
    quality: np.ndarray  # 主瓣和窗函數頻譜的相似度，0–1；穩定的正弦接近 1


LOBE_FINE = 16  # 窗函數頻譜查表的細分倍數（相對於補零後的 bin）


@lru_cache(maxsize=8)
def _lobe_table(n: int, pad: int) -> np.ndarray:
    """Blackman-Harris 窗的頻譜（實數），格點間距是 1/(pad*LOBE_FINE) 個未補零的 bin。"""
    return zero_phase_spectrum(np.ones(n), bh_window(n), pad * LOBE_FINE).real


def lobe_quality(X: np.ndarray, k: np.ndarray, p: np.ndarray, n: int, lobe_bins: float = 3.0) -> np.ndarray:
    """峰值附近（左右各 lobe_bins 個未補零的 bin）的複數頻譜和窗函數頻譜的正規化相關。

    穩定的正弦在零相位頻譜上就是窗函數頻譜乘一個複數常數，相關為 1。
    雜訊的峰形狀不對、相位在主瓣內也不平，相關明顯較低（白雜訊的中位數約 0.82）。
    """
    pad = 2 * (len(X) - 1) // n
    table = _lobe_table(n, pad)
    h = int(round(lobe_bins * pad))
    j = np.arange(-h, h + 1)
    idx = np.clip(k[:, None] + j[None, :], 0, len(X) - 1)
    offs = np.abs(j[None, :] - p[:, None]) * LOBE_FINE  # 離內插後峰值位置的距離（查表格點）
    W = table[np.clip(np.round(offs).astype(int), 0, len(table) - 1)]
    seg = X[idx]
    num = np.abs(np.sum(seg * W, axis=1))
    den = np.sqrt(np.sum(np.abs(seg) ** 2, axis=1) * np.sum(W**2, axis=1)) + 1e-30
    return num / den


def pick_peaks(
    X: np.ndarray, fs: int, window: np.ndarray, rel_db: float = -70.0, fmin: float = 30.0, max_peaks: int = 400
) -> Peaks:
    """在 dB magnitude 上找局部最大值，用拋物線內插修正頻率與振幅。

    只留比最大峰低不超過 rel_db 的峰，最多 max_peaks 個（取最大的）。
    """
    nfft = 2 * (len(X) - 1)
    S = 20.0 * np.log10(np.abs(X) + 1e-12)
    k = np.flatnonzero((S[1:-1] > S[:-2]) & (S[1:-1] >= S[2:])) + 1
    k = k[k * fs / nfft >= fmin]
    if len(k) == 0:
        return Peaks(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    k = k[S[k] > S[k].max() + rel_db]
    if len(k) > max_peaks:
        k = np.sort(k[np.argsort(S[k])[-max_peaks:]])
    a, b, c = S[k - 1], S[k], S[k + 1]
    p = 0.5 * (a - c) / (a - 2.0 * b + c)
    amp_db = b - 0.25 * (a - c) * p
    ph = np.unwrap(np.angle(np.stack([X[k - 1], X[k], X[k + 1]])), axis=0)
    phase = np.where(p >= 0, ph[1] + p * (ph[2] - ph[1]), ph[1] + p * (ph[1] - ph[0]))
    quality = lobe_quality(X, k, p, len(window))
    return Peaks((k + p) * fs / nfft, 10.0 ** (amp_db / 20.0) / (0.5 * window.sum()), phase, quality)


def track_back(
    frames: list[Peaks],
    bin_hz: float,
    tol_bins: tuple[float, float] = (0.6, 2.5),
    tol_rel: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """從最後一個 frame 的每個峰往前追到最早的 frame。

    每往前一個 frame，頻率容許移動 tol_rel（下限 tol_bins[0]、上限 tol_bins[1] 個 bin）。
    回傳三個和最後一個 frame 的峰一一對應的陣列：
    (每個 frame 都找得到嗎, 各 frame 振幅的標準差 dB, 各 frame 主瓣相似度的平均)。

    註：這裡不檢查「相鄰 frame 的相位差是否符合頻率」。頻譜峰（包含雜訊造成的峰）的相位
    本來就會照峰值頻率前進，這個條件分不出正弦和雜訊（2026-12 實測，白雜訊的峰有 87% 會通過）。
    """
    last = frames[-1]
    cur = last.freqs.copy()
    alive = np.ones(len(cur), dtype=bool)
    amp_db = [20.0 * np.log10(last.amps + 1e-12)]
    quality = [last.quality]
    for pk in reversed(frames[:-1]):
        m = len(pk.freqs)
        if m == 0:
            return np.zeros(len(cur), dtype=bool), np.zeros(len(cur)), np.zeros(len(cur))
        hi = np.clip(np.searchsorted(pk.freqs, cur), 0, m - 1)
        lo = np.clip(hi - 1, 0, m - 1)
        i = np.where(np.abs(pk.freqs[lo] - cur) <= np.abs(pk.freqs[hi] - cur), lo, hi)  # 最近的峰
        tol = np.clip(tol_rel * cur, tol_bins[0] * bin_hz, tol_bins[1] * bin_hz)
        ok = np.abs(pk.freqs[i] - cur) < tol
        alive &= ok
        cur = np.where(ok, pk.freqs[i], cur)
        amp_db.append(20.0 * np.log10(pk.amps[i] + 1e-12))
        quality.append(pk.quality[i])
    return alive, np.std(np.stack(amp_db), axis=0), np.mean(np.stack(quality), axis=0)


def analyze_sines(
    x: np.ndarray,
    fs: int,
    n0: int,
    n: int = 4096,
    pad: int = 4,
    n_frames: int = 6,
    max_partials: int = 100,
    rel_db: float = -70.0,
    amp_std_db: float = 3.0,
    quality_min: float = 0.93,
    prominence_db: float = 12.0,
    quality_floor: float = 0.5,
    stable_prominence_db: float = 6.0,
    median_hz: float = 300.0,
):
    """分析 n0 之前的 n_frames 個 frame（hop = n/4），回傳正弦與各 frame 的頻譜。

    最接近 n0 的 frame 裡，一個峰符合下面任一條就當成正弦：
    - 突出：比周圍 median_hz 內的中位數高 prominence_db 以上（雜訊峰超過 12 dB 的機率約十萬分之一）。
      不要求穩定：顫音、多把樂器的拍頻會讓 partial 的頻率和振幅一直變，凍結的是它在暫停那一刻的樣子。
      quality_floor 只擋掉形狀完全不像峰的情況。
    - 不那麼突出但穩定：每個 frame 都追得到、振幅標準差 < amp_std_db、主瓣相似度平均 >= quality_min，
      而且至少高出 stable_prominence_db。這條留給快被雜訊蓋住的弱 partial。
    其餘的峰留在殘差裡，由雜訊包絡表示，能量不會不見。

    回傳 (freqs, amps, phases_at_n0, spectra, window)。頻率與振幅取最接近 n0 的 frame；
    相位從 frame 中心外推到 n0，讓合成能接在暫停點上。
    """
    w = bh_window(n)
    hop = n // 4
    spectra = [zero_phase_spectrum(frame_before(x, n0 - j * hop, n), w, pad) for j in range(n_frames - 1, -1, -1)]
    frames = [pick_peaks(X, fs, w, rel_db=rel_db) for X in spectra]
    last = frames[-1]
    empty = np.zeros(0)
    if len(last.freqs) == 0:
        return empty, empty, empty, spectra, w

    alive, amp_std, quality = track_back(frames, fs / n)
    # 突出程度用各 frame 平均後的功率譜算：雜訊峰每個 frame 位置都不同，平均後就不突出了
    P = np.mean([np.abs(X) ** 2 for X in spectra], axis=0)
    nfft = 2 * (len(P) - 1)
    # 基準用第 25 百分位數而不是中位數：低音的泛音很密時，主瓣會蓋住一半以上的頻譜，中位數會被墊高
    med = percentile_filter(P, 25, size=max(3, int(median_hz * nfft / fs) | 1), mode="nearest")
    k = np.clip(np.round(last.freqs * nfft / fs).astype(int), 0, len(P) - 1)
    prominence = 10.0 * np.log10((P[k] + 1e-30) / (med[k] + 1e-30))
    stable = alive & (amp_std < amp_std_db) & (quality >= quality_min) & (prominence >= stable_prominence_db)
    is_sine = stable | ((prominence >= prominence_db) & (last.quality >= quality_floor))
    keep = np.flatnonzero(is_sine)
    if len(keep) > max_partials:
        keep = np.sort(keep[np.argsort(last.amps[keep])[-max_partials:]])
    f, a = last.freqs[keep], last.amps[keep]
    phase = last.phases[keep] + 2.0 * np.pi * f * (n // 2) / fs
    return f, a, np.mod(phase, 2.0 * np.pi), spectra, w


def merge_close(freqs, amps, phases, cents: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把頻率差不到 cents 音分的正弦併成一個：能量相加，頻率取能量加權平均（對數軸），相位用最強那個的。

    兩個靠得很近的正弦凍住之後會以固定的速度互相干涉，聽起來像跳針（2026-12-21 聽測：Vivaldi 那段
    2232 Hz 和 2263 Hz 兩個強正弦每秒干涉 31 次）。原曲裡它們通常是同一個泛音在顫音的不同時刻，或合奏裡略有出入的音高。
    由強到弱處理：每個正弦吸收附近還沒被併走的較弱正弦。cents <= 0 時原樣回傳。
    """
    f, a, ph = (np.array(v, dtype=float) for v in (freqs, amps, phases))
    if cents <= 0 or len(f) < 2:
        return f, a, ph
    alive = np.ones(len(f), dtype=bool)
    for i in np.argsort(-a, kind="stable"):
        if not alive[i]:
            continue
        near = alive & (np.abs(1200.0 * np.log2(f / f[i])) < cents)
        near[i] = False
        if near.any():
            group = np.append(np.flatnonzero(near), i)
            power = a[group] ** 2
            f[i] = float(np.exp(np.sum(power * np.log(f[group])) / power.sum()))
            a[i] = float(np.sqrt(power.sum()))
            alive[near] = False
    return f[alive], a[alive], ph[alive]


@dataclass
class Lfo:
    """幾個隨機頻率、隨機相位的慢速正弦相加，當成平滑的隨機調變訊號（標準差 1）。

    值只和絕對時間有關，所以串流時不管怎麼分段結果都一樣；
    幾個頻率互不成整數比，實際上聽不出循環。
    """

    freqs: np.ndarray  # Hz，shape (..., J)
    phases: np.ndarray  # rad，shape (..., J)

    @classmethod
    def random(cls, rng: np.random.Generator, shape: tuple[int, ...], rate_hz: float, n: int = 3) -> "Lfo":
        """頻率在 rate_hz/8 到 rate_hz 之間（對數均勻）。"""
        return cls(rate_hz * 2.0 ** rng.uniform(-3.0, 0.0, (*shape, n)), rng.uniform(0.0, 2.0 * np.pi, (*shape, n)))

    def _arg(self, t: np.ndarray) -> np.ndarray:
        return 2.0 * np.pi * self.freqs[..., None] * t + self.phases[..., None]

    def value(self, t: np.ndarray) -> np.ndarray:
        """t 是秒數陣列 (T,)，回傳 shape (..., T)。"""
        return np.sqrt(2.0 / self.freqs.shape[-1]) * np.sin(self._arg(t)).sum(axis=-2)

    def integral(self, t: np.ndarray) -> np.ndarray:
        """value 從 0 積到 t（秒），有解析解。"""
        terms = (np.cos(self.phases)[..., None] - np.cos(self._arg(t))) / (2.0 * np.pi * self.freqs[..., None])
        return np.sqrt(2.0 / self.freqs.shape[-1]) * terms.sum(axis=-2)


def render_sines(
    freqs,
    amps,
    phases0,
    n_start: int,
    n_samples: int,
    fs: int,
    drift_cents: float = 0.0,
    drift_lfo: Lfo | None = None,
    am_db: float = 0.0,
    am_lfo: Lfo | None = None,
    am_ramp_s: float = 0.5,
    block: int = 2048,
) -> np.ndarray:
    """振盪器組，可加微擾動。產生從第 n_start 個樣本（暫停點是 0）開始的 n_samples 個樣本。

    - drift_cents：所有 partial 一起漂移的音高（標準差，cents）。大家乘同一個倍率，諧波比不變。
    - am_db：每個 partial 各自的振幅起伏（標準差，dB）。
    兩種擾動在暫停那一刻都是 0，之後約 am_ramp_s 秒內漸漸加到滿，
    所以進入凍結時頻率、振幅、相位都和原音接得上。
    兩者都是 0 時就是完全靜止的振盪器。
    """
    y = np.zeros(n_samples)
    if len(freqs) == 0:
        return y
    cents_to_ratio = np.log(2.0) / 1200.0
    for s in range(0, n_samples, block):
        t = (n_start + s + np.arange(min(block, n_samples - s))) / fs
        warped = t
        if drift_cents and drift_lfo is not None:
            # 漂移量 = lfo(t) - lfo(0)*exp(-t/ramp)：暫停那一刻是 0，之後漸漸變成 lfo。對時間積分有解析解。
            v0 = drift_lfo.value(np.zeros(1))[..., 0]
            integral = drift_lfo.integral(t) - v0 * am_ramp_s * (1.0 - np.exp(-t / am_ramp_s))
            warped = t + cents_to_ratio * drift_cents * integral
        a = amps[:, None]
        if am_db and am_lfo is not None:
            u = np.clip(t / am_ramp_s, 0.0, 1.0)
            depth = u * u * (3.0 - 2.0 * u)
            # dB 上對稱的起伏會讓平均功率變大 exp(k^2/2) 倍（k = am_db*ln10/10），振幅先除回來
            k = am_db * depth * np.log(10.0) / 10.0
            a = a * 10.0 ** (am_db * depth * am_lfo.value(t) / 20.0) * np.exp(-0.25 * k * k)
        y[s : s + len(t)] = np.sum(a * np.cos(phases0[:, None] + 2.0 * np.pi * freqs[:, None] * warped[None, :]), axis=0)
    return y


def oscillator_bank(freqs, amps, phases, n_samples: int, fs: int, block: int = 4096):
    """固定頻率與振幅的振盪器組。回傳 (訊號, 下一個樣本的相位)，相位接續下去就能串流。"""
    y = np.zeros(n_samples)
    if len(freqs) == 0:
        return y, phases
    w = 2.0 * np.pi * freqs / fs
    for s in range(0, n_samples, block):
        m = np.arange(min(block, n_samples - s))
        y[s : s + len(m)] = amps @ np.cos(phases[:, None] + w[:, None] * (s + m)[None, :])
    return y, np.mod(phases + w * n_samples, 2.0 * np.pi)
