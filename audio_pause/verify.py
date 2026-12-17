"""候選＋驗證：先寬鬆列出可能的音，再用幾個線索逐一判斷它是不是真的在響。

find_notes 用「解釋了多少能量」決定一個音算不算數，小聲的音會被漏掉，放寬又會多報。
這裡改成對每個候選算幾個線索（見 FEATURES），交給一組小決策樹（gradient boosting）給機率。
模型用 eval/train_verifier.py 在調參數組上訓練，存成 verifier.npz；這個檔只需要 numpy。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .notes import Note, estimate_a4, find_notes, midi_of
from .pitch import clear_span
from .sinusoidal import bh_window
from .stft import frame_before

MODEL = Path(__file__).with_name("verifier.npz")
THRESHOLD = 0.5  # 交叉驗證：0.4–0.5 的平均 F1 幾乎一樣，取多報較少的
MIDI_RANGE = range(28, 97)  # E1 到 C7
TOL = 0.011  # 配泛音的容許誤差（相對頻率，約 19 cents），至少 1.5 Hz
ABSENT_DB = -60.0

FEATURES = (
    "f0_db",  # 基音、第 2、第 3 泛音的音量（dB，相對最大的正弦）
    "h2_db",
    "h3_db",
    "n_present",  # 第 1–6 泛音有幾個在
    "greedy_db",  # 在放寬的 find_notes 裡分到的功率（dB，相對最強的音），沒有就是 -40
    "in_greedy",
    "excess_db",  # 如果是某個較低音的泛音：比那個音相鄰泛音的平均高幾 dB；不是任何音的泛音就是 30
    "is_harmonic",
    "half_odd_db",  # 0.5、1.5、2.5 倍頻的平均音量減基音音量：越大越像低八度音的泛音
    "below_e3",  # 低於 E3、高於 C5 各幾個半音
    "above_c5",
    "cents",  # 偏離半音幾 cents（絕對值）
    "harmonic_rank",  # 是較低音的第幾泛音，不是就是 0
    "independent_db",  # 過去 1 秒裡，它在而那個較低的音還不在的證據（dB）；不是泛音就是 0
    "past_db",  # 前 0.1–0.4 秒的平均音量，相對現在
    "low12_greedy_db",  # 低八度、低十二度、低兩個八度的那個候選本身有多可信：它的 greedy_db 和 f0_db
    "low12_f0_db",
    "low19_greedy_db",
    "low19_f0_db",
    "low24_greedy_db",
    "low24_f0_db",
)


class Past:
    """暫停點之前 1 秒裡，各頻率的音量變化（dB，相對現在）。

    泛音不會比基音早出現。所以一個音如果在「疑似它的低音」還沒響的時候就在了，它就是獨立的音。
    只看一瞬間的頻譜分不出「很亮的 D2」和「D2 上面疊 D 大三和弦」，加上這個線索才分得出來。
    """

    WINDOW_S = 0.19
    STEPS = np.arange(0.1, 1.01, 0.05)  # 往前多久（秒）

    def __init__(self, x: np.ndarray, fs: int, t0: float):
        n = int(self.WINDOW_S * fs)
        lo, hi = clear_span(x, fs, t0)
        now = min(hi, max(t0, lo + self.WINDOW_S))
        ends = [now] + [now - s for s in self.STEPS if now - s > 0.0]
        frames = np.stack([frame_before(x, int(e * fs), n) for e in ends]) * bh_window(n)
        # 補零讓頻格比窗的主瓣窄很多，之後查最近的頻格就夠準
        nfft = 2 ** int(np.ceil(np.log2(6 * n)))
        self.mag = np.abs(np.fft.rfft(frames, nfft, axis=1)) + 1e-9
        self.bin_hz = fs / nfft

    def change(self, freq: float) -> np.ndarray:
        """這個頻率在過去各時間點的音量減現在的音量（dB，限制在 -60 到 20）。"""
        a = self.mag[:, min(int(round(freq / self.bin_hz)), self.mag.shape[1] - 1)]
        return np.clip(20.0 * np.log10(a[1:] / a[0]), -60.0, 20.0)


class _Spectrum:
    def __init__(self, freqs: np.ndarray, amps: np.ndarray):
        order = np.argsort(freqs)
        self.f = np.asarray(freqs, dtype=float)[order]
        self.a = np.asarray(amps, dtype=float)[order]
        self.db = 20.0 * np.log10(self.a / self.a.max())

    def at(self, freq: float, tol: float = TOL) -> int | None:
        k = int(np.argmin(np.abs(self.f - freq)))
        return k if abs(self.f[k] - freq) < max(1.5, tol * freq) else None

    def level(self, freq: float, absent: float = ABSENT_DB) -> float:
        k = self.at(freq)
        return absent if k is None else max(absent, float(self.db[k]))


def candidates(freqs: np.ndarray, amps: np.ndarray, a4: float, past: Past | None = None) -> dict[int, list[float]]:
    """回傳 {MIDI 音: 線索}。候選是基音在清單裡的半音，或基音不見但第 2–6 泛音至少有 3 個的半音。"""
    if len(freqs) < 2:
        return {}
    s = _Spectrum(freqs, amps)
    greedy = {n.midi: n for n in find_notes(s.f, s.a, a4=a4, min_energy=5e-4, max_notes=14)}
    strongest = max((n.strength for n in greedy.values()), default=1.0)
    out = {}
    for m in MIDI_RANGE:
        nominal = a4 * 2.0 ** ((m - 69) / 12.0)
        k = s.at(nominal, 0.02)
        f0 = s.f[k] if k is not None else nominal
        levels = [s.level(h * f0) for h in range(1, 7)]
        present = [s.at(h * f0) is not None for h in range(1, 7)]
        if (k is None and sum(present[1:]) < 3 and m not in greedy) or max(levels) < -45.0:
            continue
        excess, rank, owners = 30.0, 0, []
        if k is not None:
            for low, n in greedy.items():
                h = int(round(f0 / n.f0))
                if low < m and 2 <= h <= 12 and abs(f0 / (h * n.f0) - 1.0) < 0.012:
                    e = s.db[k] - 0.5 * (s.level((h - 1) * n.f0, -50.0) + s.level((h + 1) * n.f0, -50.0))
                    owners.append(n)
                    if rank == 0 or e < excess:
                        excess, rank = e, h
        half_odd = np.mean([s.level(r * f0) for r in (0.5, 1.5, 2.5)]) - levels[0]
        n = greedy.get(m)
        independent, before = 0.0, 0.0
        if past is not None:
            own = [past.change(h * f0) for h in (1, 2) if present[h - 1]] or [past.change(f0)]
            mine = np.minimum(np.mean(own, axis=0), 0.0)
            before = float(np.mean(np.mean(own, axis=0)[:7])) if len(mine) else 0.0
            here = mine > -12.0  # 那時候它已經在響
            if owners and here.any():
                # 每個可能的低音都要排除，所以取證據最弱的那個
                independent = min(float(np.max((mine - np.minimum(past.change(o.f0), 0.0))[here])) for o in owners)
        out[m] = [
            levels[0],
            levels[1],
            levels[2],
            sum(present),
            10.0 * np.log10(n.strength / strongest) if n else -40.0,
            float(n is not None),
            float(np.clip(excess, -30.0, 30.0)),
            float(rank > 0),
            float(np.clip(half_odd, -60.0, 40.0)),
            max(0, 52 - m),
            max(0, m - 72),
            abs(1200.0 * np.log2(f0 / nominal)),
            rank,
            float(np.clip(independent, 0.0, 40.0)),
            float(np.clip(before, -40.0, 10.0)),
        ]
    own = {m: (v[FEATURES.index("greedy_db")], v[0]) for m, v in out.items()}
    for m, v in out.items():
        for d in (12, 19, 24):
            v += own.get(m - d, (-50.0, -70.0))
    return out


@lru_cache(maxsize=1)
def _model() -> dict[str, np.ndarray]:
    with np.load(MODEL) as z:
        return {k: z[k] for k in z.files}


def predict(X: np.ndarray, model: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """每列線索是真的音的機率。樹存成攤平的節點陣列，roots 是每棵樹的起點。"""
    z = model or _model()
    X = np.asarray(X, dtype=float)
    score = np.full(len(X), float(z["baseline"]))
    rows = np.arange(len(X))
    for root in z["roots"]:
        node = np.full(len(X), root)
        while True:
            inner = ~z["leaf"][node]
            if not inner.any():
                break
            left = X[rows, z["feature"][node]] <= z["threshold"][node]
            node = np.where(inner, np.where(left, z["left"][node], z["right"][node]), node)
        score += z["value"][node]
    return 1.0 / (1.0 + np.exp(-score))


def fit_envelopes(power: np.ndarray, harm: np.ndarray, slope: float = 1.5, spread: float = 0.7, rounds: int = 6) -> np.ndarray:
    """同時估每個音的泛音包絡，讓各音加起來最接近觀察到的功率。回傳每個音在每個正弦上該有的功率。

    harm[i, k] 是正弦 k 在音 i 裡的階數（0 是不屬於它）。第 i 個音的模型是振幅 ∝ 階數^(-p)，大小和 p 都要估；
    slope、spread 是 p 的先驗（偏離太多要付代價，泛音少的音才不會亂擬合）。輪流更新每個音，用格點搜尋。
    誤差取對數的絕對值，所以一兩個特別強或特別弱的泛音不會帶偏整條包絡；低階泛音的權重較大。
    每個音都已經判定在響，所以它最低的那個泛音至少要分到觀察值 -10 dB 的功率，不會整個被別的音拿走。
    """
    on = harm > 0
    log_h, y = np.log(np.where(on, harm, 1)), np.log(power + 1e-20)
    p = np.full(len(harm), slope)
    gain = np.array([np.min(y[k] + 2.0 * slope * lh[k]) if k.any() else -40.0 for k, lh in zip(on, log_h)])
    model = lambda: np.where(on, np.exp(gain[:, None] - 2.0 * p[:, None] * log_h), 0.0)  # noqa: E731
    slopes = np.arange(0.0, 3.01, 0.25)
    for _ in range(rounds):
        for i, k in enumerate(on):
            if not k.any():
                continue
            m = model()
            others = m[:, k].sum(axis=0) - m[i, k]
            first = int(np.argmin(harm[i, k]))
            least = y[k][first] + 2.0 * slope * log_h[i, k][first] - np.log(10.0)
            gains = np.arange(max(y[k].min() - 6.0, least), y[k].max() + 6.0, 0.3)
            mine = np.exp(gains[None, :, None] - 2.0 * slopes[:, None, None] * log_h[i, k])
            cost = np.sum(np.abs(np.log(mine + others + 1e-20) - y[k]) / np.sqrt(harm[i, k]), axis=2)
            cost += ((slopes[:, None] - slope) / spread) ** 2
            a, b = np.unravel_index(np.argmin(cost), cost.shape)
            p[i], gain[i] = slopes[a], gains[b]
    return model()


def share_partials(freqs: np.ndarray, amps: np.ndarray, midis: list[int], a4: float) -> list[Note]:
    """把正弦分給已經確定的音。幾個音共用一個正弦時，依各音的泛音包絡在那裡該有的功率，按比例分。

    分的是功率：不同音的泛音相位互不相關，疊在一起時是功率相加。所以 share（振幅的倍率）的平方和是 1，不是 share 的和。
    """
    s = _Spectrum(freqs, amps)
    order = np.argsort(freqs)
    claims = []  # 每個音：(f0, {正弦索引: 階數})
    for m in midis:
        nominal = a4 * 2.0 ** ((m - 69) / 12.0)
        f0 = nominal
        for h in (1, 2, 3):
            k = s.at(h * nominal, 0.02)
            if k is not None:
                f0 = s.f[k] / h
                break
        got, ratio = {}, f0
        for h in range(1, 21):
            k = s.at(h * ratio)
            if k is not None and k not in got:
                got[k] = h
                ratio = s.f[k] / h  # 跟著實際的泛音走，容許鋼琴那種越高越偏的情況
        claims.append((f0, got))
    harm = np.zeros((len(midis), len(s.f)))
    for i, (_, got) in enumerate(claims):
        harm[i, list(got)] = list(got.values())
    want = fit_envelopes(s.a**2, harm)
    share = np.sqrt(want / np.maximum(want.sum(axis=0), 1e-30))
    notes = []
    for i, (m, (f0, got)) in enumerate(zip(midis, claims)):
        idx = np.array(list(got), dtype=int)
        mine = s.a[idx] * share[i, idx]
        notes.append(Note(f0, m, 100.0 * (float(midi_of(f0, a4)) - m), 0.5 * float(np.sum(mine**2)), order[idx], harm[i, idx].astype(int), share[i, idx]))
    return notes


def verified_notes(
    freqs: np.ndarray, amps: np.ndarray, a4: float | None = None, past: Past | None = None, threshold: float = THRESHOLD
) -> list[Note]:
    """這一刻有哪些音（由低到高）。a4 不給就自己估；有原始聲音時請給 past，混音的歌靠它分辨泛音和獨立的音。"""
    if len(freqs) < 2:
        return []
    a4 = estimate_a4(freqs, amps) if a4 is None else a4
    c = candidates(freqs, amps, a4, past)
    if not c:
        return []
    midis = [m for m, p in zip(c, predict(np.array(list(c.values())))) if p >= threshold]
    return [n for n in share_partials(freqs, amps, midis, a4) if len(n.partials)]
