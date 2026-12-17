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


def share_partials(freqs: np.ndarray, amps: np.ndarray, midis: list[int], a4: float) -> list[Note]:
    """把正弦分給已經確定的音。幾個音共用一個正弦時，依各音「這一階泛音大概多大聲」的比例分。

    每個音的大小由只屬於它自己的泛音估計（振幅乘階數的中位數）；全都共用時取最小的，避免高估。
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
    owners = np.zeros(len(s.f), dtype=int)
    for _, got in claims:
        owners[list(got)] += 1
    want = np.zeros((len(midis), len(s.f)))
    for i, (_, got) in enumerate(claims):
        own = [s.a[k] * h for k, h in got.items() if owners[k] == 1]
        size = np.median(own) if own else min((s.a[k] * h for k, h in got.items()), default=0.0)
        for k, h in got.items():
            want[i, k] = size / h
    share = want / np.maximum(want.sum(axis=0), 1e-30)
    notes = []
    for i, (m, (f0, got)) in enumerate(zip(midis, claims)):
        idx = np.array(list(got), dtype=int)
        harm = np.array(list(got.values()), dtype=int)
        mine = s.a[idx] * share[i, idx]
        notes.append(Note(f0, m, 100.0 * (float(midi_of(f0, a4)) - m), 0.5 * float(np.sum(mine**2)), order[idx], harm, share[i, idx]))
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
