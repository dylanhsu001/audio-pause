"""把凍結的正弦歸組成「音」：每個音是一個基音加上它的泛音。

只用暫停那一刻的正弦清單（頻率、振幅），不看時間上的變化。
原理上的極限：兩個音差八度或五度時泛音重疊，單一快照無法完全分清。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from math import gcd

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_of(f, a4: float = 440.0) -> np.ndarray:
    return 69.0 + 12.0 * np.log2(np.asarray(f, dtype=float) / a4)


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def estimate_a4(freqs: np.ndarray, amps: np.ndarray) -> float:
    """估整段錄音的調音基準（A4 是幾 Hz）：各正弦離最近半音的偏差，做以振幅加權的圓平均。

    錄音不一定是 A4 = 440 Hz（古樂、走音的錄音），不修正的話音名會整批偏掉。
    """
    if len(freqs) == 0:
        return 440.0
    dev = 2.0 * np.pi * (midi_of(freqs) % 1.0)  # 偏差當成角度，±50 cents 繞一圈
    mean = np.angle(np.sum(amps * np.exp(1j * dev))) / (2.0 * np.pi)  # 單位：半音，-0.5 到 0.5
    return float(440.0 * 2.0 ** (mean / 12.0))


@dataclass
class Note:
    f0: float  # Hz
    midi: int  # 最接近的 MIDI 音
    cents: float  # 相對該 MIDI 音偏多少
    strength: float  # 分到這個音的功率（各泛音振幅平方和的一半）
    partials: np.ndarray  # 屬於這個音的正弦索引
    harmonics: np.ndarray  # 各是第幾泛音
    share: np.ndarray  # 每個正弦的振幅有多少比例算這個音的（0–1）；泛音和別的音共用時小於 1

    @property
    def name(self) -> str:
        return note_name(self.midi)


def _match(f0: float, freqs: np.ndarray, resid: np.ndarray, tol_cents: float, tol_hz: float, max_harm: int):
    """沿著泛音列一個一個找：第 h 泛音的預期位置跟著上一個配到的泛音走，容許鋼琴那種越高越偏的情況。"""
    idx, harm = [], []
    ratio = f0  # 目前估計的「每一階泛音的頻率」
    top = freqs[-1] * 1.02
    for h in range(1, max_harm + 1):
        target = h * ratio
        if target > top:
            break
        k = int(np.argmin(np.abs(freqs - target)))
        if resid[k] > 0.0 and abs(freqs[k] - target) < max(tol_hz, target * (2.0 ** (tol_cents / 1200.0) - 1.0)):
            idx.append(k)
            harm.append(h)
            ratio = freqs[k] / h
    return np.array(idx, dtype=int), np.array(harm, dtype=int)


def _weight(f0: float, harm: np.ndarray) -> np.ndarray:
    """Klapuri (2006) 式的泛音權重 (f0 + 27) / (h*f0 + 320)：越高的泛音貢獻越小。"""
    return (f0 + 27.0) / (harm * f0 + 320.0)


def find_notes(
    freqs: np.ndarray,
    amps: np.ndarray,
    fmin: float = 40.0,
    fmax: float = 2100.0,
    tol_cents: float = 12.0,
    tol_hz: float = 1.5,
    max_harm: int = 20,
    max_notes: int = 8,
    min_energy: float = 0.03,
    power: float = 0.5,
    missing_penalty: float = 0.0,
    octave_db: float = 12.0,
    rise_db: float | None = 6.0,
    a4: float = 440.0,
) -> list[Note]:
    """泛音歸組。做法是反覆挑出最顯著的基頻、扣掉它解釋掉的振幅：

    1. 候選基頻：每個還有剩餘振幅的正弦頻率，以及它的 1/2、1/3、1/4（基音可能很弱或不見）。
    2. 每個候選沿泛音列配對（容許誤差 tol_cents，至少 tol_hz），分數 = 配到的泛音的加權和。
       要求至少配到 2 個泛音，而且配到的階數最大公因數是 1（全是偶數階的話其實是高八度的音）。
       容許誤差設得緊（12 cents）是有用意的：十二平均律的大三度比第 5 泛音高 14 cents，
       緊一點才不會把和弦的三音併進低音的泛音列。
       missing_penalty 是缺席泛音的懲罰，預設 0：實測它會打壞只有奇數泛音的音色（2026-12-14 消融）。
    3. 取分數最高的當成一個音。它的每個泛音「該有多少」用相鄰泛音的中位數估計，只扣掉這麼多；
       比鄰居高出一截的泛音多半和別的音共用，多出來的留給之後的音。
    4. 八度檢查：至少兩個偶數階泛音比相鄰奇數階的幾何平均高 octave_db 以上（預設 12，2026-12-16 用有標註的錄音選的），就判定高八度的音也在，
       把多出來的部分給它（Yeh 等人 2010 的頻譜平滑原則）。單一快照下這只是合理的猜測。
    5. 一個音解釋的能量不到全部正弦能量的 min_energy 就停。
    同一個 MIDI 音出現兩次時合併。a4 是調音基準。
    """
    if len(freqs) == 0:
        return []
    order = np.argsort(freqs)
    freqs, amps = np.asarray(freqs, dtype=float)[order], np.asarray(amps, dtype=float)[order]
    resid = amps.copy()
    total_energy = 0.5 * float(np.sum(amps**2))
    found: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []  # (f0, 正弦索引, 階數, 拿走的振幅)

    def take_note(f0: float, idx: np.ndarray, harm: np.ndarray, take: np.ndarray) -> None:
        low = harm <= 6
        wsum = float(np.sum(take[low]))
        f0_ref = float(np.sum(take[low] * freqs[idx][low] / harm[low]) / wsum) if wsum > 0 else float(f0)
        found.append((f0_ref, idx, harm, take))
        resid[idx] = np.maximum(resid[idx] - take, 0.0)

    while len(found) < max_notes:
        live = resid > 1e-3 * amps.max()
        if not live.any():
            break
        cands = np.unique(np.round(np.concatenate([freqs[live] / d for d in (1, 2, 3, 4)]), 2))
        cands = cands[(cands >= fmin) & (cands <= fmax)]
        best = None
        for f0 in cands:
            idx, harm = _match(f0, freqs, resid, tol_cents, tol_hz, max_harm)
            if len(idx) < 2 or reduce(gcd, harm.tolist()) != 1:
                continue
            r = resid[idx]
            missing = np.setdiff1d(np.arange(1, harm[-1]), harm)
            s = float(np.sum(_weight(f0, harm) * r**power))
            s -= missing_penalty * float(np.sum(_weight(f0, missing))) * float(np.mean(r)) ** power
            if best is None or s > best[0]:
                best = (s, f0, idx, harm)
        if best is None or best[0] <= 0.0:
            break
        _, f0, idx, harm = best
        # 缺基音：低八度的候選如果連大部分低階奇數泛音都配得到，它才是真正的音
        # （只配到 3、9 這類階數的，是和弦湊出來的低八度鬼音）
        while f0 / 2.0 >= fmin:
            idx2, harm2 = _match(f0 / 2.0, freqs, resid, tol_cents, tol_hz, max_harm)
            if len(np.intersect1d(harm2, [1, 3, 5, 7, 9])) < 4:
                break
            f0, idx, harm = f0 / 2.0, idx2, harm2
        r = resid[idx]
        padded = np.concatenate([r[:1], r, r[-1:]])
        smooth = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
        take = np.minimum(r, 1.5 * smooth)
        # 一個音的泛音不該比它最前面兩個配到的泛音強太多；強出 rise_db 以上的部分留給別的音。
        # 這是為了「低音加和弦」：根音位置的大三和弦，和弦音剛好都落在低音的泛音上。
        # 代價：有共振峰的聲音（人聲的母音）會在強的泛音上多報音。
        if rise_db is not None and len(take) > 2:
            take[2:] = np.minimum(take[2:], 10.0 ** (rise_db / 20.0) * max(take[0], take[1]))
        if 0.5 * float(np.sum(take**2)) < min_energy * total_energy:
            break

        # 八度檢查：偶數階是否明顯高過相鄰奇數階
        pos = {int(h): i for i, h in enumerate(harm)}
        excess = []
        for h in harm[harm % 2 == 0]:
            if int(h) - 1 in pos and int(h) + 1 in pos:
                ref = np.sqrt(r[pos[int(h) - 1]] * r[pos[int(h) + 1]])
                excess.append((pos[int(h)], ref, 20.0 * np.log10(r[pos[int(h)]] / max(ref, 1e-30))))
        strong = [e for e in excess if e[2] >= octave_db]
        if len(strong) >= 2:
            even = harm % 2 == 0
            base = take.copy()
            for i, ref, _ in excess:
                base[i] = min(r[i], ref)  # 低的那個音在偶數階只拿「和奇數階一樣平滑」的量
            take_note(f0, idx, harm, base)
            upper = np.maximum(r[even] - base[even], 0.0)
            take_note(2.0 * f0, idx[even], harm[even] // 2, upper)
        else:
            take_note(f0, idx, harm, take)

    merged: dict[int, list] = {}
    for f0, idx, harm, take in found:
        m = float(midi_of(f0, a4))
        merged.setdefault(int(round(m)), []).append((f0, idx, harm, take))
    notes = []
    for midi, parts in merged.items():
        f0 = max(parts, key=lambda p: float(np.sum(p[3] ** 2)))[0]
        idx = np.concatenate([p[1] for p in parts])
        harm = np.concatenate([p[2] for p in parts])
        take = np.concatenate([p[3] for p in parts])
        m = float(midi_of(f0, a4))
        notes.append(Note(f0, midi, 100.0 * (m - midi), 0.5 * float(np.sum(take**2)), order[idx], harm, take / np.maximum(amps[idx], 1e-30)))
    return sorted(notes, key=lambda n: n.f0)


def peaks_as_notes(freqs: np.ndarray, amps: np.ndarray, rel_db: float = -30.0) -> list[int]:
    """對照組：不做歸組，每個夠強的正弦直接當成一個音（回傳不重複的 MIDI 音）。"""
    if len(freqs) == 0:
        return []
    keep = amps >= amps.max() * 10.0 ** (rel_db / 20.0)
    return sorted({int(round(m)) for m in midi_of(np.asarray(freqs)[keep])})
