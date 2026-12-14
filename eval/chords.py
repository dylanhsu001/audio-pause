"""有標準答案的合成和弦：用來算「凍結後找到的音」對不對。

每個音是加法合成（基音加泛音），音色由各泛音的振幅決定。
合成訊號比真實樂器理想（沒有殘響、起音、演奏雜音），結果只能當上限看。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FS = 44100
SECONDS = 2.0
T0 = 1.5


def _amps(timbre: str, h: np.ndarray) -> np.ndarray:
    if timbre == "bright":  # 鋸齒波類：1/h
        return 1.0 / h
    if timbre == "mellow":  # 1/h^2，泛音弱
        return 1.0 / h**2
    if timbre == "odd":  # 只有奇數泛音（單簧管類）
        return (h % 2 == 1) / h
    if timbre == "organ":  # 只有前四個泛音
        return np.where(h <= 4, 1.0 / np.sqrt(h), 0.0)
    if timbre == "piano":  # 1/h，頻率另外加 inharmonicity
        return 1.0 / h
    raise ValueError(timbre)


TIMBRES = ("bright", "mellow", "odd", "organ", "piano")


def tone(midi: float, timbre: str, n: int, rng: np.random.Generator, level: float = 0.12, max_harm: int = 24) -> np.ndarray:
    """一個音：音高隨機偏 ±5 cents，各泛音相位隨機。"""
    f0 = 440.0 * 2.0 ** ((midi - 69 + rng.uniform(-0.05, 0.05)) / 12.0)
    h = np.arange(1, max_harm + 1)
    stretch = np.sqrt(1.0 + 4e-4 * h**2) if timbre == "piano" else 1.0  # 鋼琴弦的泛音略偏高
    f = h * f0 * stretch
    a = _amps(timbre, h.astype(float)) * (f < 0.45 * FS)
    t = np.arange(n) / FS
    y = (a[:, None] * np.sin(2.0 * np.pi * f[:, None] * t[None, :] + rng.uniform(0, 2 * np.pi, len(h))[:, None])).sum(axis=0)
    return level * y * 10.0 ** (rng.uniform(-3.0, 3.0) / 20.0)


@dataclass
class Item:
    name: str
    category: str
    midi: tuple[int, ...]  # 標準答案
    x: np.ndarray
    t0: float = T0


def make(name: str, category: str, notes: list[tuple[int, str]], seed: int, noise_db: float = -40.0, hit: bool = False) -> Item:
    rng = np.random.default_rng(seed)
    n = int(SECONDS * FS)
    x = sum(tone(m, timbre, n, rng) for m, timbre in notes)
    x = x + 10.0 ** (noise_db / 20.0) * rng.standard_normal(n)
    if hit:  # 暫停前 60 ms 的鼓（衰減的雜訊）
        n_on = int((T0 - 0.06) * FS)
        k = np.arange(n - n_on)
        x[n_on:] += 0.5 * rng.standard_normal(len(k)) * np.exp(-k / (0.08 * FS))
    return Item(name, category, tuple(sorted(m for m, _ in notes)), x)


def make_change(name: str, before: list[tuple[int, str]], after: list[tuple[int, str]], seed: int, noise_db: float = -40.0) -> Item:
    """暫停前 60 ms 有鼓，而且和弦在鼓點上從 before 換成 after（舊和弦 80 ms 內淡出）。答案是 after。"""
    rng = np.random.default_rng(seed)
    n = int(SECONDS * FS)
    n_on = int((T0 - 0.06) * FS)
    k = np.arange(n - n_on)
    old = sum(tone(m, timbre, n, rng) for m, timbre in before)
    new = sum(tone(m, timbre, n, rng) for m, timbre in after)
    old[n_on:] *= np.exp(-k / (0.02 * FS))
    new[:n_on] = 0.0
    new[n_on:] *= 1.0 - np.exp(-k / (0.005 * FS))
    x = old + new + 10.0 ** (noise_db / 20.0) * rng.standard_normal(n)
    x[n_on:] += 0.5 * rng.standard_normal(len(k)) * np.exp(-k / (0.08 * FS))
    return Item(name, "chord change at drum hit", tuple(sorted(m for m, _ in after)), x)


def test_set() -> list[Item]:
    items: list[Item] = []
    seed = 0

    def add(category: str, chord: tuple[int, ...], timbres, hit: bool = False) -> None:
        nonlocal seed
        seed += 1
        ts = [timbres] * len(chord) if isinstance(timbres, str) else list(timbres)
        label = "+".join(dict.fromkeys(ts))
        items.append(make(f"{'-'.join(map(str, chord))} {label}{' hit' if hit else ''}", category, list(zip(chord, ts)), seed, hit=hit))

    for t in TIMBRES:
        for m in (36, 43, 48, 55, 60, 67, 72, 79, 84):
            add("1 note", (m,), t)
        for chord in ((48, 60), (60, 72), (55, 67)):
            add("2 notes, octave", chord, t)
        for chord in ((48, 55), (60, 67), (60, 64), (60, 63), (65, 72)):
            add("2 notes", chord, t)
        for chord in ((60, 64, 67), (57, 60, 64), (64, 67, 72), (53, 57, 60), (55, 59, 62), (50, 54, 57)):
            add("3 notes", chord, t)
        for chord in ((60, 64, 67, 70), (57, 60, 64, 67), (62, 65, 69, 72), (55, 59, 62, 65)):
            add("4 notes", chord, t)
    for chord in ((36, 60, 64, 67), (41, 57, 60, 65), (43, 59, 62, 67), (38, 57, 62, 66), (33, 57, 60, 64)):
        for top in ("bright", "organ", "piano"):
            add("bass + triad, mixed timbre", chord, ["mellow", top, top, top])
    for chord in ((60, 64, 67), (57, 60, 64), (55, 59, 62, 65), (36, 60, 64, 67)):
        for t in ("bright", "piano", "organ"):
            add("with drum hit", chord, t, hit=True)
    changes = (
        ((60, 64, 67), (60, 65, 69)),
        ((57, 60, 64), (55, 59, 62)),
        ((62, 65, 69, 72), (55, 59, 62, 65)),
        ((48, 60, 64, 67), (41, 57, 60, 65)),
    )
    for a, b in changes:
        for t in ("bright", "piano", "organ"):
            seed += 1
            name = f"{'-'.join(map(str, a))} > {'-'.join(map(str, b))} {t}"
            items.append(make_change(name, [(m, t) for m in a], [(m, t) for m in b], seed))
    return items
