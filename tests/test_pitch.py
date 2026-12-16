"""扒譜用的分析：低頻長窗。"""

import numpy as np

from audio_pause.notes import find_notes
from audio_pause.pitch import GUARD_S, clear_span, long_window_sines, pitch_freezer

FS = 44100


def chord(midis, seconds, rng, n_harm=12, decay=0.0):
    t = np.arange(int(seconds * FS)) / FS
    y = np.zeros(len(t))
    for m in midis:
        f0 = 440.0 * 2.0 ** ((m - 69) / 12.0)
        for h in range(1, n_harm + 1):
            y += 0.08 / h * np.cos(2 * np.pi * h * f0 * t + rng.uniform(0, 2 * np.pi))
    return y * np.exp(-decay * t)


def test_low_notes_are_resolved():
    rng = np.random.default_rng(0)
    x = chord([36, 43], 2.5, rng) + 1e-4 * rng.standard_normal(int(2.5 * FS))  # C2 + G2
    s = pitch_freezer(x, FS, 1.5).state
    assert {n.midi for n in find_notes(s.sine_freqs, s.sine_amps)} == {36, 43}


def test_window_stays_between_the_neighbouring_onsets():
    rng = np.random.default_rng(1)
    gap = int(0.3 * FS)
    first, second, third = chord([60], 1.0, rng), chord([48, 55], 0.3, rng, decay=2.0), chord([50, 57], 1.2, rng, decay=2.0)
    assert len(second) == gap
    x = np.concatenate([0.05 * first, second, third]) + 1e-4 * rng.standard_normal(len(first) + gap + len(third))
    lo, hi = clear_span(x, FS, 1.1)
    assert 1.0 < lo < 1.0 + 2.5 * GUARD_S
    assert 1.3 - 2.5 * GUARD_S < hi < 1.3
    freqs, amps, _ = long_window_sines(x, FS, 1.1)
    assert {n.midi for n in find_notes(freqs, amps)} == {48, 55}  # 沒有混進前一個或下一個和弦


def test_frozen_sound_continues_from_the_pause_point():
    rng = np.random.default_rng(2)
    # 各音只有基音：泛音互相重疊時兩個正弦分不開，相位本來就接不準，這裡只驗外推到 t0 的計算
    x = chord([45, 52, 61, 90], 3.0, rng, n_harm=1)
    t0 = 1.5
    y = pitch_freezer(x, FS, t0).render(1024)
    ref = x[int(t0 * FS) : int(t0 * FS) + 1024]
    assert np.sqrt(np.mean((y - ref) ** 2)) < 0.1 * np.sqrt(np.mean(ref**2))
