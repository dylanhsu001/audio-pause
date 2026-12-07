"""Baseline A 的驗收：音量、長時頻譜、串流一致、暫停與恢復處沒有爆音。"""

import numpy as np
import pytest
from scipy.signal import welch

from audio_pause.freeze import RandomPhaseFreezer
from audio_pause.player import render_pause_demo

FS = 44100
T0 = 2.0


def rms_db(x):
    return 10 * np.log10(np.mean(x**2))


@pytest.fixture(scope="module")
def tone_noise():
    """440 Hz + 880 Hz 正弦加白雜訊，4 秒。"""
    rng = np.random.default_rng(1)
    t = np.arange(4 * FS) / FS
    return 0.3 * np.sin(2 * np.pi * 440 * t) + 0.15 * np.sin(2 * np.pi * 880 * t) + 0.05 * rng.standard_normal(len(t))


@pytest.mark.parametrize("kind", ["tone_noise", "noise", "sine"])
def test_level_matches_input(kind, tone_noise):
    rng = np.random.default_rng(2)
    t = np.arange(4 * FS) / FS
    x = {
        "tone_noise": tone_noise,
        "noise": 0.1 * rng.standard_normal(len(t)),
        "sine": 0.3 * np.sin(2 * np.pi * 1000 * t),
    }[kind]
    y = RandomPhaseFreezer(x, FS, T0, seed=0).render(5 * FS)
    ref = x[int(T0 * FS) - 4096 : int(T0 * FS)]
    assert abs(rms_db(y) - rms_db(ref)) < 1.0


def test_long_term_spectrum_close(tone_noise):
    y = RandomPhaseFreezer(tone_noise, FS, T0, seed=0).render(5 * FS)
    f, p_ref = welch(tone_noise, FS, nperseg=4096)
    _, p_out = welch(y, FS, nperseg=4096)
    assert abs(f[np.argmax(p_out)] - 440) < FS / 4096
    # 每 1 kHz 一個頻帶，比較頻帶能量（dB）
    edges = np.arange(0, 20001, 1000)
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = (f >= lo) & (f < hi)
        diff = 10 * np.log10(p_out[band].sum() / p_ref[band].sum())
        assert abs(diff) < 2.0, f"{lo}-{hi} Hz 差 {diff:.1f} dB"


def test_streaming_is_seamless(tone_noise):
    whole = RandomPhaseFreezer(tone_noise, FS, T0, seed=3).render(3000)
    f = RandomPhaseFreezer(tone_noise, FS, T0, seed=3)
    parts = np.concatenate([f.render(1000), f.render(1), f.render(1999)])
    np.testing.assert_allclose(parts, whole)


def test_no_click_at_pause_and_resume():
    t = np.arange(4 * FS) / FS
    x = 0.3 * np.sin(2 * np.pi * 440 * t)
    y, (start, end) = render_pause_demo(x, FS, T0, RandomPhaseFreezer(x, FS, T0, seed=0), hold_s=2.0)
    n_fade = start - int(T0 * FS)
    # 多出來的長度 = 凍結段 + 一次 crossfade（恢復時原音從 t0 重播那一小段）
    assert len(y) == len(x) + (end - start) + n_fade
    d = np.abs(np.diff(y))
    steady = max(d[: int(T0 * FS)].max(), d[start:end].max())
    for edge in (int(T0 * FS), end):
        assert d[edge - 2 : edge + n_fade + 2].max() < 1.5 * steady


def test_silence_stays_silent():
    y = RandomPhaseFreezer(np.zeros(FS), FS, 0.5, seed=0).render(FS)
    assert np.max(np.abs(y)) == 0.0
