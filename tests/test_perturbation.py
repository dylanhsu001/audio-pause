"""微擾動的驗收：漂移與調幅的大小符合設定、諧波比不變、音量不變、暫停點仍接得上。"""

import numpy as np
from scipy.signal import hilbert

from audio_pause.freeze import SineNoiseFreezer
from audio_pause.player import render_pause_demo
from audio_pause.sinusoidal import Lfo, oscillator_bank, render_sines

FS = 44100
T0 = 2.0
N0 = int(T0 * FS)


def sine(f0=1000.0, a=0.3, seconds=4):
    t = np.arange(seconds * FS) / FS
    return a * np.sin(2 * np.pi * f0 * t)


def cents_track(y, f0):
    """用解析訊號的相位差估瞬時頻率，換成相對 f0 的 cents（去掉頭尾）。"""
    ph = np.unwrap(np.angle(hilbert(y)))
    k = FS // 20  # 每 50 ms 取一次平均頻率
    f = (ph[k::k] - ph[:-k:k]) / (2 * np.pi * k / FS)
    return 1200 * np.log2(f[4:-4] / f0)


def test_lfo_unit_std_and_integral():
    rng = np.random.default_rng(0)
    lfo = Lfo.random(rng, (50,), 3.0)
    t = np.arange(0, 200, 0.01)
    v = lfo.value(t)
    assert v.shape == (50, len(t))
    assert abs(v.std() - 1.0) < 0.05
    assert lfo.freqs.max() <= 3.0 and lfo.freqs.min() >= 3.0 / 8
    np.testing.assert_allclose(lfo.integral(t)[:, -1], np.trapezoid(v, t, axis=1), atol=2e-3)


def test_zero_perturbation_is_static():
    x = sine()
    f = SineNoiseFreezer(x, FS, T0, seed=0, drift_cents=0.0, am_db=0.0, noise_gain=0.0)
    s = f.state
    static, _ = oscillator_bank(s.sine_freqs, s.sine_amps, s.sine_phases, FS, FS)
    np.testing.assert_allclose(f.render(FS), static, atol=1e-9)


def test_default_is_mild_perturbation():
    x = sine()
    a = SineNoiseFreezer(x, FS, T0, seed=0).render(FS)
    b = SineNoiseFreezer(x, FS, T0, seed=0, drift_cents=2.0, am_db=1.0).render(FS)
    np.testing.assert_array_equal(a, b)


def test_drift_size_and_level():
    x = sine()
    f = SineNoiseFreezer(x, FS, T0, seed=1, drift_cents=4.0, noise_gain=0.0)
    y = f.render(30 * FS)
    c = cents_track(y, f.state.sine_freqs[0])
    assert 2.0 < c.std() < 6.0  # 設定 4 cents
    assert np.abs(c).max() < 4.0 * 2.6  # 三個正弦相加，最多約 2.45 個標準差
    assert abs(10 * np.log10(np.mean(y**2) / np.mean(x**2))) < 0.2


def test_am_size_and_ramp():
    x = sine()
    f = SineNoiseFreezer(x, FS, T0, seed=2, am_db=1.5, noise_gain=0.0)
    y = f.render(30 * FS)
    env_db = 20 * np.log10(np.abs(hilbert(y))[FS:-FS] / 0.3)
    assert 0.75 < env_db.std() < 2.25  # 設定 1.5 dB
    strong = SineNoiseFreezer(x, FS, T0, seed=2, am_db=3.0, noise_gain=0.0).render(30 * FS)
    for out in (y, strong):  # 起伏不改變平均音量
        assert abs(10 * np.log10(np.mean(out[FS:] ** 2) / np.mean(x**2))) < 0.4
    assert abs(cents_track(y, f.state.sine_freqs[0]).mean()) < 0.5  # 調幅不動音高
    head = 20 * np.log10(np.abs(hilbert(y[: FS // 2]))[200:400] / 0.3)
    assert np.abs(head).max() < 0.2  # 剛進入凍結時振幅還沒開始起伏


def test_harmonic_ratio_is_preserved():
    """兩個 partial 用同一個漂移，瞬時頻率的比值不變。"""
    rng = np.random.default_rng(3)
    drift = Lfo.random(rng, (), 3.0)
    tracks = []
    for f0 in (500.0, 1500.0):
        y = render_sines(np.array([f0]), np.array([0.2]), np.zeros(1), 0, 10 * FS, FS, drift_cents=10.0, drift_lfo=drift)
        tracks.append(cents_track(y, f0))
    assert tracks[0].std() > 5.0
    np.testing.assert_allclose(tracks[0], tracks[1], atol=0.05)


def test_streaming_is_seamless_with_perturbation():
    x = sine() + 0.01 * np.random.default_rng(0).standard_normal(4 * FS)
    kw = dict(seed=3, drift_cents=3.0, am_db=1.0)
    whole = SineNoiseFreezer(x, FS, T0, **kw).render(9000)
    f = SineNoiseFreezer(x, FS, T0, **kw)
    parts = np.concatenate([f.render(5000), f.render(1), f.render(3999)])
    np.testing.assert_allclose(parts, whole, atol=1e-9)


def test_pause_is_still_continuous():
    x = sine(440.0)
    f = SineNoiseFreezer(x, FS, T0, seed=0, drift_cents=3.0, am_db=1.5)
    y, _ = render_pause_demo(x, FS, T0, f, hold_s=2.0)
    # crossfade 的 30 ms 內要和原音幾乎重合；之後音高開始漂移，本來就會慢慢分開
    n = N0 + int(0.03 * FS)
    assert np.max(np.abs(y[N0:n] - x[N0:n])) < 0.1 * 0.3
    assert np.max(np.abs(y[N0 : N0 + 200] - x[N0 : N0 + 200])) < 0.005 * 0.3
