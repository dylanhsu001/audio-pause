"""S+N 的驗收：頻率與振幅估計、雜訊包絡平坦、雜訊不被當成正弦、相位接續、音量。"""

import numpy as np
import pytest
from scipy.signal import hilbert

from audio_pause.freeze import SineNoiseFreezer, analyze
from audio_pause.player import render_pause_demo
from audio_pause.sinusoidal import merge_close, oscillator_bank

FS = 44100
T0 = 2.0
N0 = int(T0 * FS)
SIGMA = 0.05


def rms_db(x):
    return 10 * np.log10(np.mean(x**2))


def make(kind):
    rng = np.random.default_rng(1)
    t = np.arange(4 * FS) / FS
    tones = 0.3 * np.sin(2 * np.pi * 440 * t + 0.7) + 0.15 * np.sin(2 * np.pi * 880 * t + 2.0)
    noise = SIGMA * rng.standard_normal(len(t))
    return {"tones": tones, "noise": noise, "tone_noise": tones + noise}[kind]


def test_frequencies_and_amplitudes():
    s = analyze(make("tone_noise"), FS, T0)
    for f0, a0 in ((440.0, 0.3), (880.0, 0.15)):
        i = int(np.argmin(np.abs(s.sine_freqs - f0)))
        assert abs(s.sine_freqs[i] - f0) < 1.0
        assert abs(20 * np.log10(s.sine_amps[i] / a0)) < 0.5


def test_noise_envelope_flat_and_right_level():
    s = analyze(make("tone_noise"), FS, T0)
    f = np.arange(len(s.noise_env)) * FS / s.n_fft
    env_db = 20 * np.log10(s.noise_env[(f > 200) & (f < 18000)] / SIGMA)
    assert abs(env_db.mean()) < 1.0  # 平均和真正的雜訊標準差差不到 1 dB
    assert env_db.std() < 1.5  # 大致平坦
    assert env_db.max() < 4.0  # 估計本身的統計起伏約 3 dB
    for f0 in (440.0, 880.0):  # 正弦所在的位置沒有殘留的凸起
        assert abs(20 * np.log10(s.noise_env[int(round(f0 * s.n_fft / FS))] / SIGMA)) < 3.0
    assert len(s.sine_freqs) == 2  # 只找到那兩個正弦，沒有多餘的


def test_noise_is_not_mistaken_for_sines():
    s = analyze(make("noise"), FS, T0)
    sine_power = 0.5 * np.sum(s.sine_amps**2)
    assert sine_power < 0.1 * SIGMA**2


@pytest.mark.parametrize("kind", ["tones", "noise", "tone_noise"])
def test_level_matches_input(kind):
    x = make(kind)
    y = SineNoiseFreezer(x, FS, T0, seed=0).render(5 * FS)
    assert abs(rms_db(y) - rms_db(x[N0 - 4096 : N0])) < 1.0


def test_tone_stays_clean_under_noise():
    """正弦部分單獨聽是穩定的，不會像 A 那樣抖。"""
    f = SineNoiseFreezer(make("tone_noise"), FS, T0, seed=0, noise_gain=0.0)
    y = f.render(FS)
    keep = np.argsort(f.state.sine_amps)[-1:]
    one, _ = oscillator_bank(f.state.sine_freqs[keep], f.state.sine_amps[keep], f.state.sine_phases[keep], FS, FS)
    env = np.abs(hilbert(one))[2000:-2000]
    assert env.std() / env.mean() < 0.02
    assert abs(rms_db(y) - 10 * np.log10(0.5 * (0.3**2 + 0.15**2))) < 0.5


def test_phase_continues_from_t0():
    x = make("tones")
    y, _ = render_pause_demo(x, FS, T0, SineNoiseFreezer(x, FS, T0, seed=0, drift_cents=0.0, am_db=0.0), hold_s=2.0)
    n = N0 + int(0.1 * FS)
    assert np.max(np.abs(y[N0:n] - x[N0:n])) < 0.05 * 0.45


def test_gains_are_independent():
    x = make("tone_noise")
    only_sines = SineNoiseFreezer(x, FS, T0, seed=0, noise_gain=0.0).render(FS)
    only_noise = SineNoiseFreezer(x, FS, T0, seed=0, sine_gain=0.0).render(FS)
    both = SineNoiseFreezer(x, FS, T0, seed=0).render(FS)
    np.testing.assert_allclose(only_sines + only_noise, both, atol=1e-12)
    assert abs(rms_db(only_noise) - 20 * np.log10(SIGMA)) < 1.0


def test_streaming_is_seamless():
    x = make("tone_noise")
    whole = SineNoiseFreezer(x, FS, T0, seed=3).render(9000)
    f = SineNoiseFreezer(x, FS, T0, seed=3)
    parts = np.concatenate([f.render(5000), f.render(1), f.render(3999)])
    np.testing.assert_allclose(parts, whole, atol=1e-9)


def test_silence_stays_silent():
    y = SineNoiseFreezer(np.zeros(FS), FS, 0.5, seed=0).render(FS)
    assert np.max(np.abs(y)) < 1e-9


def test_merge_close_keeps_power_and_leaves_other_notes_alone():
    # 440 和 466.2 Hz 差一個半音，是兩個不同的音；2232 和 2262.7 Hz 只差 24 音分
    f, a, ph = merge_close([440.0, 2232.0, 2262.7, 466.2], [0.3, 0.1, 0.13, 0.2], [0.0, 1.0, 2.0, 3.0], 40.0)
    assert len(f) == 3 and np.allclose(f[[0, 2]], [440.0, 466.2]) and np.allclose(a[[0, 2]], [0.3, 0.2])
    assert 2247.0 < f[1] < 2262.7 and a[1] == pytest.approx(np.hypot(0.1, 0.13)) and ph[1] == 2.0  # 偏向較強的那個，相位也用它的
    assert np.sum(a**2) == pytest.approx(0.3**2 + 0.1**2 + 0.13**2 + 0.2**2)
    same = merge_close([440.0, 2232.0, 2262.7], [0.3, 0.1, 0.13], [0.0, 1.0, 2.0], 0.0)
    assert np.allclose(same[0], [440.0, 2232.0, 2262.7]) and np.allclose(same[1], [0.3, 0.1, 0.13])


def test_merging_close_partials_removes_the_steady_beat():
    t = np.arange(4 * FS) / FS
    x = 0.2 * np.sin(2 * np.pi * 4000 * t) + 0.2 * np.sin(2 * np.pi * 4080 * t + 1.0)  # 差 34 音分，每秒干涉 80 次
    still = dict(drift_cents=0.0, am_db=0.0, noise_gain=0.0, transient=False, seed=0)
    ripple = {}
    for cents in (0.0, 40.0):
        fz = SineNoiseFreezer(x, FS, T0, merge_cents=cents, **still)
        env = np.abs(hilbert(fz.render(FS)))[2000:-2000]
        ripple[cents] = env.std() / env.mean()
        if cents:
            assert len(fz.state.sine_freqs) == 1 and abs(fz.state.sine_freqs[0] - np.sqrt(4000 * 4080)) < 2.0
            assert fz.state.sine_amps[0] == pytest.approx(0.2 * np.sqrt(2), rel=0.05)
        else:
            assert len(fz.state.sine_freqs) == 2  # 預設不合併，和以前一樣
    assert ripple[0.0] > 0.3 and ripple[40.0] < 0.02
