"""Baseline B 的驗收：音量、頻率、相位在暫停點接得上、音調乾淨（和 A 對照）。"""

import numpy as np
import pytest
from scipy.signal import hilbert

from audio_pause.freeze import PhaseVocoderFreezer, RandomPhaseFreezer, peak_owner
from audio_pause.player import render_pause_demo

FS = 44100
T0 = 2.0
N0 = int(T0 * FS)


def rms_db(x):
    return 10 * np.log10(np.mean(x**2))


def peak_freq(y):
    """用補零 FFT 加拋物線內插估最高峰的頻率（Hz）。"""
    n = len(y)
    S = 20 * np.log10(np.abs(np.fft.rfft(y * np.hanning(n), 8 * n)) + 1e-12)
    k = int(np.argmax(S))
    a, b, c = S[k - 1], S[k], S[k + 1]
    return (k + 0.5 * (a - c) / (a - 2 * b + c)) * FS / (8 * n)


def envelope_ripple(y):
    env = np.abs(hilbert(y))[2000:-2000]
    return env.std() / env.mean()


def signals():
    rng = np.random.default_rng(1)
    t = np.arange(4 * FS) / FS
    return {
        "sine": 0.3 * np.sin(2 * np.pi * 1000.3 * t),
        "noise": 0.1 * rng.standard_normal(len(t)),
        "tone_noise": 0.3 * np.sin(2 * np.pi * 440 * t) + 0.15 * np.sin(2 * np.pi * 880 * t) + 0.05 * rng.standard_normal(len(t)),
    }


def test_peak_owner():
    mag = np.array([0, 1, 5, 1, 0, 0, 0, 2, 7, 2, 0, 0], dtype=float)
    owner = peak_owner(mag)
    assert owner[2] == 2 and owner[8] == 8
    assert owner[0] == 2 and owner[4] == 2
    assert owner[6] == 8 and owner[11] == 8
    np.testing.assert_array_equal(peak_owner(np.zeros(8)), np.arange(8))


@pytest.mark.parametrize("lock", [True, False])
@pytest.mark.parametrize("kind", ["sine", "noise", "tone_noise"])
def test_level_matches_input(kind, lock):
    x = signals()[kind]
    y = PhaseVocoderFreezer(x, FS, T0, phase_lock=lock).render(5 * FS)
    assert abs(rms_db(y) - rms_db(x[N0 - 4096 : N0])) < 1.0


@pytest.mark.parametrize("lock", [True, False])
def test_sine_frequency_and_clean_tone(lock):
    x = signals()["sine"]
    y = PhaseVocoderFreezer(x, FS, T0, phase_lock=lock, match_rms=False).render(5 * FS)
    assert abs(peak_freq(y[:FS]) - 1000.3) < 1.0
    assert abs(peak_freq(y[-FS:]) - 1000.3) < 1.0
    assert abs(rms_db(y) - rms_db(x)) < 0.2  # 不靠校正，理論增益就要對
    assert envelope_ripple(y[:FS]) < 0.02


def test_random_phase_tone_is_not_clean():
    """對照：A 把純正弦變成振幅一直在抖的窄頻雜訊。"""
    x = signals()["sine"]
    y = RandomPhaseFreezer(x, FS, T0, seed=0).render(5 * FS)
    assert envelope_ripple(y[:FS]) > 0.2


def test_phase_continues_from_t0():
    t = np.arange(4 * FS) / FS
    x = 0.3 * np.sin(2 * np.pi * 440 * t)
    y, (start, end) = render_pause_demo(x, FS, T0, PhaseVocoderFreezer(x, FS, T0), hold_s=2.0)
    # 進入凍結後的前 100 ms 應該和「原音繼續播」幾乎一樣
    n = N0 + int(0.1 * FS)
    assert np.max(np.abs(y[N0:n] - x[N0:n])) < 0.05 * 0.3


def test_streaming_is_seamless():
    x = signals()["tone_noise"]
    whole = PhaseVocoderFreezer(x, FS, T0).render(3000)
    f = PhaseVocoderFreezer(x, FS, T0)
    parts = np.concatenate([f.render(1000), f.render(1), f.render(1999)])
    np.testing.assert_allclose(parts, whole)


def test_no_click_at_pause_and_resume():
    t = np.arange(4 * FS) / FS
    x = 0.3 * np.sin(2 * np.pi * 440 * t)
    y, (start, end) = render_pause_demo(x, FS, T0, PhaseVocoderFreezer(x, FS, T0), hold_s=2.0)
    d = np.abs(np.diff(y))
    n_fade = start - N0
    steady = max(d[:N0].max(), d[start:end].max())
    for edge in (N0, end):
        assert d[edge - 2 : edge + n_fade + 2].max() < 1.5 * steady


def test_silence_stays_silent():
    y = PhaseVocoderFreezer(np.zeros(FS), FS, 0.5).render(FS)
    assert np.max(np.abs(y)) == 0.0
