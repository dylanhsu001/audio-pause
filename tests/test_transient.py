"""暫態處理的驗收：onset 偵測、分析點的選擇、凍結的聲音不含暫態、相位仍接得上。"""

import numpy as np
import pytest

from audio_pause.freeze import PhaseVocoderFreezer, RandomPhaseFreezer, SineNoiseFreezer
from audio_pause.transient import onset_times, steady_point

FS = 44100
T0 = 2.0
N0 = int(T0 * FS)
N_FFT, HOP = 4096, 1024


def rms_db(x):
    return 10 * np.log10(np.mean(x**2))


def base(seconds=4):
    """440 + 880 Hz 加一點底噪：沒有任何 onset 的穩定聲音。"""
    rng = np.random.default_rng(1)
    t = np.arange(seconds * FS) / FS
    return 0.3 * np.sin(2 * np.pi * 440 * t) + 0.15 * np.sin(2 * np.pi * 880 * t) + 0.01 * rng.standard_normal(len(t))


def with_burst(t_on, level=1.0, decay_s=0.1):
    """在 t_on 加一個指數衰減的雜訊爆點（像小鼓）。"""
    rng = np.random.default_rng(2)
    x = base()
    n = np.arange(len(x) - int(t_on * FS))
    x[int(t_on * FS) :] += level * rng.standard_normal(len(n)) * np.exp(-n / (decay_s * FS))
    return x


def test_steady_sound_has_no_onsets():
    assert len(onset_times(base(), FS, 0.5, 3.5)) == 0
    t = np.arange(4 * FS) / FS
    vib = 0.3 * np.sin(2 * np.pi * np.cumsum(660 * 2 ** (0.5 / 12 * np.sin(2 * np.pi * 6 * t))) / FS)
    assert len(onset_times(vib, FS, 0.5, 3.5)) == 0
    noise = 0.1 * np.random.default_rng(0).standard_normal(4 * FS)
    assert len(onset_times(noise, FS, 0.5, 3.5)) == 0


@pytest.mark.parametrize("t_on", [1.2, 1.95, 2.731])
def test_onset_is_found(t_on):
    on = onset_times(with_burst(t_on), FS, 0.5, 3.5)
    assert len(on) == 1
    assert abs(on[0] - t_on) < 0.015


def test_steady_point_cases():
    full = (N_FFT + 5 * HOP) / FS  # 6 個 frame 約 209 ms
    # 1. onset 離得夠遠：照原樣
    sp = steady_point(with_burst(T0 - full - 0.1), FS, T0, N_FFT, HOP, 6, min_frames=2)
    assert (sp.t, sp.n_frames, sp.moved) == (T0, 6, False)
    # 2. onset 在分析範圍內：仍結束在 t0，少用幾個 frame
    sp = steady_point(with_burst(T0 - 0.16), FS, T0, N_FFT, HOP, 6, min_frames=2)
    assert sp.t == T0 and not sp.moved and 2 <= sp.n_frames < 6
    assert T0 - (N_FFT + (sp.n_frames - 1) * HOP) / FS > sp.onset
    # 3. onset 緊貼 t0：移到 onset 之前
    sp = steady_point(with_burst(T0 - 0.05), FS, T0, N_FFT, HOP, 6, min_frames=2)
    assert sp.moved and sp.n_frames == 6
    assert T0 - 0.05 - 0.06 < sp.t < T0 - 0.05
    # 4. 沒有 onset：照原樣
    sp = steady_point(base(), FS, T0, N_FFT, HOP, 6, min_frames=2)
    assert (sp.t, sp.n_frames, sp.onset, sp.moved) == (T0, 6, None, False)


@pytest.mark.parametrize("cls", [RandomPhaseFreezer, PhaseVocoderFreezer, SineNoiseFreezer])
def test_freeze_excludes_the_burst(cls):
    """停在爆點後 50 ms：不處理會把爆點的雜訊凍住，處理後和沒有爆點時的音量一樣。"""
    x = with_burst(T0 - 0.05)
    clean_db = rms_db(base()[N0 - 4096 : N0])
    plain = cls(x, FS, T0, seed=0, transient=False).render(2 * FS)
    handled = cls(x, FS, T0, seed=0, transient=True).render(2 * FS)
    assert rms_db(plain) - clean_db > 2.0
    assert abs(rms_db(handled) - clean_db) < 1.0


def test_fewer_frames_keeps_analysis_at_t0():
    x = with_burst(T0 - 0.16)
    f = SineNoiseFreezer(x, FS, T0, seed=0, transient=True)
    assert f.steady.t == T0 and f.steady.n_frames < 6
    assert f.state.t0 == T0
    assert {int(round(v)) for v in f.state.sine_freqs} >= {440, 880}


def test_split_keeps_the_new_note_but_not_the_burst():
    """爆點同時進來一個新的音（660 Hz）：back 會漏掉它，split 留下它，而且兩者都不把爆點的雜訊凍住。"""
    x = with_burst(T0 - 0.06, level=0.2)
    n_on = N0 - int(0.06 * FS)
    t = np.arange(len(x) - n_on) / FS
    x[n_on:] += 0.3 * np.sin(2 * np.pi * 660 * t)
    kw = dict(seed=0, drift_cents=0.0, am_db=0.0)
    plain = SineNoiseFreezer(x, FS, T0, transient=False, **kw)
    back = SineNoiseFreezer(x, FS, T0, transient="back", **kw)
    split = SineNoiseFreezer(x, FS, T0, transient="split", **kw)

    def has(f, hz):
        return len(f.state.sine_freqs) > 0 and np.min(np.abs(f.state.sine_freqs - hz)) < 5.0

    assert back.steady.moved and split.steady.moved
    assert has(back, 440) and not has(back, 660)
    assert has(split, 440) and has(split, 660)
    np.testing.assert_array_equal(split.state.noise_env, back.state.noise_env)
    noise_db = lambda f: 10 * np.log10(np.mean(f.state.noise_env**2))  # noqa: E731
    assert noise_db(plain) - noise_db(split) > 3.0


@pytest.mark.parametrize("cls,kw", [(PhaseVocoderFreezer, {}), (SineNoiseFreezer, {"drift_cents": 0.0, "am_db": 0.0, "noise_gain": 0.0})])
def test_phase_still_lands_on_t0_when_moved(cls, kw):
    """分析點被移到爆點之前，凍結的正弦仍然要接在 t0 的相位上。"""
    t = np.arange(4 * FS) / FS
    tone = 0.3 * np.sin(2 * np.pi * 440 * t)
    x = tone.copy()
    n_on = N0 - int(0.05 * FS)
    rng = np.random.default_rng(3)
    x[n_on:N0] += 0.3 * rng.standard_normal(N0 - n_on) * np.exp(-np.arange(N0 - n_on) / (0.02 * FS))
    f = cls(x, FS, T0, seed=0, transient=True, **kw)
    assert f.steady.moved
    y = f.render(int(0.05 * FS))
    assert np.max(np.abs(y - tone[N0 : N0 + len(y)])) < 0.05 * 0.3


def test_transient_handling_is_on_by_default():
    x = with_burst(T0 - 0.05)
    for cls in (RandomPhaseFreezer, PhaseVocoderFreezer, SineNoiseFreezer):
        assert cls(x, FS, T0, seed=0).steady.moved
        assert not cls(x, FS, T0, seed=0, transient=False).steady.moved


def test_focus_keeps_only_the_mid_band():
    from audio_pause.freeze import band_weight

    np.testing.assert_allclose(20 * np.log10(band_weight(np.array([50.0, 200.0, 1000.0, 3000.0, 12000.0]), 200.0, 3000.0)), [-24.0, 0.0, 0.0, 0.0, -24.0], atol=1e-6)
    x = base() + 0.05 * np.random.default_rng(5).standard_normal(4 * FS)
    full = SineNoiseFreezer(x, FS, T0, seed=0)
    mid = SineNoiseFreezer(x, FS, T0, seed=0, focus_hz=(200.0, 3000.0))
    np.testing.assert_allclose(mid.state.sine_amps, full.state.sine_amps)  # 440、880 Hz 在頻段內，不變
    k = int(round(12000 * full.state.n_fft / FS))
    assert abs(20 * np.log10(mid.state.noise_env[k] / full.state.noise_env[k]) + 24.0) < 0.5
