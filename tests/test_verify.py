"""候選＋驗證：樹的計算、泛音分配，以及找回小聲的音。"""

import numpy as np
import pytest

from audio_pause.notes import find_notes
from audio_pause.verify import FEATURES, Past, _model, candidates, predict, share_partials, verified_notes


def series(midi, n=12, level=1.0):
    h = np.arange(1, n + 1)
    return h * 440.0 * 2.0 ** ((midi - 69) / 12.0), level / h


def mix(*parts):
    """和弦的正弦清單；太近（2 Hz 內）的兩個合成一個，像真的頻譜分析那樣。"""
    f = np.concatenate([p[0] for p in parts])
    a = np.concatenate([p[1] for p in parts])
    order = np.argsort(f)
    out: list[list[float]] = []
    for fk, ak in zip(f[order], a[order]):
        if out and fk - out[-1][0] < 2.0:
            out[-1][1] += ak
        else:
            out.append([fk, ak])
    return np.array(out).T


def test_predict_walks_the_trees():
    # 一棵樹：第 0 個線索 <= 0 時 -2，否則看第 1 個線索 <= 5 時 +1、不然 +3；基準 0.5
    z = {
        "roots": np.array([0]),
        "feature": np.array([0, 0, 1, 0, 0]),
        "threshold": np.array([0.0, 0, 5.0, 0, 0]),
        "left": np.array([1, 0, 3, 0, 0]),
        "right": np.array([2, 0, 4, 0, 0]),
        "leaf": np.array([False, True, False, True, True]),
        "value": np.array([0, -2.0, 0, 1.0, 3.0]),
        "baseline": np.array(0.5),
    }
    score = np.array([-1.5, 1.5, 3.5])
    assert np.allclose(predict(np.array([[-1.0, 9.0], [1.0, 5.0], [1.0, 6.0]]), z), 1 / (1 + np.exp(-score)))


def test_saved_model_matches_the_features():
    assert tuple(_model()["features"]) == FEATURES
    f, a = mix(series(60), series(64))
    assert all(len(v) == len(FEATURES) for v in candidates(f, a, 440.0).values())


def test_quiet_note_is_kept():
    f, a = mix(series(48), series(55), series(64, level=0.12))  # E4 比另外兩個音小聲約 18 dB
    assert 64 not in {n.midi for n in find_notes(f, a)}
    assert {n.midi for n in verified_notes(f, a, a4=440.0)} == {48, 55, 64}


def test_partials_are_shared_not_duplicated():
    f, a = mix(series(48), series(55))
    notes = share_partials(f, a, [48, 55], 440.0)
    total = np.zeros(len(f))
    for n in notes:
        total[n.partials] += n.share**2
    assert np.all(total <= 1.0 + 1e-9)
    both = int(np.argmin(np.abs(f - 3 * 130.81)))  # C3 的第 3 泛音 = G3 的第 2 泛音
    shares = [float(n.share[list(n.partials).index(both)]) for n in notes]
    assert 0.4 < shares[0] < shares[1]  # 一樣大聲的兩個音：第 3 泛音比第 2 泛音小，但都不該被對方整個拿走


@pytest.mark.parametrize("slope", [2.0, 2.5, 3.0])
def test_a_mellow_chord_is_not_given_to_the_bass(slope):
    """和弦音的泛音衰減得快，又剛好落在低音的第 3–6 泛音：單獨聽時不該變小聲，更不該沒聲音。"""
    bass = series(38, 17, 0.3)
    chord = {m: (series(m, 6)[0], 0.3 / np.arange(1, 7) ** slope) for m in (57, 62, 66, 69)}
    f, a = mix(bass, *chord.values())
    for n in share_partials(f, a, [38, *chord], 440.0):
        true = 0.5 * np.sum((bass if n.midi == 38 else chord[n.midi])[1] ** 2)
        assert abs(10 * np.log10(n.strength / true)) < 4.0, n.name


def test_empty_input():
    assert verified_notes(np.zeros(0), np.zeros(0)) == []


def test_time_tells_a_held_note_from_a_new_harmonic():
    fs, t0 = 44100, 1.5
    t = np.arange(int(2.5 * fs)) / fs
    on = (t >= 1.2) * (1.0 - np.exp(-np.maximum(t - 1.2, 0.0) / 0.005))
    rng = np.random.default_rng(0)
    f0 = 440.0 * 2.0 ** ((38 - 69) / 12.0)  # D2
    part = {h: 0.1 * np.cos(2 * np.pi * h * f0 * t + rng.uniform(0, 6.28)) for h in range(1, 11)}
    noise = 1e-4 * rng.standard_normal(len(t))
    bright = on * sum(part.values()) + noise  # 一個很亮的 D2 在 1.2 秒開始
    held = on * sum(v for h, v in part.items() if h not in (3, 6, 9)) + part[3] + part[6] + part[9] + noise  # A3 從頭就在
    i = FEATURES.index("independent_db")
    f, a = np.arange(1, 11) * f0, np.full(10, 0.1)  # 暫停那一刻兩者的頻譜相同
    assert candidates(f, a, 440.0, Past(held, fs, t0))[57][i] > 25.0
    assert candidates(f, a, 440.0, Past(bright, fs, t0))[57][i] < 6.0
    assert 57 in {n.midi for n in verified_notes(f, a, 440.0, Past(held, fs, t0))}
