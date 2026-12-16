"""泛音歸組的驗收：用直接給定的正弦清單（不經過音訊分析），檢查找到的音。"""

import numpy as np

from audio_pause.notes import estimate_a4, find_notes, midi_of, note_name, peaks_as_notes


def series(midi, amps_fn=lambda h: 1.0 / h, n=10, level=1.0, a4=440.0):
    f0 = a4 * 2.0 ** ((midi - 69) / 12.0)
    h = np.arange(1, n + 1)
    return h * f0, level * amps_fn(h.astype(float))


def mix(*parts):
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def names(notes):
    return [n.name for n in notes]


def test_note_names():
    assert note_name(69) == "A4" and note_name(60) == "C4" and note_name(61) == "C#4"
    assert abs(float(midi_of(440.0)) - 69) < 1e-9


def test_single_note_is_one_note_not_ten():
    f, a = series(57)
    assert names(find_notes(f, a)) == ["A3"]
    assert len(peaks_as_notes(f, a)) > 4  # 對照組會把泛音都當成音


def test_triad_and_shared_partials():
    f, a = mix(series(60), series(64), series(67))
    notes = find_notes(f, a)
    assert names(notes) == ["C4", "E4", "G4"]
    for n in notes:
        assert np.all((n.share >= 0) & (n.share <= 1.0 + 1e-9))
        assert n.harmonics.min() == 1


def test_missing_fundamental():
    f, a = series(45)  # A2，拿掉基音
    assert names(find_notes(f[1:], a[1:])) == ["A2"]


def test_odd_only_timbre_is_not_penalised():
    f, a = series(48, lambda h: (h % 2 == 1) / h, n=15)
    keep = a > 0
    assert names(find_notes(f[keep], a[keep])) == ["C3"]


def test_octave_pair_found_when_even_harmonics_stick_out():
    lo_f, lo_a = series(60, n=12)
    hi_f, hi_a = series(72, n=6)
    a = lo_a.copy()
    a[1::2] += hi_a  # 高八度的泛音疊在低音的偶數階上
    # 這裡只驗機制，用較低的門檻。預設的 12 dB 分不出一樣大聲的八度：在真實錄音上，低門檻多報的比找回的多
    assert names(find_notes(lo_f, a, octave_db=5.0)) == ["C4", "C5"]
    assert names(find_notes(lo_f, lo_a)) == ["C4"]  # 沒有高八度時不會多報


def test_weak_leftovers_do_not_become_notes():
    f, a = mix(series(60), series(64), series(67), (np.array([3000.0, 4111.0]), np.array([0.01, 0.01])))
    assert names(find_notes(f, a)) == ["C4", "E4", "G4"]


def test_tuning_estimate_and_use():
    parts = [series(m, a4=446.0) for m in (57, 60, 64)]  # 整體高 23 cents
    f, a = mix(*parts)
    a4 = estimate_a4(f, a)
    assert abs(1200 * np.log2(a4 / 446.0)) < 3.0
    notes = find_notes(f, a, a4=a4)
    assert names(notes) == ["A3", "C4", "E4"]
    assert max(abs(n.cents) for n in notes) < 5.0


def test_empty_input():
    assert find_notes(np.zeros(0), np.zeros(0)) == []
    assert peaks_as_notes(np.zeros(0), np.zeros(0)) == []
    assert estimate_a4(np.zeros(0), np.zeros(0)) == 440.0
