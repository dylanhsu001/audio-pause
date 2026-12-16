import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from datasets import Band, Question, harmonic_level, midi_notes, sounding_octave, steady_spans  # noqa: E402


def test_steady_spans_split_when_the_set_of_notes_changes():
    notes = [(0.0, 2.0, 40.02), (0.5, 1.5, 47.1), (1.6, 1.7, 52.0)]
    spans = steady_spans(notes)
    assert spans == [(0.0, 0.5, {40}), (0.5, 1.5, {40, 47}), (1.7, 2.0, {40})]


def test_steady_spans_skip_silence_and_merge_unisons():
    notes = [(0.0, 1.0, 64.1), (0.0, 1.0, 63.9), (2.0, 3.0, 45.0)]  # 兩條弦彈同一個音；中間一秒沒有聲音
    assert steady_spans(notes) == [(0.0, 1.0, {64}), (2.0, 3.0, {45})]


def test_load_keeps_the_pause_point_on_the_same_sample(tmp_path):
    fs = 8000
    x = np.zeros((5 * fs, 2))
    x[3 * fs] = 0.5  # 在 3 秒處放一個脈衝
    sf.write(tmp_path / "a.wav", x, fs)
    for t0 in (3.0, 1.0):  # 1.0 秒：前面不足 2 秒，要從檔頭開始
        y, rate, t = Question("q", (), tmp_path / "a.wav", t0, frozenset()).load()
        assert rate == fs and y.ndim == 1
        assert np.isclose(t, min(t0, 2.0))
    y, _, t = Question("q", (), tmp_path / "a.wav", 3.0, frozenset()).load()
    assert np.argmax(y) == round(t * fs)


def write_midi(path, events):
    """events 是 (時間（秒）, 訊息名稱, 參數)。120 BPM、每拍 480 tick，1 秒就是 960 tick。"""
    mido = pytest.importorskip("mido")
    track, last = mido.MidiTrack(), 0.0
    for t, kind, kw in events:
        track.append(mido.Message(kind, time=round((t - last) * 960), **kw))
        last = t
    mido.MidiFile(tracks=[track], ticks_per_beat=480).save(path)


def test_midi_notes_hold_through_the_pedal(tmp_path):
    write_midi(
        tmp_path / "a.mid",
        [
            (0.0, "note_on", dict(note=60, velocity=80)),
            (1.0, "note_off", dict(note=60)),  # 沒踩踏板：放開就停
            (1.5, "control_change", dict(control=64, value=127)),
            (2.0, "note_on", dict(note=64, velocity=80)),
            (2.5, "note_on", dict(note=64, velocity=0)),  # 力度 0 等於放開，踏板還踩著
            (3.0, "note_on", dict(note=64, velocity=80)),  # 同一個音再彈一次
            (3.5, "note_off", dict(note=64)),
            (4.0, "control_change", dict(control=64, value=0)),
        ],
    )
    assert midi_notes(tmp_path / "a.mid") == [(0.0, 1.0, 60), (2.0, 3.0, 64), (3.0, 4.0, 64)]


def test_harmonic_level_tells_a_sounding_note_from_a_silent_one():
    fs = 16000
    x = 0.5 * np.sin(2 * np.pi * 440.0 * np.arange(int(0.2 * fs)) / fs)
    on, peak = harmonic_level(x, fs, 69)
    off, _ = harmonic_level(x, fs, 73)
    assert on == peak and off < 0.01 * peak


def test_band_resamples_and_keeps_the_pause_point(tmp_path):
    x = np.zeros(16000 * 5)
    x[16000 * 3] = 0.5
    sf.write(tmp_path / "a.wav", x, 16000)
    y, fs, t0 = Band("q", (), tmp_path / "a.wav", 3.0, frozenset()).load()
    assert fs == 44100 and abs(np.argmax(y) - t0 * fs) <= 1


@pytest.mark.parametrize("shift", [-12, 0, 12])
def test_sounding_octave_is_measured_from_the_audio(shift):
    fs = 16000
    notes = [(float(i), i + 0.9, 50 + i) for i in range(6)]
    x = np.zeros(6 * fs)
    for s, e, p in notes:
        k = np.arange(int(s * fs), int(e * fs))
        f0 = 440.0 * 2.0 ** ((p + shift - 69) / 12.0)
        x[k] = sum(0.3 / h * np.sin(2 * np.pi * h * f0 * k / fs) for h in range(1, 6))
    assert sounding_octave(x, fs, notes) == shift


def test_sounding_octave_gives_up_on_unpitched_sound():
    fs = 16000
    x = np.sin(2 * np.pi * 5000.0 * np.arange(6 * fs) / fs)
    assert sounding_octave(x, fs, [(float(i), i + 0.9, 50 + i) for i in range(6)]) is None
