import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from datasets import Question, steady_spans  # noqa: E402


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
