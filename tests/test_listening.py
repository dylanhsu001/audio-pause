import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_listening as A  # noqa: E402
import make_listening_test as M  # noqa: E402


def test_loudness_filter_matches_the_standard():
    """48 kHz 時，K 加權的頻率響應要和 BS.1770 表列的係數一樣：1 kHz 約 +0.7 dB，高頻約 +4 dB，20 Hz 被切掉。"""
    fs, t = 48000, np.arange(48000 * 2) / 48000

    def gain(f):
        return M.loudness(np.sin(2 * np.pi * f * t), fs) - (-0.691 + 10 * np.log10(0.5))

    assert gain(1000.0) == pytest.approx(0.7, abs=0.15)
    assert gain(10000.0) == pytest.approx(4.0, abs=0.15)
    assert gain(100.0) == pytest.approx(-1.1, abs=0.3)
    assert gain(20.0) < -10.0


def test_loudness_follows_level():
    y = np.random.default_rng(0).standard_normal(44100)
    assert M.loudness(2.0 * y, 44100) - M.loudness(y, 44100) == pytest.approx(6.02, abs=0.01)


def test_clips_are_brought_to_the_same_level_before_the_pause():
    rng = np.random.default_rng(0)
    x = 0.01 * rng.standard_normal(M.FS * 3)
    y = M.leveled(x, 2.0, 1.5)
    assert M.loudness(y[int(0.5 * M.FS) : 2 * M.FS], M.FS) == pytest.approx(M.LEVEL, abs=0.01)


def test_ordinary_pause_goes_silent_at_the_pause_point():
    fs = 8000
    x = np.ones(fs * 5)
    y = M.stopped(x, fs, 3.0, lead=2.0, hold=1.0)
    assert len(y) == 3 * fs and np.all(y[2 * fs :] == 0.0) and y[fs] == 1.0 and y[2 * fs - 1] == pytest.approx(0.0, abs=1e-9)


def test_frozen_matches_the_requested_loudness():
    fs = 44100
    t = np.arange(fs * 3) / fs
    x = 0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.01 * np.random.default_rng(0).standard_normal(len(t))
    y = M.frozen("sine_noise", x, fs, 2.0, lead=1.0, hold=2.0, target=-30.0)
    assert len(y) == pytest.approx(3 * fs, abs=fs // 20)
    assert M.loudness(y[int(1.2 * fs) : int(2.7 * fs)], fs) == pytest.approx(-30.0, abs=0.5)


def test_probe_tone_has_the_right_pitch():
    fs = 44100
    y = M.probe_tone(69, fs, 0.1)
    gap = int(M.GAP_S * fs)
    assert not np.any(y[:gap])
    spec = np.abs(np.fft.rfft(y[gap:] * np.hanning(len(y) - gap), 1 << 17))
    assert np.argmax(spec) * fs / (1 << 17) == pytest.approx(440.0, abs=1.0)


def test_codes_do_not_reveal_the_condition():
    a, b = M.code("probe", "x", "stop"), M.code("probe", "x", "freeze")
    assert a != b and len(a) == 6 and "stop" not in a


def encode(result: dict) -> str:
    return "AUDIOPAUSE:" + base64.b64encode(json.dumps(result).encode()).decode()


def fake_study(tmp_path, n_people=6, n_items=8):
    methods = ["random_phase", "phase_vocoder", "sine_noise", "comfort", "sines_only"]
    key = {"quality": {f"q{m}": {"clip": "c", "method": m} for m in methods}, "probe": {}}
    for i in range(n_items):
        for cond in ("stop", "freeze"):
            key["probe"][f"p{i}{cond}"] = {"kind": "guitar", "item": f"i{i}", "condition": cond, "present": i % 2 == 0}
    for p in range(n_people):
        form_a = p % 2 == 0
        probe = []
        for i in range(n_items):
            cond = "stop" if (i // 2 % 2 == 0) == form_a else "freeze"
            truth = int(i % 2 == 0)
            wrong = cond == "stop" and i % 2 == 0  # 一般暫停時每人錯一半（答案是「有」的題目），凍結時全對
            probe.append({"sid": f"p{i}{cond}", "ans": 1 - truth if wrong else truth, "plays": 1, "ms": 900})
        quality = {"c": {f"q{m}": {"like": 2 + (m == "sine_noise") * 2 + (p % 2 and m == "comfort"), "comfort": 3, "plays": 1, "heard": True} for m in methods}}
        r = {"v": 1, "form": "A" if form_a else "B", "pid": f"{p:08x}", "who": {"name": f"n{p}", "music": "none"}, "finished": "2026-12-20", "quality": quality, "probe": probe}
        (tmp_path / f"{p}.txt").write_text("謝謝！結果在這：\n" + encode(r) + "\n", encoding="utf-8")
    return key


def test_results_are_read_and_duplicates_dropped(tmp_path):
    fake_study(tmp_path)
    (tmp_path / "again.txt").write_text((tmp_path / "0.txt").read_text(encoding="utf-8") + " AUDIOPAUSE:broken=", encoding="utf-8")
    assert len(A.read_results(tmp_path)) == 6


def test_a_second_form_by_the_same_person_is_set_aside():
    run = lambda name, form, started, ua="Chrome": {"pid": form + started, "form": form, "who": {"name": name}, "started": started, "ua": ua}
    people = [run("L", "B", "2026-12-20T15:31"), run("L", "A", "2026-12-20T15:13"), run("M", "B", "2026-12-20T16:00"), run("", "A", "1"), run("", "B", "2")]
    kept, dropped = A.first_runs(people)
    assert [(r["who"]["name"], r["form"]) for r in dropped] == [("L", "B")]
    assert sorted((r["who"]["name"], r["form"]) for r in kept) == [("", "A"), ("", "B"), ("L", "A"), ("M", "B")]
    assert len(A.first_runs([run("L", "A", "1"), run("L", "B", "2", ua="Firefox")])[0]) == 2  # 同名但不同電腦，當成兩個人


def test_probe_and_quality_tables(tmp_path):
    key = fake_study(tmp_path)
    people = A.read_results(tmp_path)
    t = A.probe_table(people, key)
    assert np.allclose(t["freeze"]["acc"], 1.0) and np.allclose(t["stop"]["acc"], 0.5)
    assert t["freeze"]["hits"] == t["freeze"]["signal"] and t["freeze"]["fa"] == 0
    stop, freeze = A.by_item(people, key)
    assert len(stop) == 8 and np.all(freeze == 1.0) and stop.mean() == 0.5
    assert t["stop"]["hits"] == 0 and t["stop"]["fa"] == 0
    q = A.quality_table(people, key)
    assert np.mean(q["like"]["sine_noise"]) == 4.0 and np.mean(q["like"]["random_phase"]) == 2.0
    text = A.report(people, key)
    assert "6 listeners" in text and "A x3" in text and "B x3" in text


def test_dprime_and_small_samples():
    assert A.dprime(10, 10, 0, 10) > 3.0 and A.dprime(5, 10, 5, 10) == pytest.approx(0.0)
    assert np.isnan(A.wilcoxon([1, 2], [0, 1])) and np.isnan(A.mean_ci([3.0])[1])
