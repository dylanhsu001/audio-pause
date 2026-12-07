"""印出 S+N 分析結果：找到幾個正弦、正弦與雜訊各占多少能量、最強的幾個 partial。

用法：python scripts/inspect_state.py data/clips/vocal.wav --t0 2.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_pause.freeze import analyze  # noqa: E402
from audio_pause.transient import onset_times, steady_point  # noqa: E402

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(f: float) -> str:
    midi = 69 + 12 * np.log2(f / 440.0)
    m = int(round(midi))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}{(midi - m) * 100:+.0f}c"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("wav", type=Path)
    p.add_argument("--t0", type=float, required=True)
    p.add_argument("--n-fft", type=int, default=4096)
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args()

    x, fs = sf.read(args.wav, always_2d=True)
    x = x.mean(axis=1)
    s = analyze(x, fs, args.t0, n_fft=args.n_fft)
    n0 = int(round(args.t0 * fs))
    total = float(np.mean(x[max(0, n0 - args.n_fft) : n0] ** 2))
    sine = 0.5 * float(np.sum(s.sine_amps**2))
    noise = float(np.sum(s.noise_env[1:-1] ** 2) / (len(s.noise_env) - 1))  # 包絡平方對頻率的平均 = 雜訊功率
    db = lambda v: 10 * np.log10(v + 1e-30)  # noqa: E731
    print(f"partials {len(s.sine_freqs)} | pre-pause {db(total):.1f} dB | sines {db(sine):.1f} dB | noise {db(noise):.1f} dB | model-vs-input {db(sine + noise) - db(total):+.1f} dB")
    on = onset_times(x, fs, max(0.0, args.t0 - 2.0), args.t0)
    sp = steady_point(x, fs, args.t0, args.n_fft, args.n_fft // 4, 6, min_frames=2)
    print("onsets in the last 2 s:", ", ".join(f"{t:.3f}" for t in on) or "none")
    print(f"transient handling would analyse up to {sp.t:.3f} s with {sp.n_frames} frames (moved={sp.moved}, onset={sp.onset})")
    order = np.argsort(s.sine_amps)[::-1][: args.top]
    print("strongest:", ", ".join(f"{s.sine_freqs[i]:.1f} Hz {note_name(s.sine_freqs[i])} {20 * np.log10(s.sine_amps[i]):.0f} dB" for i in order))


if __name__ == "__main__":
    main()
