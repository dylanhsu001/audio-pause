"""輸出「原音播到 t0 → 凍結 → 恢復播放」的 wav。

用法：python scripts/render_examples.py data/clips/vocal.wav --t0 2.5 --method random_phase
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_pause.freeze import FREEZERS  # noqa: E402
from audio_pause.player import render_pause_demo  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("wav", type=Path)
    p.add_argument("--t0", type=float, required=True, help="暫停時間（秒）")
    p.add_argument("--method", choices=[*FREEZERS, "all"], default="all")
    p.add_argument("--hold", type=float, default=5.0, help="凍結幾秒")
    p.add_argument("--fade-ms", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = p.parse_args()

    x, fs = sf.read(args.wav, always_2d=True)
    x = x.mean(axis=1)  # 先只做 mono
    args.out.mkdir(parents=True, exist_ok=True)

    methods = list(FREEZERS) if args.method == "all" else [args.method]
    for name in methods:
        freezer = FREEZERS[name](x, fs, args.t0, seed=args.seed)
        y, _ = render_pause_demo(x, fs, args.t0, freezer, hold_s=args.hold, fade_ms=args.fade_ms)
        peak = float(np.max(np.abs(y)))
        if peak > 1.0:
            print(f"[警告] {name} 峰值 {peak:.2f} 超過 1，整段縮小以免破音")
            y = y / peak
        out = args.out / f"{args.wav.stem}_t{args.t0:g}_{name}.wav"
        sf.write(out, y, fs, subtype="PCM_16")
        print(out)


if __name__ == "__main__":
    main()
