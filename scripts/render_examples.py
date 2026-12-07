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
    p.add_argument("--name", help="輸出檔名的開頭，預設用輸入檔名")
    p.add_argument("--pre", type=float, help="只保留暫停前幾秒（素材是整首歌時用）")
    p.add_argument("--post", type=float, help="只保留恢復後幾秒")
    p.add_argument(
        "--transient",
        choices=["back", "off", "split"],
        default="back",
        help="暫態處理。back（預設）：分析避開 onset；off：不處理（檔名加 _raw）；"
        "split：只輸出 S+N，正弦取 t0、雜訊取 onset 之前（加 _split）",
    )
    p.add_argument("--focus", type=float, nargs=2, metavar=("LO", "HI"), help="另存一個 S+N 版本，只留這個頻段（Hz），檔名加 _focus")
    p.add_argument("--drift-cents", type=float, help="另存一個 S+N 版本，整體音高漂移改成這個值（cents；預設版本是 2）")
    p.add_argument("--am-db", type=float, help="另存的 S+N 版本的振幅起伏（dB；預設版本是 1）。兩個都給 0 就是完全靜止")
    args = p.parse_args()

    x, fs = sf.read(args.wav, always_2d=True)
    x = x.mean(axis=1)  # 先只做 mono
    args.out.mkdir(parents=True, exist_ok=True)
    n0 = int(round(args.t0 * fs))

    methods = list(FREEZERS) if args.method == "all" else [args.method]
    common = {"back": {}, "off": {"transient": False}, "split": {"transient": "split"}}[args.transient]
    suffix = {"back": "", "off": "_raw", "split": "_split"}[args.transient]
    if args.transient == "split":  # 只有 S+N 能分開處理正弦和雜訊
        methods = [m for m in methods if m == "sine_noise"]
    jobs = [(name + suffix, FREEZERS[name], dict(common)) for name in methods]
    if args.focus and "sine_noise" in methods:
        jobs.append((f"sine_noise_focus{suffix}", FREEZERS["sine_noise"], {"focus_hz": tuple(args.focus), **common}))
    if (args.drift_cents is not None or args.am_db is not None) and "sine_noise" in methods:
        drift, am = args.drift_cents or 0.0, args.am_db or 0.0
        tag = f"sine_noise_d{drift:g}_a{am:g}{suffix}"
        jobs.append((tag, FREEZERS["sine_noise"], {"drift_cents": drift, "am_db": am, **common}))
    results = {}
    for name, cls, kwargs in jobs:
        freezer = cls(x, fs, args.t0, seed=args.seed, **kwargs)
        y, (start, end) = render_pause_demo(x, fs, args.t0, freezer, hold_s=args.hold, fade_ms=args.fade_ms)
        ref = x[max(0, n0 - 4096) : n0]
        diff_db = 10 * np.log10((np.mean(y[start:end] ** 2) + 1e-20) / (np.mean(ref**2) + 1e-20))
        lo = 0 if args.pre is None else max(0, n0 - int(args.pre * fs))
        hi = len(y) if args.post is None else min(len(y), end + (start - n0) + int(args.post * fs))
        results[name] = (y[lo:hi], diff_db)

    # 各方法用同一個倍率，並排比較時音量才一致
    peak = max(float(np.max(np.abs(y))) for y, _ in results.values())
    scale = 1.0 / peak if peak > 1.0 else 1.0
    if scale < 1.0:
        print(f"[warn] peak {peak:.2f} > 1, all methods scaled by {20 * np.log10(scale):+.1f} dB")
    for name, (y, diff_db) in results.items():
        out = args.out / f"{args.name or args.wav.stem}_t{args.t0:g}_{name}.wav"
        sf.write(out, y * scale, fs, subtype="PCM_16")
        print(f"{out.name} | {len(y) / fs:.1f}s | freeze level vs pre-pause {diff_db:+.1f} dB")


if __name__ == "__main__":
    main()
