"""用有標準答案的合成和弦評估「凍結後找到的音」。

比較兩種做法：每個正弦直接當成一個音（peaks）、泛音歸組後（grouped）。
指標是音符層級的 precision / recall / F1（四捨五入到最近的 MIDI 音）。

用法：python eval/eval_notes.py [--show-errors]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from chords import FS, test_set  # noqa: E402

from audio_pause.freeze import SineNoiseFreezer  # noqa: E402
from audio_pause.notes import find_notes, note_name, peaks_as_notes  # noqa: E402


def transcribe(x, fs, t0, transient="split"):
    """扒譜用的分析：微擾動關、雜訊關、停在暫態上時正弦仍取 t0。"""
    return SineNoiseFreezer(x, fs, t0, transient=transient, drift_cents=0.0, am_db=0.0, noise_gain=0.0, seed=0).state


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--show-errors", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="覆寫 find_notes 的參數，做消融比較用")
    ap.add_argument("--brief", action="store_true", help="只印一行：各類別的 F1 與整體結果")
    ap.add_argument("--transient", default="split", choices=["split", "back", "off", "ahead"], help="停在暫態上時的分析方式")
    args = ap.parse_args()
    kw = {k: float(v) for k, v in (s.split("=") for s in args.set)}

    counts = {m: defaultdict(lambda: [0, 0, 0, 0, 0]) for m in ("peaks", "grouped")}  # tp, fp, fn, 全對題數, 題數
    errors = []
    for item in test_set():
        s = transcribe(item.x, FS, item.t0, False if args.transient == "off" else args.transient)
        est = {"peaks": set(peaks_as_notes(s.sine_freqs, s.sine_amps)), "grouped": {n.midi for n in find_notes(s.sine_freqs, s.sine_amps, **kw)}}
        truth = set(item.midi)
        for method, got in est.items():
            for key in (item.category, "ALL"):
                c = counts[method][key]
                c[0] += len(got & truth)
                c[1] += len(got - truth)
                c[2] += len(truth - got)
                c[3] += got == truth
                c[4] += 1
        if est["grouped"] != truth:
            names = lambda ms: " ".join(note_name(m) for m in sorted(ms))  # noqa: E731
            errors.append(f"  {item.name:<34} truth [{names(truth)}]  got [{names(est['grouped'])}]")

    cats = [k for k in counts["grouped"] if k != "ALL"] + ["ALL"]
    if args.brief:
        f1 = [prf(*counts["grouped"][k][:3])[2] for k in cats]
        tp, fp, fn, exact, n = counts["grouped"]["ALL"]
        p, r, _ = prf(tp, fp, fn)
        print(f"{' '.join(args.set) or 'default':<52} F1 by category: {' '.join(f'{v:.2f}' for v in f1[:-1])} | ALL P {p:.2f} R {r:.2f} F1 {f1[-1]:.2f} exact {exact / n:.0%}")
        return
    print(f"{'category':<28} {'n':>4} | {'peaks P':>8} {'R':>5} {'F1':>5} {'exact':>6} | {'grouped P':>9} {'R':>5} {'F1':>5} {'exact':>6}")
    for k in cats:
        row = f"{k:<28} {counts['grouped'][k][4]:>4} |"
        for method, width in (("peaks", 8), ("grouped", 9)):
            tp, fp, fn, exact, n = counts[method][k]
            p, r, f = prf(tp, fp, fn)
            row += f" {p:>{width}.2f} {r:>5.2f} {f:>5.2f} {exact / n:>6.0%} |"
        print(row.rstrip(" |"))
    if args.show_errors:
        print(f"\ngrouped: {len(errors)} items not exactly right")
        print("\n".join(errors))


if __name__ == "__main__":
    main()
