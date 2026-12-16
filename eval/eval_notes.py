"""用有標準答案的和弦評估「凍結後找到的音」：合成的，或有標註的錄音（見 datasets.py）。

比較三種做法：每個正弦直接當成一個音（peaks）、泛音歸組加能量停止條件（grouped）、
候選加驗證（verified，扒譜實際用的）。verified 的模型是用 dev 訓練的，所以它在 dev 上的分數偏高，
要看 eval/train_verifier.py 印的交叉驗證分數，或保留組 test。
指標是音符層級的 precision / recall / F1（四捨五入到最近的 MIDI 音）。
pc F1 只看音名、不分八度，用來分辨「完全找錯」和「八度錯」。

用法：python eval/eval_notes.py [--data guitar|piano|mix|band] [--when attack] [--show-errors]
錄音預設只跑 dev 組。--split test 是保留組，參數定案後才跑，不要看著它調參數。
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
from datasets import DATASETS  # noqa: E402

from audio_pause.freeze import SineNoiseFreezer  # noqa: E402
from audio_pause.notes import estimate_a4, find_notes, note_name, peaks_as_notes  # noqa: E402
from audio_pause.pitch import pitch_freezer  # noqa: E402
from audio_pause.verify import Past, verified_notes  # noqa: E402


def transcribe(x, fs, t0, transient="app"):
    """"app" 是扒譜實際用的分析（含低頻長窗）；其他選項只用 4096 點窗，比較暫態處理時用。"""
    if transient == "app":
        return pitch_freezer(x, fs, t0).state
    return SineNoiseFreezer(x, fs, t0, transient=transient, drift_cents=0.0, am_db=0.0, noise_gain=0.0, seed=0).state


METHODS = ("peaks", "grouped", "verified")


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def questions(data: str, split: str, when: str):
    """逐題產生 (名稱, 類別們, 訊號, 取樣率, 暫停點, 標準答案, 找到也不算錯的音, 每個音的樂器和音量)。"""
    if data == "synth":
        for item in test_set():
            yield item.name, (item.category,), item.x, FS, item.t0, set(item.midi), set(), ()
        return
    for q in DATASETS[data](split, when):
        yield q.name, q.groups, *q.load(), set(q.midi), set(q.optional), q.detail


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--show-errors", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="覆寫 find_notes 的參數，做消融比較用")
    ap.add_argument("--brief", action="store_true", help="只印一行：grouped 各類別的 F1 與整體結果（調 find_notes 用）")
    ap.add_argument("--transient", default="app", choices=["app", "ahead", "back", "split", "off"], help="app 是扒譜實際用的分析；其他是只用短窗時停在暫態上的處理方式")
    ap.add_argument("--data", default="synth", choices=["synth", *DATASETS], help="synth 是合成和弦")
    ap.add_argument("--split", default="dev", choices=["dev", "test"], help="只對錄音有效；test 是保留組")
    ap.add_argument("--when", default="steady", choices=["steady", "attack", "anywhere"], help="只對錄音有效：暫停在和弦穩定時、剛彈下去 0.05 秒，或隨機時間（只有 band）")
    args = ap.parse_args()
    kw = {k: float(v) for k, v in (s.split("=") for s in args.set)}

    # 每類累計：tp, fp, fn, 全對題數, 題數, 以及不分八度的 tp, fp, fn
    counts = {m: defaultdict(lambda: [0] * 8) for m in METHODS}
    found = defaultdict(list)  # 完整編曲：各樂器、各音量的音有沒有找到
    errors = []
    for name, groups, x, fs, t0, truth, optional, detail in questions(args.data, args.split, args.when):
        s = transcribe(x, fs, t0, False if args.transient == "off" else args.transient)
        a4 = 440.0 if args.data == "synth" else estimate_a4(s.sine_freqs, s.sine_amps)  # 和 apps/transcribe.py 一樣先估調音
        est = {"peaks": set(peaks_as_notes(s.sine_freqs, s.sine_amps)), "grouped": {n.midi for n in find_notes(s.sine_freqs, s.sine_amps, **{"a4": a4, **kw})}}
        est["verified"] = {n.midi for n in verified_notes(s.sine_freqs, s.sine_amps, a4=a4, past=Past(x, fs, t0))}
        truth_pc = {m % 12 for m in truth}
        for method, got in est.items():
            got = got - optional
            got_pc = {m % 12 for m in got}
            row = [len(got & truth), len(got - truth), len(truth - got), got == truth, 1]
            row += [len(got_pc & truth_pc), len(got_pc - truth_pc), len(truth_pc - got_pc)]
            for key in (*groups, "ALL"):
                counts[method][key] = [a + b for a, b in zip(counts[method][key], row)]
        for m, inst, db in detail:
            found[inst].append(m in est["verified"])
            found[f"{int(-db // 10) * -10} to {int(-db // 10) * -10 - 10} dB"].append(m in est["verified"])
        if est["verified"] - optional != truth:
            names = lambda ms: " ".join(note_name(m) for m in sorted(ms))  # noqa: E731
            errors.append(f"  {name:<34} truth [{names(truth)}]  got [{names(est['verified'])}]")

    cats = [k for k in counts["grouped"] if k != "ALL"]
    if args.data != "synth":
        cats.sort()
    cats.append("ALL")
    if args.brief:
        f1 = [prf(*counts["grouped"][k][:3])[2] for k in cats]
        tp, fp, fn, exact, n = counts["grouped"]["ALL"][:5]
        p, r, _ = prf(tp, fp, fn)
        print(f"{' '.join(args.set) or 'default':<52} F1 by category: {' '.join(f'{v:.2f}' for v in f1[:-1])} | ALL P {p:.2f} R {r:.2f} F1 {f1[-1]:.2f} exact {exact / n:.0%}")
        return
    print(f"{'category':<28} {'n':>4} | {'peaks P':>8} {'R':>5} {'F1':>5} {'exact':>6} | {'grouped P':>9} {'R':>5} {'F1':>5} {'exact':>6} | {'verified P':>10} {'R':>5} {'F1':>5} {'exact':>6} | pc F1")
    for k in cats:
        row = f"{k:<28} {counts['grouped'][k][4]:>4} |"
        for method, width in (("peaks", 8), ("grouped", 9), ("verified", 10)):
            tp, fp, fn, exact, n = counts[method][k][:5]
            p, r, f = prf(tp, fp, fn)
            row += f" {p:>{width}.2f} {r:>5.2f} {f:>5.2f} {exact / n:>6.0%} |"
        print(row + f" {prf(*counts['verified'][k][5:])[2]:.2f}")
    if found:
        print("\nverified recall by instrument and by level below the strongest partial:")
        for k, hits in sorted(found.items(), key=lambda kv: (kv[0].endswith("dB"), -int(kv[0].split()[0]) if kv[0].endswith("dB") else -len(kv[1]))):
            print(f"  {k:<24} {sum(hits):>4} / {len(hits):<4} {sum(hits) / len(hits):.0%}")
    if args.show_errors:
        print(f"\nverified: {len(errors)} items not exactly right")
        print("\n".join(errors))


if __name__ == "__main__":
    main()
