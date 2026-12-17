"""評估「單獨聽一個音」：共用的泛音分得對不對，每個音單獨的檔是不是該有的音量。

題目用 BabySlakh 各分軌裡單獨響的音和 PIANO-AUG 的單音疊出來：一個低音，加上 2–5 個落在它泛音附近的較高的音，來自不同樂器、
不同時間進來、音量隨機。因為是自己疊的，所以每個音真正的樣子都知道。音名直接給標準答案，只評估怎麼分。
分組和 datasets.py 一樣（歌分偶數、奇數號，鋼琴分偶數、奇數音）。

印出的數字（每個音各算一次）：
- level error：單獨的音量和真正的差幾 dB（取絕對值的中位數，以及差超過 6 dB、12 dB 的比例），分最低的音和其他音。
- spectrum error：各泛音的振幅誤差能量除以真正的能量（dB，越低越好；0 dB 等於完全沒輸出）。

用法：python eval/eval_solo.py [--split test]
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from datasets import DATA, midi_notes, piano, stem_octaves  # noqa: E402

from audio_pause.notes import estimate_a4  # noqa: E402
from audio_pause.pitch import pitch_freezer  # noqa: E402
from audio_pause.sinusoidal import bh_window  # noqa: E402
from audio_pause.verify import Past, share_partials  # noqa: E402

FS = 44100
T0 = 1.5  # 題目長 2.5 秒，暫停在 1.5 秒


def lone_notes(split: str, per_stem: int = 25) -> list[tuple[str, int, np.ndarray]]:
    """(樂器, 實際的 MIDI 音, 從起音開始的 44.1 kHz 聲音)。只取前後都沒有別的音、夠長、夠大聲的。存成快取。"""
    import yaml

    root = DATA / "babyslakh"
    cache = root / f"lone_notes_{split}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    parity, octaves, out = {"dev": 0, "test": 1}[split], stem_octaves(root), []
    for track in sorted(root.glob("babyslakh_16k/Track*")):
        if int(track.name[5:]) % 2 != parity:
            continue
        for k, stem in yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))["stems"].items():
            shift = octaves.get(f"{track.name}/{k}")
            if shift is None:
                continue
            x, fs = sf.read(track / "stems" / f"{k}.wav")
            ref = np.sqrt(np.mean(x**2))
            notes = midi_notes(track / "MIDI" / f"{k}.mid")
            rng, got = np.random.default_rng(0), 0
            for i in rng.permutation(len(notes)):
                s, e, p = notes[i]
                e = min(e, s + 1.4)
                if e - s < 0.7 or any(a < e and b > s - 0.15 for j, (a, b, _) in enumerate(notes) if j != i):
                    continue
                y = x[int(s * fs) : int(e * fs)]
                if len(y) < 0.7 * fs or np.sqrt(np.mean(y[int(0.4 * fs) : int(0.7 * fs)] ** 2)) < 0.1 * ref:
                    continue
                y = resample_poly(y, 441, 160)
                fade = int(0.02 * FS)
                y[-fade:] *= np.linspace(1.0, 0.0, fade)
                out.append((stem["inst_class"], p + shift, y.astype(np.float32)))
                got += 1
                if got == per_stem:
                    break
    for q in piano(split):
        if len(q.midi) == 1:
            y, fs = sf.read(q.path, start=int((q.t0 - 0.5) * FS), stop=int((q.t0 + 0.48) * FS), always_2d=True)
            assert fs == FS
            y = y.mean(axis=1)
            y[-int(0.02 * FS) :] *= np.linspace(1.0, 0.0, int(0.02 * FS))
            out.append(("PIANO-AUG", min(q.midi), y.astype(np.float32)))
    cache.write_bytes(pickle.dumps(out))
    return out


def questions(split: str, n: int):
    """逐題產生 (混合的訊號, {MIDI 音: 只有這個音的訊號})。"""
    lib = lone_notes(split)
    rng = np.random.default_rng({"dev": 1, "test": 2}[split])
    lows = [v for v in lib if 33 <= v[1] <= 50]
    while n:
        low = lows[rng.integers(len(lows))]
        # 低音的第 2–10 泛音附近的音
        near = {low[1] + d for d in (12, 19, 24, 28, 31, 34, 36, 38, 40)}
        pool = [v for v in lib if v[1] in near and v[1] <= 88]
        chosen, want = {low[1]: low}, 1 + int(rng.integers(2, 6))
        for i in rng.permutation(len(pool)):
            chosen.setdefault(pool[i][1], pool[i])
            if len(chosen) == want:
                break
        if len(chosen) < 3:
            continue
        parts = {}
        for m, (_, _, y) in chosen.items():
            lead = rng.uniform(0.2, len(y) / FS - 0.4)  # 暫停前多久進來；暫停後至少還響 0.4 秒
            on = int((T0 - lead) * FS)
            z = np.zeros(int(2.5 * FS))
            z[on : on + len(y)] = y[: len(z) - on]
            now = np.sqrt(np.mean(z[int((T0 - 0.1) * FS) : int((T0 + 0.1) * FS)] ** 2))
            parts[m] = z / now * 0.05 * 10.0 ** (rng.uniform(-12.0, 0.0) / 20.0)
        n -= 1
        yield sum(parts.values()), parts


def true_amps(y: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """只有一個音的訊號，在 freqs 這些頻率的振幅（暫停點前後共 0.3 秒）。"""
    seg = y[int((T0 - 0.2) * FS) : int((T0 + 0.1) * FS)]
    w = bh_window(len(seg))
    n = np.arange(len(seg))
    return 2.0 * np.abs(np.exp(-2j * np.pi * np.outer(freqs, n) / FS) @ (seg * w)) / w.sum()


def prepare(split: str, n: int) -> list[dict]:
    rows = []
    for x, parts in questions(split, n):
        s = pitch_freezer(x, FS, T0).state
        f, a = s.sine_freqs, s.sine_amps
        rows.append({"f": f, "a": a, "a4": estimate_a4(f, a), "past": Past(x, FS, T0), "truth": {m: true_amps(y, f) for m, y in parts.items()}})
    return rows


def score(rows: list[dict], share) -> str:
    level, spec = {"low": [], "high": []}, {"low": [], "high": []}
    for r in rows:
        midis = sorted(r["truth"])
        for n in share(r["f"], r["a"], midis, r["a4"], r["past"]):
            true = r["truth"][n.midi]
            est = np.zeros(len(r["f"]))
            est[n.partials] = r["a"][n.partials] * n.share
            which = "low" if n.midi == midis[0] else "high"
            level[which].append(10.0 * np.log10((np.sum(est**2) + 1e-12) / np.sum(true**2)))
            spec[which].append(10.0 * np.log10(np.sum((est - true) ** 2) / np.sum(true**2) + 1e-6))
    out = []
    for k in ("low", "high"):
        v = np.array(level[k])
        out.append(f"{k}: level |err| {np.median(np.abs(v)):4.1f} dB, bias {np.median(v):+5.1f}, >6 dB {np.mean(np.abs(v) > 6):4.0%}, >12 dB {np.mean(np.abs(v) > 12):4.0%}, spectrum {np.median(spec[k]):+5.1f} dB")
    return " | ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("-n", type=int, default=200)
    args = ap.parse_args()
    rows = prepare(args.split, args.n)
    print(f"{len(rows)} chords, {sum(len(r['truth']) for r in rows)} notes")
    print(score(rows, lambda f, a, m, a4, past: share_partials(f, a, m, a4)))


if __name__ == "__main__":
    main()
