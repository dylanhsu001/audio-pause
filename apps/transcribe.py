"""扒譜助手：停在 t0，列出這一刻有哪些音，並輸出可以對音的凍結聲音。

輸出到 outputs/：
- <name>_t<t0>_notes.png：正弦頻譜（標出每個音的基音）加鍵盤圖。
- <name>_t<t0>_pitched.wav：原音播到 t0 → 只有正弦（有音高的部分）凍結 → 恢復。
- <name>_t<t0>_note_<音名>.wav：只留某一個音的凍結（每個找到的音一個檔）。
- 加 --register 時另存只留低／中／高音域的版本。

用法：python apps/transcribe.py data/clips/song.mp3 --t0 86.83 --name song
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_pause.freeze import SineNoiseFreezer, band_weight  # noqa: E402
from audio_pause.notes import Note, estimate_a4, find_notes, midi_of, note_name  # noqa: E402
from audio_pause.player import render_pause_demo  # noqa: E402

REGISTERS = {"low": (30.0, 250.0), "mid": (250.0, 1000.0), "high": (1000.0, 8000.0)}
INK, MUTED, ACCENT = "#1f2937", "#9ca3af", "#2563eb"


def pitch_freezer(x, fs, t0, seed=0) -> SineNoiseFreezer:
    """扒譜用的設定：只留正弦、不加微擾動；停在暫態上時分析改取 onset 之後。"""
    return SineNoiseFreezer(x, fs, t0, transient="ahead", drift_cents=0.0, am_db=0.0, noise_gain=0.0, seed=seed)


def render(x, fs, t0, weights, hold, pre, post, seed=0) -> np.ndarray:
    """只留 weights（每個正弦的倍率）指定的成分，輸出「播到 t0 → 凍結 → 恢復」。"""
    f = pitch_freezer(x, fs, t0, seed)
    f.state.sine_amps = f.state.sine_amps * weights
    y, (start, end) = render_pause_demo(x, fs, t0, f, hold_s=hold)
    n0 = int(round(t0 * fs))
    return y[max(0, n0 - int(pre * fs)) : end + (start - n0) + int(post * fs)]


def figure(freqs, amps, notes: list[Note], a4: float, title: str, out: Path) -> None:
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED})  # fmt: skip
    fig, (ax, kb) = plt.subplots(2, 1, figsize=(12, 6.2), height_ratios=[3, 1.3], constrained_layout=True, dpi=150)
    db = 20 * np.log10(amps + 1e-12)
    floor = db.max() - 70
    is_f0 = np.zeros(len(freqs), dtype=bool)
    for n in notes:
        is_f0[n.partials[np.argmin(n.harmonics)]] = True
    ax.vlines(freqs[~is_f0], floor, db[~is_f0], color=MUTED, lw=1.2)
    ax.vlines(freqs[is_f0], floor, db[is_f0], color=ACCENT, lw=2.2)
    ax.plot(freqs[is_f0], db[is_f0], "o", color=ACCENT, ms=7)
    for n in notes:
        k = n.partials[np.argmin(n.harmonics)]
        ax.annotate(n.name, (freqs[k], db[k]), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(40, 8000)
    ax.set_xticks([50, 100, 200, 500, 1000, 2000, 5000], ["50", "100", "200", "500", "1k", "2k", "5k"])
    ax.set_ylim(floor, db.max() + 12)
    ax.set_ylabel("Amplitude (dB)")
    ax.set_xlabel("Frequency (Hz)")
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"{title}   notes: {' '.join(n.name for n in notes) or 'none'}   (A4 = {a4:.1f} Hz)")
    ax.text(0.995, 0.96, "blue: fundamentals   gray: other sinusoids (harmonics)", transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=11)

    # 鍵盤：C2 到 C7，找到的音塗色，顏色深淺是相對強度
    lo, hi = 36, 96
    strength = {n.midi: n.strength for n in notes}
    top = max(strength.values(), default=1.0)
    white = [m for m in range(lo, hi + 1) if m % 12 in (0, 2, 4, 5, 7, 9, 11)]
    pos = {m: i for i, m in enumerate(white)}
    for m in white:
        shade = None if m not in strength else 0.35 + 0.65 * (10 * np.log10(strength[m] / top) + 30) / 30
        kb.add_patch(plt.Rectangle((pos[m], 0), 1, 1, fc="white" if shade is None else ACCENT, ec=MUTED, lw=0.8, alpha=1 if shade is None else float(np.clip(shade, 0.35, 1))))
        if m % 12 == 0:
            kb.text(pos[m] + 0.5, -0.12, note_name(m), ha="center", va="top", fontsize=11)
        if m in strength:
            kb.text(pos[m] + 0.5, 0.12, note_name(m), ha="center", va="bottom", fontsize=9, color="white", fontweight="bold", rotation=90)
    for m in range(lo, hi + 1):
        if m % 12 in (1, 3, 6, 8, 10):
            x0 = pos[m - 1] + 0.68
            on = m in strength
            kb.add_patch(plt.Rectangle((x0, 0.4), 0.64, 0.6, fc=ACCENT if on else INK, ec=INK if not on else "white", lw=1.0, zorder=3))
            if on:
                kb.text(x0 + 0.32, 1.05, note_name(m), ha="center", va="bottom", fontsize=9, color=ACCENT, fontweight="bold")
    kb.set_xlim(0, len(white))
    kb.set_ylim(-0.4, 1.3)
    kb.axis("off")
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("wav", type=Path)
    p.add_argument("--t0", type=float, required=True)
    p.add_argument("--name")
    p.add_argument("--hold", type=float, default=4.0)
    p.add_argument("--pre", type=float, default=3.0)
    p.add_argument("--post", type=float, default=2.0)
    p.add_argument("--register", action="store_true", help="另存低／中／高音域各一個檔")
    p.add_argument("--no-solo", action="store_true", help="不輸出每個音單獨的檔")
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = p.parse_args()

    x, fs = sf.read(args.wav, always_2d=True)
    x = x.mean(axis=1)
    name = f"{args.name or args.wav.stem}_t{args.t0:g}"
    args.out.mkdir(parents=True, exist_ok=True)

    f = pitch_freezer(x, fs, args.t0)
    freqs, amps = f.state.sine_freqs, f.state.sine_amps
    a4 = estimate_a4(freqs, amps)
    notes = find_notes(freqs, amps, a4=a4)
    sp = f.steady
    where = f"analysed up to {f.state.t0:.3f} s" + (f" (onset at {sp.onset:.3f} s)" if sp.onset is not None else "")
    print(f"{len(freqs)} sinusoids, {len(notes)} notes, A4 = {a4:.1f} Hz, {where}")
    top = max((n.strength for n in notes), default=1.0)
    for n in notes:
        print(f"  {n.name:<4} {n.f0:8.1f} Hz {n.cents:+5.0f} c  {10 * np.log10(n.strength / top):+6.1f} dB  {len(n.partials)} partials")

    figure(freqs, amps, notes, a4, f"{args.name or args.wav.stem} @ {args.t0:g} s", args.out / f"{name}_notes.png")
    jobs = {"pitched": np.ones(len(freqs))}
    if not args.no_solo:
        for n in notes:
            w = np.zeros(len(freqs))
            w[n.partials] = n.share
            jobs[f"note_{n.name.replace('#', 's')}"] = w
    if args.register:
        for reg, (lo, hi) in REGISTERS.items():
            jobs[f"register_{reg}"] = band_weight(freqs, lo, hi, 24.0)
    rendered = {k: render(x, fs, args.t0, w, args.hold, args.pre, args.post) for k, w in jobs.items()}
    scale = min(1.0, 1.0 / max(float(np.max(np.abs(y))) for y in rendered.values()))
    for k, y in rendered.items():
        sf.write(args.out / f"{name}_{k}.wav", y * scale, fs, subtype="PCM_16")
    print("wrote:", f"{name}_notes.png,", ", ".join(f"{name}_{k}.wav" for k in rendered))
    _ = midi_of  # 保留匯入供互動使用


if __name__ == "__main__":
    main()
