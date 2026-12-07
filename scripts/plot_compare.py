"""比較圖：原音 / A / B / S+N 的頻譜圖並排，以及凍結段的長窗頻譜。

輸出兩張圖到 outputs/：
- <name>_spectrograms.png：四列頻譜圖（原音不暫停繼續播、三種方法），時間 0 是暫停點。
- <name>_longspectrum.png：凍結段用 32768 點長窗算的平均頻譜，左欄全貌、右欄放大最強的 partial 附近。
  A 的音調會變寬、B 的雜訊會變成離散的線、S+N 是細線加平滑的雜訊底。

用法：python scripts/plot_compare.py data/clips/vocal.wav --t0 2.5 --name vocal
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
from scipy.signal import stft, welch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_pause.freeze import FREEZERS  # noqa: E402
from audio_pause.player import render_pause_demo  # noqa: E402

LABELS = {
    "random_phase": "A: random-phase freeze",
    "phase_vocoder": "B: phase-vocoder freeze (phase-locked)",
    "sine_noise": "Proposed: sines + noise freeze",
}
INK = "#1f2937"
MUTED = "#6b7280"
LONG = 32768

plt.rcParams.update(
    {
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 13,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def spectrogram_figure(rows, fs, pre, hold, post, out: Path) -> None:
    """rows: [(標題, 訊號)]，訊號的第一個樣本在暫停前 pre 秒。"""
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, 2.6 * len(rows)), sharex=True, sharey=True, constrained_layout=True)
    specs = []
    for _, y in rows:
        f, t, Z = stft(y, fs, window="hann", nperseg=4096, noverlap=4096 - 512)
        specs.append((f, t - pre, 20 * np.log10(np.abs(Z) + 1e-9)))
    top = max(S.max() for _, _, S in specs)
    for ax, (title, _), (f, t, S) in zip(axes, rows, specs):
        keep = f >= 40
        mesh = ax.pcolormesh(t, f[keep], S[keep], vmin=top - 80, vmax=top, cmap="magma", shading="auto", rasterized=True)
        ax.set_yscale("log")
        ax.set_ylim(50, 16000)
        ax.set_yticks([100, 1000, 10000], ["100", "1k", "10k"])
        ax.set_title(title)
        ax.set_ylabel("Hz")
        if title != rows[0][0]:
            for x0 in (0.0, hold):
                ax.axvline(x0, color="white", lw=1.2, ls="--")
    axes[1].text(0.05, 12000, "pause", color="white", va="top")
    axes[1].text(hold + 0.05, 12000, "resume", color="white", va="top")
    axes[-1].set_xlabel("Time relative to pause (s)")
    axes[-1].set_xlim(-pre, hold + post)
    fig.colorbar(mesh, ax=axes, label="dB", pad=0.01, aspect=40)
    fig.savefig(out)
    plt.close(fig)


def long_spectrum_figure(rows, fs, f_zoom, sine_freqs, out: Path) -> None:
    """rows: [(標題, 訊號)]，每段各算一條 32768 點長窗的平均頻譜。"""
    fig, axes = plt.subplots(len(rows), 2, figsize=(12, 2.4 * len(rows)), sharex="col", sharey=True, constrained_layout=True, width_ratios=[3, 2])
    curves = []
    for _, y in rows:
        f, p = welch(y, fs, window="hann", nperseg=min(LONG, len(y)), scaling="spectrum")
        curves.append((f, 10 * np.log10(p + 1e-20)))
    top = max(c.max() for _, c in curves)
    lo, hi = f_zoom
    for (ax_all, ax_zoom), (title, _), (f, c) in zip(axes, rows, curves):
        ax_all.plot(f, c, color=INK, lw=0.6)
        ax_all.set_xscale("log")
        ax_all.set_xlim(50, 16000)
        ax_all.set_xticks([100, 1000, 10000], ["100", "1k", "10k"])
        ax_all.axvspan(lo, hi, color="#93c5fd", alpha=0.35, lw=0)
        ax_all.set_title(title)
        ax_all.set_ylabel("dB")
        for fk in sine_freqs[(sine_freqs > lo) & (sine_freqs < hi)]:
            ax_zoom.axvline(fk, color="#93c5fd", lw=1.0, zorder=0)
        ax_zoom.plot(f, c, color=INK, lw=0.9)
        ax_zoom.set_xlim(lo, hi)
        for ax in (ax_all, ax_zoom):
            ax.set_ylim(top - 95, top + 5)
            ax.grid(axis="y", color="#e5e7eb", lw=0.8)
            ax.set_axisbelow(True)
    axes[0, 1].set_title(f"Zoom: {lo:.0f}-{hi:.0f} Hz (blue lines: detected sines)", fontweight="normal", fontsize=12)
    axes[-1, 0].set_xlabel("Frequency (Hz)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("wav", type=Path)
    p.add_argument("--t0", type=float, required=True)
    p.add_argument("--name")
    p.add_argument("--hold", type=float, default=5.0)
    p.add_argument("--pre", type=float, default=1.5)
    p.add_argument("--post", type=float, default=1.5)
    p.add_argument("--zoom", type=float, nargs=2, metavar=("LO", "HI"), help="放大的頻率範圍（Hz），預設取最強的正弦左右各 300 Hz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = p.parse_args()

    x, fs = sf.read(args.wav, always_2d=True)
    x = x.mean(axis=1)
    n0 = int(round(args.t0 * fs))
    n_pre, n_hold, n_post = (int(round(s * fs)) for s in (args.pre, args.hold, args.post))
    name = args.name or args.wav.stem
    args.out.mkdir(parents=True, exist_ok=True)

    spec_rows = [("Original (keeps playing)", x[n0 - n_pre : n0 + n_hold + n_post])]
    long_rows = [(f"Original, last {LONG / fs:.2f} s before the pause", x[max(0, n0 - LONG) : n0])]
    sine_freqs = np.zeros(0)
    for key, cls in FREEZERS.items():
        freezer = cls(x, fs, args.t0, seed=args.seed)
        y, (start, end) = render_pause_demo(x, fs, args.t0, freezer, hold_s=args.hold)
        spec_rows.append((LABELS[key], y[n0 - n_pre : end + (start - n0) + n_post]))
        long_rows.append((LABELS[key] + f", {args.hold:g} s frozen", y[start:end]))
        if key == "sine_noise":
            sine_freqs = freezer.state.sine_freqs
            strongest = float(sine_freqs[np.argmax(freezer.state.sine_amps)]) if len(sine_freqs) else 1000.0

    zoom = tuple(args.zoom) if args.zoom else (max(20.0, strongest - 300.0), strongest + 300.0)
    out1 = args.out / f"{name}_spectrograms.png"
    out2 = args.out / f"{name}_longspectrum.png"
    spectrogram_figure(spec_rows, fs, args.pre, args.hold, args.post, out1)
    long_spectrum_figure(long_rows, fs, zoom, sine_freqs, out2)
    print(out1.name)
    print(out2.name)


if __name__ == "__main__":
    main()
