"""列出 data/clips 裡每段素材的資訊，並建議一個聲音穩定的暫停點。

穩定的定義：前 190 ms 內頻譜形狀變化（normalized spectral flux）最小，而且音量不低於最大值 12 dB。
用法：python scripts/suggest_t0.py [資料夾]
"""

from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
HOP = 1024
N_FFT = 4096
LOOKBACK = 8  # frame 數，約 190 ms @44.1k


def suggest(x: np.ndarray, fs: int, margin_s: float = 1.0) -> tuple[float, float]:
    """回傳 (建議的 t0 秒數, 該點的穩定度；越小越穩)。找不到就回傳 (nan, nan)。"""
    S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP))
    rms = np.sqrt((S**2).mean(axis=0))
    level_db = 20 * np.log10(rms / (rms.max() + 1e-12) + 1e-9)
    Sn = S / (np.linalg.norm(S, axis=0, keepdims=True) + 1e-12)
    flux = np.r_[1.0, np.linalg.norm(np.diff(Sn, axis=1), axis=0)]
    stab = np.array([flux[max(0, i - LOOKBACK) : i + 1].max() for i in range(len(flux))])
    t = np.arange(len(flux)) * HOP / fs
    cand = np.where((t > margin_s) & (t < len(x) / fs - margin_s) & (level_db > -12))[0]
    if len(cand) == 0:
        return float("nan"), float("nan")
    i = cand[np.argmin(stab[cand])]
    return float(t[i]), float(stab[i])


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "clips"
    for p in sorted(folder.iterdir()):
        if p.is_dir():
            continue
        try:
            info = sf.info(p)
            x, fs = sf.read(p, always_2d=True)
        except Exception as e:  # 不是音檔或格式不支援
            print(f"{p.name} | 讀不了（{type(e).__name__}）")
            continue
        x = x.mean(axis=1)
        t0, stab = suggest(x, fs)
        print(
            f"{p.name} | {info.duration:.2f}s | {fs} Hz | {info.channels}ch | {info.subtype}"
            f" | peak {np.abs(x).max():.2f} | 建議 t0 {t0:.2f}s（穩定度 {stab:.3f}）"
        )


if __name__ == "__main__":
    main()
