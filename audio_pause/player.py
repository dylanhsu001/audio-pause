"""播放流程：播到 t0 → 凍結 → 恢復，含 crossfade。"""

from __future__ import annotations

import numpy as np

from .freeze import Freezer


def fade_curves(n: int, kind: str = "equal_power") -> tuple[np.ndarray, np.ndarray]:
    """回傳 (淡入, 淡出) 兩條長度 n 的曲線。

    equal_power 用在兩段訊號不相干時（功率相加維持不變）；linear 用在相位對齊時。
    """
    t = (np.arange(n) + 0.5) / n
    if kind == "equal_power":
        return np.sin(0.5 * np.pi * t), np.cos(0.5 * np.pi * t)
    if kind == "linear":
        return t, 1.0 - t
    raise ValueError(f"未知的 crossfade 類型：{kind}")


def render_pause_demo(
    x: np.ndarray,
    fs: int,
    t0: float,
    freezer: Freezer,
    hold_s: float = 5.0,
    fade_ms: float = 30.0,
    fade: str | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """原音播到 t0 → 凍結 hold_s 秒 → 從 t0 恢復播放。

    暫停時原音在 t0 之後的 fade_ms 內淡出、凍結淡入；恢復時凍結淡出、原音從 t0 淡入。
    暫停的 crossfade 預設用 freezer.pause_fade；恢復時兩段已經不相干，一律用 equal_power。
    回傳 (輸出訊號, (凍結段起點, 凍結段終點))，凍結段不含兩端的 crossfade。
    """
    n0 = int(round(t0 * fs))
    n_fade = max(1, int(round(fade_ms * 1e-3 * fs)))
    n_hold = int(round(hold_s * fs))
    _, out_a = fade_curves(n_fade, fade or freezer.pause_fade)
    in_lin, _ = fade_curves(n_fade, "linear")
    in_b, out_b = fade_curves(n_fade, "equal_power")

    tail = np.zeros(n_fade)  # 原音在 t0 之後的一小段，兩次 crossfade 都用它
    avail = x[n0 : n0 + n_fade]
    tail[: len(avail)] = avail

    coherent, incoherent = freezer.render_split(n_hold + 2 * n_fade)
    frozen = coherent + incoherent
    y = np.concatenate(
        [
            x[:n0],
            tail * out_a + coherent[:n_fade] * in_lin + incoherent[:n_fade] * in_b,
            frozen[n_fade : n_fade + n_hold],
            frozen[n_fade + n_hold :] * out_b + tail * in_b,
            x[n0 + n_fade :],
        ]
    )
    start = n0 + n_fade
    return y, (start, start + n_hold)
