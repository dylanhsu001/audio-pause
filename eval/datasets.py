"""有標註音高的公開資料集：從標註挑出暫停點，當成「這一刻有哪些音」的題目。

資料放在 data/datasets/（不進 git），都從 Zenodo 下載：
- guitarset/：GuitarSet（Xi et al., ISMIR 2018，CC BY 4.0，https://zenodo.org/records/3371780）
  真人彈的木吉他。需要 annotation.zip 解壓到 annotation/、audio_mono-mic.zip 解壓到 audio_mono-mic/。
- piano_aug/：PIANO-AUG（CC BY 4.0，https://zenodo.org/records/6327395）
  鋼琴音源外掛產生的單音、音程、和弦，沒有殘響，不是真實錄音。需要 notes.csv 和 live_grand_piano.wav。

每個資料集固定分成兩組：dev 用來調參數；test 保留，參數定案後才跑。
- 吉他照演奏者分（00–02 是 dev，03–05 是 test），同一個人不會跨組。
  但六個人彈的是同一批曲目，所以 test 測的是沒聽過的演奏者，不是沒聽過的曲子。
- 鋼琴照最低音的奇偶分，兩組的和弦種類和音域相同，但音源是同一個。
"""

from __future__ import annotations

import json
import zlib
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

DATA = Path(__file__).resolve().parents[1] / "data" / "datasets"
MIN_STEADY = 0.27  # 題目要求音的組合至少維持這麼久（秒）：分析最多用 t0 前 0.21 秒
WHEN = {"steady": 0.25, "attack": 0.05}  # 暫停點在「音的組合改變」之後多久
PRE, POST = 2.0, 1.0  # 只讀暫停點前後這麼長的聲音


@dataclass
class Question:
    name: str
    groups: tuple[str, ...]  # 統計時要算進哪幾類
    path: Path
    t0: float  # 在整個檔案裡的時間（秒）
    midi: frozenset[int]

    def load(self) -> tuple[np.ndarray, int, float]:
        """回傳 (暫停點附近的 mono 訊號, 取樣率, 暫停點在這段訊號裡的時間)。"""
        fs = sf.info(self.path).samplerate
        n0 = int(round(self.t0 * fs))
        start = max(0, n0 - int(PRE * fs))
        x, _ = sf.read(self.path, start=start, stop=n0 + int(POST * fs), always_2d=True)
        return x.mean(axis=1), fs, (n0 - start) / fs


def steady_spans(notes: list[tuple[float, float, float]], min_len: float = MIN_STEADY) -> list[tuple[float, float, frozenset[int]]]:
    """notes 是 (開始, 結束, 音高)。回傳發聲的音完全沒變、而且夠長的區間：(開始, 結束, MIDI 音的集合)。"""
    edges = sorted({t for n in notes for t in n[:2]})
    spans = []
    for s, e in zip(edges, edges[1:]):
        if e - s < min_len:
            continue
        mid = 0.5 * (s + e)
        sounding = frozenset(int(round(p)) for a, b, p in notes if a <= mid < b)
        if sounding:
            spans.append((s, e, sounding))
    return spans


def register(lowest: int) -> str:
    if lowest < 40:
        return "lowest note < E2"
    return "lowest note E2-D#3" if lowest < 52 else "lowest note >= E3"


def guitar(split: str, when: str = "steady", per_file: int = 4) -> Iterator[Question]:
    """GuitarSet 的伴奏（comp）檔：每個檔隨機取最多 per_file 個「至少兩個音」的時刻（固定種子）。"""
    players = {"dev": ("00", "01", "02"), "test": ("03", "04", "05")}[split]
    root = DATA / "guitarset"
    for p in sorted((root / "annotation").glob("*_comp.jams")):
        if p.name[:2] not in players:
            continue
        ann = json.loads(p.read_text(encoding="utf-8"))["annotations"]
        notes = [(o["time"], o["time"] + o["duration"], o["value"]) for a in ann if a["namespace"] == "note_midi" for o in a["data"]]
        spans = [s for s in steady_spans(notes) if len(s[2]) >= 2]
        rng = np.random.default_rng(zlib.crc32(p.name.encode()))
        for i in sorted(rng.permutation(len(spans))[:per_file]):
            s, _, midi = spans[i]
            t0 = s + WHEN[when]
            yield Question(
                f"{p.stem} @ {t0:.2f}", (f"{len(midi)} notes", register(min(midi))), root / "audio_mono-mic" / f"{p.stem}_mic.wav", t0, midi
            )


def piano(split: str, when: str = "steady") -> Iterator[Question]:
    """PIANO-AUG：每一秒一個單音、音程或和弦。"""
    parity = {"dev": 0, "test": 1}[split]
    root = DATA / "piano_aug"
    chords = defaultdict(set)
    for start, _, pitch, _ in np.loadtxt(root / "notes.csv", delimiter=","):
        chords[float(start)].add(int(pitch))
    for start, midi in sorted(chords.items()):
        low = min(midi)
        if low % 2 != parity:
            continue
        shape = {m - low for m in midi}
        if len(midi) > 1 and all(d % 12 == 0 for d in shape):
            kind = "octaves only"
        else:
            kind = {1: "single note", 2: "interval", 3: "triad", 4: "seventh chord"}[len(midi)]
        # 每一秒換一個和弦，0.5 秒時起音已過、聲音還很足
        t0 = start + (0.5 if when == "steady" else WHEN[when])
        yield Question(f"piano {sorted(midi)} @ {t0:.2f}", (kind, register(low)), root / "live_grand_piano.wav", t0, frozenset(midi))


DATASETS = {"guitar": guitar, "piano": piano}
