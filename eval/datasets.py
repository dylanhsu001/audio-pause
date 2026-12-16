"""有標註音高的公開資料集：從標註挑出暫停點，當成「這一刻有哪些音」的題目。

資料放在 data/datasets/（不進 git），都從 Zenodo 下載：
- guitarset/：GuitarSet（Xi et al., ISMIR 2018，CC BY 4.0，https://zenodo.org/records/3371780）
  真人彈的木吉他。需要 annotation.zip 解壓到 annotation/、audio_mono-mic.zip 解壓到 audio_mono-mic/。
- piano_aug/：PIANO-AUG（CC BY 4.0，https://zenodo.org/records/6327395）
  鋼琴音源外掛產生的單音、音程、和弦，沒有殘響，不是真實錄音。需要 notes.csv 和 live_grand_piano.wav。
- babyslakh/：BabySlakh（Manilow et al., WASPAA 2019，CC BY 4.0，https://zenodo.org/records/4603870）
  20 首完整編曲（鼓、貝斯、吉他、鍵盤、弦樂等），用取樣音源彈 MIDI 產生，取樣率 16 kHz，沒有人聲。
  babyslakh_16k.tar.gz 解壓後是 babyslakh_16k/。讀標註需要 mido 和 pyyaml。

每個資料集固定分成兩組：dev 用來調參數；test 保留，參數定案後才跑。
- 吉他照演奏者分（00–02 是 dev，03–05 是 test），同一個人不會跨組。
  但六個人彈的是同一批曲目，所以 test 測的是沒聽過的演奏者，不是沒聽過的曲子。
- 鋼琴照最低音的奇偶分，兩組的和弦種類和音域相同，但音源是同一個。
- 完整編曲照曲目分：偶數號是 dev，奇數號是 test。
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
from scipy.signal import resample_poly

DATA = Path(__file__).resolve().parents[1] / "data" / "datasets"
MIN_STEADY = 0.27  # 題目要求音的組合至少維持這麼久（秒）：分析最多用 t0 前 0.21 秒
WHEN = {"steady": 0.25, "attack": 0.05}  # 暫停點在「音的組合改變」之後多久
PRE, POST = 2.0, 1.0  # 只讀暫停點前後這麼長的聲音
AUDIBLE_DB = -40.0  # 完整編曲：比這一刻最強的成分小超過 40 dB 的音，不要求找到
TAIL_S = 0.5  # 完整編曲：結束不到這麼久的音可能還有餘音，找到不算錯


@dataclass
class Question:
    name: str
    groups: tuple[str, ...]  # 統計時要算進哪幾類
    path: Path
    t0: float  # 在整個檔案裡的時間（秒）
    midi: frozenset[int]
    optional: frozenset[int] = frozenset()  # 找到不算對也不算錯：標註有但幾乎聽不到，或剛結束還有餘音
    detail: tuple[tuple[int, str, float], ...] = ()  # 完整編曲才有：(音, 樂器, 音量 dB)，分析漏掉哪些音用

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


@dataclass
class Mix(Question):
    """吉他（path、t0）加上一個鋼琴片段和鼓。鋼琴在暫停前 lead 秒才進來，所以兩個樂器不是同時開始。"""

    piano_path: Path = None
    piano_start: float = 0.0  # 這個鋼琴和弦在鋼琴檔裡的開始時間
    lead: float = 0.3
    piano_db: float = 0.0  # 鋼琴相對吉他的音量（暫停點前 0.2 秒的 RMS）
    drum_lead: float | None = None  # 鼓在暫停前多久；None 就是沒有鼓
    seed: int = 0

    def load(self) -> tuple[np.ndarray, int, float]:
        x, fs, t0 = super().load()
        n0 = int(round(t0 * fs))
        assert sf.info(self.piano_path).samplerate == fs
        start = int(round(self.piano_start * fs))
        p, _ = sf.read(self.piano_path, start=start, stop=start + int(0.98 * fs), always_2d=True)  # 一個和弦長 1 秒
        p = p.mean(axis=1)
        fade = int(0.02 * fs)
        p[-fade:] *= np.linspace(1.0, 0.0, fade)
        on = n0 - int(round(self.lead * fs))
        part = np.zeros(len(x))
        stop = min(len(x), on + len(p))
        part[on:stop] = p[: stop - on]
        near = slice(max(0, n0 - int(0.2 * fs)), n0)
        rms = lambda v: np.sqrt(np.mean(v[near] ** 2)) + 1e-9  # noqa: E731
        level = rms(x)
        y = x + part * level / rms(part) * 10.0 ** (self.piano_db / 20.0)
        if self.drum_lead is not None:
            rng = np.random.default_rng(self.seed)
            hit = n0 - int(round(self.drum_lead * fs))
            k = np.arange(len(x) - hit)
            snare = rng.standard_normal(len(k)) * np.exp(-k / (0.06 * fs))
            kick = np.sin(2 * np.pi * (50.0 * k / fs + 1.5 * (1 - np.exp(-k / (0.03 * fs))))) * np.exp(-k / (0.1 * fs))
            y[hit:] += 2.0 * level * (snare if rng.random() < 0.5 else 1.5 * kick)
        return y, fs, t0


def mix(split: str, when: str = "steady") -> Iterator[Mix]:
    """吉他題目各配一個鋼琴片段。一半配低音（單音、八度、五度），一半配和弦；挑和吉他有共同音名的，泛音才會重疊。"""
    parts = list(piano(split))
    for g in guitar(split, when, per_file=3):
        if g.t0 < 0.9:  # 前面不夠長，放不下先進來的鋼琴
            continue
        seed = zlib.crc32(f"mix {g.name}".encode())
        rng = np.random.default_rng(seed)
        pcs = {m % 12 for m in g.midi}
        bass = rng.random() < 0.5
        if bass:
            pool = [q for q in parts if 33 <= min(q.midi) <= 47 and {m - min(q.midi) for m in q.midi} in ({0}, {0, 12}, {0, 7})]
        else:
            pool = [q for q in parts if 48 <= min(q.midi) <= 72 and len({m % 12 for m in q.midi}) >= 3]
        overlap = [len({m % 12 for m in q.midi} & pcs) / len({m % 12 for m in q.midi}) for q in pool]
        best = [q for q, o in zip(pool, overlap) if o == max(overlap)]
        q = best[rng.integers(len(best))]
        yield Mix(
            f"{g.name} + {sorted(q.midi)}",
            ("bass + guitar" if bass else "chord + guitar", f"{min(len(g.midi | q.midi), 8)} notes"),
            g.path,
            g.t0,
            g.midi | q.midi,
            piano_path=q.path,
            piano_start=q.t0 - 0.5,
            lead=float(rng.uniform(0.15, 0.8)),
            piano_db=float(rng.uniform(-6.0, 6.0)),
            drum_lead=float(rng.uniform(0.02, 0.8)) if rng.random() < 0.7 else None,
            seed=seed,
        )


@dataclass
class Band(Question):
    """完整編曲的一個時刻。原檔是 16 kHz，分析窗的點數是以 44.1 kHz 設計的，所以先升到 44.1 kHz。"""

    def load(self) -> tuple[np.ndarray, int, float]:
        x, fs, t0 = super().load()
        assert fs == 16000
        return resample_poly(x, 441, 160), 44100, t0


def midi_notes(path: Path) -> list[tuple[float, float, int]]:
    """讀一個聲部的 MIDI，回傳 (開始, 結束, 音高)。踩著延音踏板時，音延長到放開踏板或同一個音再彈。"""
    import mido

    t, pedal = 0.0, False
    down: dict[int, float] = {}  # 按著的音
    held: dict[int, float] = {}  # 放開了、但踏板還踩著的音
    out = []
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == "control_change" and msg.control == 64:
            pedal = msg.value >= 64
            if not pedal:
                out += [(s, t, p) for p, s in held.items()]
                held.clear()
        elif msg.type in ("note_on", "note_off"):
            p = msg.note
            start = down.pop(p, None)
            if msg.type == "note_on" and msg.velocity > 0:
                start = held.pop(p, None) if start is None else start
                if start is not None:
                    out.append((start, t, p))
                down[p] = t
            elif start is not None:
                if pedal:
                    held[p] = start
                else:
                    out.append((start, t, p))
    out += [(s, t, p) for p, s in (down | held).items()]
    return sorted(n for n in out if n[1] > n[0])


def harmonic_level(x: np.ndarray, fs: int, midi: int) -> tuple[float, float]:
    """一小段分軌裡，(這個音前三個泛音中最強的振幅, 整段最強的振幅)。"""
    n = 16384
    mag = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0) * n / fs
    return max(float(mag[int(h * f0 * 0.98) : int(h * f0 * 1.02) + 2].max(initial=0.0)) for h in (1, 2, 3)), float(mag.max())


def sounding_octave(x: np.ndarray, fs: int, notes: list[tuple[float, float, int]]) -> int | None:
    """這個分軌實際的音高比 MIDI 高幾個半音（-12、0 或 12）；量不出是哪個音高就回傳 None。

    BabySlakh 的貝斯音源全部比 MIDI 低八度，有些合成器、管風琴和鐘琴也差八度，直接用 MIDI 當答案會判錯。
    做法：挑「那一刻最低的音」，它下面不該有東西，所以看 0.5、1、2 倍頻的音量就知道。
    """
    n, rows = 32768, []
    for i in np.random.default_rng(0).permutation(len(notes)):
        s, e, p = notes[i]
        t = s + 0.08
        if e - s < 0.2 or any(q < p and a < t + 0.2 and b > t - 0.1 for a, b, q in notes):
            continue
        y = x[int(t * fs) : int((t + 0.2) * fs)]
        if len(y) < 0.2 * fs - 1 or np.abs(y).max() < 1e-4:
            continue
        mag = np.abs(np.fft.rfft(y * np.blackman(len(y)), n))
        f0 = 440.0 * 2.0 ** ((p - 69) / 12.0) * n / fs
        rows.append([mag[int(r * f0 * 0.975) : int(r * f0 * 1.025) + 2].max(initial=0.0) / mag.max() for r in (0.5, 1, 2)])
        if len(rows) >= 60:
            break
    if len(rows) < 3:
        return 0
    half, one, two = np.median(20.0 * np.log10(np.array(rows) + 1e-4), axis=0)
    if half > -20.0 and half > one - 12.0:
        return -12
    if one > -40.0:
        return 0
    return 12 if two > -6.0 else None


def stem_octaves(root: Path) -> dict[str, int | None]:
    """{"Track00001/S03": -12, ...}，第一次用時量一次（幾分鐘），存在資料夾裡。"""
    import yaml

    cache = root / "octaves.json"
    if not cache.exists():
        out = {}
        for track in sorted(root.glob("babyslakh_16k/Track*")):
            for k, stem in yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))["stems"].items():
                wav = track / "stems" / f"{k}.wav"
                if wav.exists() and not stem["is_drum"] and stem["program_num"] < 115:
                    out[f"{track.name}/{k}"] = sounding_octave(*sf.read(wav), midi_notes(track / "MIDI" / f"{k}.mid"))
        cache.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return json.loads(cache.read_text(encoding="utf-8"))


def band(split: str, when: str = "steady", per_file: int = 15) -> Iterator[Band]:
    """BabySlakh：每首隨機取 per_file 個時刻（固定種子）。when="anywhere" 是完全隨機的時間，最接近真的按暫停。

    標準答案是 MIDI 裡這一刻按著的音，改成實際的八度，再用分軌確認聽得到；鼓和音效類樂器不算音，但聲音還在混音裡。
    少數聲部量不出音高，有它在響的時刻不出題。
    """
    import yaml

    parity = {"dev": 0, "test": 1}[split]
    octaves = stem_octaves(DATA / "babyslakh")
    for track in sorted((DATA / "babyslakh" / "babyslakh_16k").glob("Track*")):
        if int(track.name[5:]) % 2 != parity:
            continue
        parts = []  # (樂器, 分軌檔, 音, 同時也聽得到的高八度音)
        unknown = []  # 量不出音高的聲部的音
        for k, stem in yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))["stems"].items():
            wav, mid = track / "stems" / f"{k}.wav", track / "MIDI" / f"{k}.mid"
            if wav.exists() and mid.exists() and not stem["is_drum"] and stem["program_num"] < 115:
                ns, shift = midi_notes(mid), octaves[f"{track.name}/{k}"]
                if shift is None:
                    unknown += ns
                    continue
                # 低八度的合成器和管風琴是把原本的音和低八度疊在一起，所以原本的音找到也不算錯；貝斯則只有低八度
                also = shift == -12 and stem["inst_class"] != "Bass"
                parts.append((stem["inst_class"], wav, [(s, e, p + shift) for s, e, p in ns], also))
        rng = np.random.default_rng(zlib.crc32(f"{track.name} {when}".encode()))
        end = sf.info(track / "mix.wav").duration - POST
        if when == "anywhere":
            times = rng.uniform(PRE, end, 4 * per_file)
        else:
            spans = steady_spans([n for _, _, ns, _ in parts for n in ns])
            times = rng.permutation([s + WHEN[when] for s, _, _ in spans if PRE < s < end])
        chosen = []
        for t0 in times:
            if any(s <= t0 < e + TAIL_S for s, e, _ in unknown):
                continue
            heard: dict[int, tuple[float, str]] = {}  # 音: (振幅, 樂器)，幾個聲部同音時留最大聲的
            tails, loudest = set(), 1e-9
            for inst, wav, ns, also in parts:
                on = {p for s, e, p in ns if s <= t0 < e}
                tails |= {p for s, e, p in ns if e <= t0 < e + TAIL_S}
                tails |= {p + 12 for p in on} if also else set()
                fs = sf.info(wav).samplerate
                x, _ = sf.read(wav, start=int((t0 - 0.1) * fs), stop=int((t0 + 0.1) * fs)) if sf.info(wav).duration > t0 + 0.1 else (np.zeros(0), fs)
                if not len(x):  # 這個聲部的分軌已經結束
                    continue
                for p in on:
                    a, peak = harmonic_level(x, fs, p)
                    loudest = max(loudest, peak)
                    heard[p] = max(heard.get(p, (0.0, "")), (a, inst))
            detail = [(p, inst, round(20.0 * float(np.log10(a / loudest + 1e-9)), 1)) for p, (a, inst) in sorted(heard.items())]
            must = frozenset(p for p, _, db in detail if db >= AUDIBLE_DB)
            if len(must) >= 2:
                chosen.append((float(t0), must, frozenset(tails | set(heard)) - must, tuple(d for d in detail if d[0] in must)))
            if len(chosen) == per_file:
                break
        for t0, must, optional, detail in sorted(chosen):
            n = len(must)
            size = "2-3 notes" if n < 4 else "4-5 notes" if n < 6 else "6-8 notes" if n < 9 else "9+ notes"
            yield Band(f"{track.name} @ {t0:.2f}", (size,), track / "mix.wav", t0, must, optional, detail)


DATASETS = {"guitar": guitar, "piano": piano, "mix": mix, "band": band}
