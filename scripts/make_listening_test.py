"""產生聽測用的網頁：一個 HTML 檔，音檔都嵌在裡面，用瀏覽器打開就能作答。

第一部分（延續得好不好）：同一個片段的幾種凍結方法匿名並排，各評「像不像停住那一刻」和「舒不舒服」。
    方法：隨機相位、phase vocoder、S+N、組員的舒適版 S+N，以及拿掉雜訊的 S+N（看雜訊那一項有沒有用）。
第二部分（探針音）：音樂停住之後接一個單音，問這個音在不在停住那一刻的聲音裡。
    比較「一般暫停（之後是靜音）」和「扒譜凍結」；題目有標準答案（GuitarSet、BabySlakh 的標註）。
    每個題目在題本 A 是其中一個條件，在題本 B 是另一個，所以要把 A、B 各發給一半的人。

輸出到 outputs/listening/（不進 git）：
- listening_test_A.html、listening_test_B.html：給受試者。
- key.json：每個匿名代號對應的方法、條件和答案，分析時用（eval/analyze_listening.py），不要給受試者。
- audio/：同樣的音檔另存一份 wav，方便自己檢查。

用法：python scripts/make_listening_test.py            （需要 GuitarSet 和 BabySlakh，見 eval/datasets.py）
      python scripts/make_listening_test.py --public   只用 CC BY 素材，不含 data/clips 的歌，可以公開放上網
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from audio_pause.freeze import FREEZERS, Freezer  # noqa: E402
from audio_pause.notes import note_name  # noqa: E402
from audio_pause.pitch import pitch_freezer  # noqa: E402
from audio_pause.player import render_pause_demo  # noqa: E402

FS = 44100
LEAD_A, HOLD_A = 1.5, 3.0  # 第一部分：暫停前播多久、凍結多久
LEAD_B, HOLD_B = 2.0, 3.0  # 第二部分
GAP_S, PROBE_S = 0.4, 0.9  # 第二部分：凍結（或靜音）結束到探針音的間隔、探針音長度
LEVEL = -23.0  # 每個片段暫停前的音量都調成這個值（loudness 的 dB），受試者才不用一直調音量
PROBE_RANGE = range(48, 85)  # 探針音限制在 C3–C6：太低的音用小喇叭聽不到
TEMPLATE = Path(__file__).with_name("listening_template.html")

# 第一部分的片段。"guitar"、"band" 是資料集保留組的第幾題；"clip" 是 data/clips 裡檔名的開頭和暫停秒數
QUALITY_CLIPS = [
    ("guitar", "guitar", 5),
    ("band", "band", 11),
    ("band2", "band", 40),
    ("edm", "clip", ("Avicii", 86.83)),
    ("strings", "clip", ("Vivaldi", 173.61)),
    ("vocal", "clip", ("Yam", None)),  # None：自動找一個人聲持續的時刻
]
METHODS = ("random_phase", "phase_vocoder", "sine_noise", "comfort", "sines_only")


class Scaled(Freezer):
    """把另一個 Freezer 的輸出乘上固定倍率（用來對齊各方法的音量）。"""

    def __init__(self, inner: Freezer, gain: float):
        self.inner, self.gain, self.pause_fade = inner, gain, inner.pause_fade

    def render_split(self, n_samples: int):
        a, b = self.inner.render_split(n_samples)
        return a * self.gain, b * self.gain


def make_freezer(method: str, x: np.ndarray, fs: int, t0: float) -> Freezer:
    if method == "comfort":
        from apps.comfort import comfort_freezer  # 組員的舒適演算法

        return comfort_freezer(x, fs, t0, seed=0)
    if method == "pitched":
        return pitch_freezer(x, fs, t0, seed=0)
    if method == "sines_only":
        return FREEZERS["sine_noise"](x, fs, t0, seed=0, noise_gain=0.0)
    return FREEZERS[method](x, fs, t0, seed=0)


def loudness(y: np.ndarray, fs: int) -> float:
    """接近人耳感覺的音量（dB）：ITU-R BS.1770 的 K 加權後的平均能量，不做靜音閘門。

    只用能量（RMS）對齊的話，高頻和雜訊多的版本聽起來會比較大聲。
    """
    k = np.tan(np.pi * 1681.974450955533 / fs)  # 第一級：高頻提升約 4 dB
    vh, q = 10.0 ** (3.999843853973347 / 20.0), 0.7071752369554196
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / q + k * k
    y = lfilter([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0], [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0], y)
    k, q = np.tan(np.pi * 38.13547087602444 / fs), 0.5003270373238773  # 第二級：切掉 38 Hz 以下
    a0 = 1.0 + k / q + k * k
    y = lfilter([1.0, -2.0, 1.0], [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0], y)
    return float(-0.691 + 10.0 * np.log10(np.mean(y**2) + 1e-20))


def leveled(x: np.ndarray, t0: float, lead: float) -> np.ndarray:
    """整段乘上一個倍率，讓暫停前 lead 秒的音量等於 LEVEL。"""
    return x * 10.0 ** ((LEVEL - loudness(x[int((t0 - lead) * FS) : int(t0 * FS)], FS)) / 20.0)


def rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(v)) + 1e-20))


def frozen(method: str, x: np.ndarray, fs: int, t0: float, lead: float, hold: float, target: float | None = None, gain: float = 1.0) -> np.ndarray:
    """「播 lead 秒 → 凍結 hold 秒」。target 有給時，把凍結段調成這個音量（loudness 的 dB）；否則乘 gain。"""
    if target is not None:
        gain = 10.0 ** ((target - loudness(make_freezer(method, x, fs, t0).render(int(hold * fs)), fs)) / 20.0)
    y, (_, end) = render_pause_demo(x, fs, t0, Scaled(make_freezer(method, x, fs, t0), gain), hold_s=hold)
    n0 = int(round(t0 * fs))
    return fade_ends(y[max(0, n0 - int(lead * fs)) : end], fs)


def stopped(x: np.ndarray, fs: int, t0: float, lead: float, hold: float) -> np.ndarray:
    """一般的暫停：播到 t0 就停（10 ms 淡出避免爆音），之後是 hold 秒靜音。"""
    n0 = int(round(t0 * fs))
    head = x[max(0, n0 - int(lead * fs)) : n0].copy()
    k = int(0.01 * fs)
    head[-k:] *= np.linspace(1.0, 0.0, k)
    return fade_ends(np.concatenate([head, np.zeros(int(hold * fs))]), fs, tail=False)


def fade_ends(y: np.ndarray, fs: int, tail: bool = True) -> np.ndarray:
    y = y.copy()
    k = int(0.03 * fs)
    y[:k] *= np.linspace(0.0, 1.0, k)
    if tail:
        k = int(0.15 * fs)
        y[-k:] *= np.linspace(1.0, 0.0, k)
    return y


def probe_tone(midi: int, fs: int, level: float) -> np.ndarray:
    """探針音：6 個泛音、慢慢變小的單音（不用純正弦，八度比較不會聽錯），前面留 GAP_S 秒空白。level 是 RMS。"""
    t = np.arange(int(PROBE_S * fs)) / fs
    f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0)
    y = sum(np.sin(2 * np.pi * h * f0 * t) / h**1.5 for h in range(1, 7) if h * f0 < 0.45 * fs)
    y = y * np.exp(-t / 0.6) * np.minimum(t / 0.01, 1.0) * np.minimum((PROBE_S - t) / 0.05, 1.0)
    return np.concatenate([np.zeros(int(GAP_S * fs)), y * level / rms(y)])


def to_fs(x: np.ndarray, fs: int) -> np.ndarray:
    return x if fs == FS else resample_poly(x, FS, fs)


def load_clip(prefix: str, t0: float | None) -> tuple[np.ndarray, float]:
    """讀 data/clips 裡檔名以 prefix 開頭的歌，只留暫停點前後。回傳 (44.1 kHz mono, 暫停點在這段裡的時間)。"""
    path = next(p for p in sorted((ROOT / "data" / "clips").iterdir()) if p.name.startswith(prefix))
    if t0 is None:
        t0 = sung_moment(path)
    fs = sf.info(path).samplerate
    x, _ = sf.read(path, start=int((t0 - 2.5) * fs), stop=int((t0 + 1.0) * fs), always_2d=True)
    return to_fs(x.mean(axis=1), fs), 2.5


def sung_moment(path: Path) -> float:
    """找一個人聲持續的時刻：300–3000 Hz 的能量佔比高、而且 0.4 秒內頻譜幾乎不變。固定取分數最高的。"""
    x, fs = sf.read(path, always_2d=True)
    x = x.mean(axis=1)
    n, hop = 4096, 2048
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    voice = (mag[:, (f > 300) & (f < 3000)] ** 2).sum(axis=1) / ((mag**2).sum(axis=1) + 1e-12)
    loud = (mag**2).sum(axis=1)
    unit = mag / (np.linalg.norm(mag, axis=1, keepdims=True) + 1e-12)
    span = int(0.4 * fs / hop)
    same = np.array([min(unit[i] @ unit[i - k] for k in range(1, span + 1)) if i >= span else 0.0 for i in range(len(unit))])
    score = same * voice * (loud > np.percentile(loud, 60))
    score[: int(10 * fs / hop)] = 0.0
    return float((np.argmax(score) * hop + n) / fs)


def dataset_item(kind: str, index: int):
    from datasets import band, guitar

    q = list({"guitar": guitar, "band": band}[kind]("test", "steady"))[index]
    x, fs, t0 = q.load()
    return to_fs(x, fs), t0


def quality_stimuli(public: bool) -> dict[str, dict[str, np.ndarray]]:
    """{片段: {方法: 訊號}}，另有 "reference"（一般的暫停）。

    同一個片段裡各方法的凍結段調成和 S+N 一樣的音量（loudness）。拿掉雜訊的版本例外：它用和 S+N 相同的倍率，
    這樣兩者的差別就只有雜訊那一項。
    """
    out = {}
    for name, kind, spec in QUALITY_CLIPS:
        if kind == "clip":
            if public:
                continue
            x, t0 = load_clip(*spec)
        else:
            x, t0 = dataset_item(kind, spec)
        x = leveled(x, t0, LEAD_A)
        target = loudness(make_freezer("sine_noise", x, FS, t0).render(int(HOLD_A * FS)), FS)
        out[name] = {m: frozen(m, x, FS, t0, LEAD_A, HOLD_A, None if m == "sines_only" else target) for m in METHODS}
        out[name]["reference"] = stopped(x, FS, t0, LEAD_A, 1.0)
    return out


def annotated_notes(q) -> list[tuple[float, float, int]]:
    """題目所在的整首曲子裡所有的音 (開始, 結束, 音高)。只拿來看音名，所以完整編曲不必修正八度。"""
    from datasets import DATA, midi_notes

    if q.path.name == "mix.wav":
        import yaml

        stems = yaml.safe_load((q.path.parent / "metadata.yaml").read_text(encoding="utf-8"))["stems"]
        paths = [q.path.parent / "MIDI" / f"{k}.mid" for k, s in stems.items() if not s["is_drum"] and s["program_num"] < 115]
        return [n for p in paths if p.exists() for n in midi_notes(p)]
    ann = json.loads((DATA / "guitarset" / "annotation" / f"{q.path.stem[:-4]}.jams").read_text(encoding="utf-8"))["annotations"]
    return [(o["time"], o["time"] + o["duration"], int(round(o["value"]))) for a in ann if a["namespace"] == "note_midi" for o in a["data"]]


def level_at(x: np.ndarray, fs: int, t0: float, midi: int, harmonics=(1,)) -> float:
    """暫停點前 0.2 秒裡，這個音（指定的幾個泛音中最強的）比整段最強的成分小幾 dB。"""
    seg = x[int((t0 - 0.2) * fs) : int(t0 * fs)]
    n = 65536
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0) * n / fs
    a = max(mag[int(h * f0 * 0.97) : int(h * f0 * 1.03) + 2].max() for h in harmonics)
    return float(20.0 * np.log10(a / mag.max() + 1e-9))


def choose_probe(q, x: np.ndarray, t0: float, present: bool, rng) -> tuple[int, bool] | None:
    """挑探針音，回傳 (音, 是不是調內的音)；挑不到合適的就回傳 None。

    有的音：標註裡這一刻真的在響，而且錄音裡聽得到（基音或第 2 泛音比最強的成分小不到 25 dB）。
    沒有的音：音名完全不在這一刻的聲音裡（連「可有可無」的音也排除），離最近的和弦音只差 1–2 個半音，
    前 1 秒內沒出現過，錄音在它的基音上也幾乎沒有能量（避開剛好落在別的音的泛音上）。
    優先挑調內的音（前後 10 秒的標註裡出現過的音名）：調外的音光靠調性就能排除，會太容易。
    """
    if present:
        ok = [m for m in sorted(q.midi) if m in PROBE_RANGE and level_at(x, FS, t0, m, (1, 2)) > -25.0]
        return (int(rng.choice(ok)), True) if ok else None
    notes = annotated_notes(q)
    scale = {p % 12 for s, e, p in notes if s < q.t0 + 10.0 and e > q.t0 - 10.0}
    recent = {p % 12 for s, e, p in notes if s < q.t0 and e > q.t0 - 1.25}
    sounding = {m % 12 for m in q.midi | q.optional} | recent
    near = sorted({m + d for m in q.midi for d in (-2, -1, 1, 2)} & set(PROBE_RANGE))
    ok = [m for m in near if m % 12 not in sounding and level_at(x, FS, t0, m) < -30.0]
    in_scale = [m for m in ok if m % 12 in scale]
    pool = in_scale or ok
    return (int(rng.choice(pool)), bool(in_scale)) if pool else None


def probe_items(n: dict[str, int], seed: int = 0, split: str = "test") -> list[dict]:
    """第二部分的題目，n 是每種素材幾題（4 的倍數）。

    每種素材裡「探針有沒有在和弦裡」和「題本 A 是哪個條件」交叉平衡，各四分之一，
    所以同一份題本裡，答案是「有」的題目不會都落在同一個條件。同一首曲子最多兩題。
    """
    from datasets import band, guitar

    rng = np.random.default_rng(seed)
    items = []
    for kind, source in (("guitar", guitar), ("band", band)):
        pool = [q for q in source(split, "steady") if 3 <= len(q.midi) <= 5 and q.t0 > LEAD_B + 0.5]
        if kind == "band":  # 完整編曲：每個音都要夠大聲，不然標準答案本身就聽不到
            pool = [q for q in pool if all(db >= -15.0 for _, _, db in q.detail)]
        used, got = [], 0
        for i in rng.permutation(len(pool)):
            if got == n.get(kind, 0):
                break
            q = pool[i]
            song = q.name[:10] if kind == "band" else q.name.split("_")[1]
            if used.count(song) >= 2:
                continue
            x, fs, t0 = q.load()
            x = leveled(to_fs(x, fs), t0, LEAD_B)
            present = got % 4 < 2
            choice = choose_probe(q, x, t0, present, rng)
            if choice is None:
                continue
            used.append(song)
            items.append({"kind": kind, "question": q, "x": x, "t0": t0, "probe": choice[0], "present": present,
                          "in_scale": choice[1], "form_a": "stop" if got % 2 == 0 else "freeze"})  # fmt: skip
            got += 1
        assert got == n.get(kind, 0), f"{kind}: 只找到 {got} 題"
    return items


def probe_stimuli(items: list[dict]) -> list[dict]:
    out = []
    for it in items:
        q, x, t0 = it["question"], it["x"], it["t0"]
        n0 = int(round(t0 * FS))
        level = rms(x[n0 - int(0.3 * FS) : n0])
        tone = probe_tone(it["probe"], FS, level)
        out.append(
            {
                "kind": it["kind"],
                "source": q.name,
                "notes": " ".join(note_name(m) for m in sorted(q.midi)),
                "probe": note_name(it["probe"]),
                "present": it["present"],
                "in_scale": it["in_scale"],
                "form_a": it["form_a"],
                "stop": np.concatenate([stopped(x, FS, t0, LEAD_B, HOLD_B), tone]),
                "freeze": np.concatenate([frozen("pitched", x, FS, t0, LEAD_B, HOLD_B), tone]),
            }
        )
    return out


def mp3(y: np.ndarray) -> str:
    """mono 訊號 → base64 的 MP3（固定約 160 kbps；mono 的 160 kbps 相當於立體聲 320 kbps）。"""
    buf = io.BytesIO()
    sf.write(buf, y, FS, format="MP3", subtype="MPEG_LAYER_III", compression_level=0.5, bitrate_mode="CONSTANT")
    return base64.b64encode(buf.getvalue()).decode()


def code(*parts) -> str:
    """匿名代號：從內容算出來的 6 碼，看不出是哪個方法或條件。"""
    return f"{zlib.crc32(' '.join(map(str, parts)).encode()) % 16**6:06x}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--public", action="store_true", help="只用 CC BY 素材")
    ap.add_argument("--guitar", type=int, default=24, help="第二部分吉他幾題（4 的倍數）")
    ap.add_argument("--band", type=int, default=8, help="第二部分完整編曲幾題（4 的倍數）")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "listening")
    args = ap.parse_args()
    (args.out / "audio").mkdir(parents=True, exist_ok=True)

    quality = quality_stimuli(args.public)
    probes = probe_stimuli(probe_items({"guitar": args.guitar, "band": args.band}))
    # 練習題：調參數組的吉他和弦。第一題凍結、探針是真的有的音；第二題一般暫停、探針不在和弦裡
    drill = probe_stimuli([it for it in probe_items({"guitar": 4}, seed=1, split="dev") if it["form_a"] == "stop"])
    peak = max(float(np.max(np.abs(y))) for clip in quality.values() for y in clip.values())
    peak = max(peak, *(float(np.max(np.abs(p[c]))) for p in probes + drill for c in ("stop", "freeze")))
    scale = 0.9 / peak  # 全部用同一個倍率，題目之間的音量關係不變

    key = {"quality": {}, "probe": {}}
    audio = {}
    part_a = []
    for clip, by_method in quality.items():
        ids = []
        for method, y in by_method.items():
            sid = code("quality", clip, method)
            audio[sid] = y * scale
            if method != "reference":
                key["quality"][sid] = {"clip": clip, "method": method}
                ids.append(sid)
        part_a.append({"clip": code("clip", clip), "reference": code("quality", clip, "reference"), "stimuli": ids})
    practice = []
    for p, cond in zip(drill, ("freeze", "stop")):
        sid = code("practice", p["source"], cond)
        audio[sid] = p[cond] * scale
        why = "這個音是和弦裡的音，停住後持續的聲音裡聽得到它。" if p["present"] else "這個音不在和弦裡，和停住那一刻的聲音合不起來。"
        practice.append({"sid": sid, "present": int(p["present"]), "why": why})
    forms = {"A": [], "B": []}
    for p in probes:
        item = code("item", p["source"])
        for cond in ("stop", "freeze"):
            sid = code("probe", p["source"], cond)
            key["probe"][sid] = {k: p[k] for k in ("kind", "source", "notes", "probe", "present", "in_scale")} | {"item": item, "condition": cond}
            audio[sid] = p[cond] * scale
        other = "freeze" if p["form_a"] == "stop" else "stop"
        forms["A"].append(code("probe", p["source"], p["form_a"]))
        forms["B"].append(code("probe", p["source"], other))

    for sid, y in audio.items():
        sf.write(args.out / "audio" / f"{sid}.wav", y, FS, subtype="PCM_16")
    suffix = "_public" if args.public else ""
    (args.out / f"key{suffix}.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    encoded = {sid: mp3(y) for sid, y in audio.items()}
    template = TEMPLATE.read_text(encoding="utf-8")
    for form, trials in forms.items():
        used = {s for c in part_a for s in (*c["stimuli"], c["reference"])} | set(trials) | {p["sid"] for p in practice}
        data = {"form": form, "volume": part_a[0]["reference"], "quality": part_a, "practice": practice, "probe": trials,
                "audio": {s: encoded[s] for s in sorted(used)}}  # fmt: skip
        path = args.out / f"listening_test_{form}{suffix}.html"
        path.write_text(template.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, {len(part_a)} clips x {len(METHODS)} methods, {len(trials)} probe trials")


if __name__ == "__main__":
    main()
