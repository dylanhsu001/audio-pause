"""訓練 audio_pause/verify.py 用的模型，並用交叉驗證估計它在沒看過的題目上的表現。

只用調參數組（dev）；合成題不參加訓練，只拿來看。
交叉驗證：吉他輪流留一位演奏者；鋼琴依和弦種類分三組，測試時的和弦種類完全沒訓練過，檢查它不是在背和弦。
吉他、鋼琴、混音、完整編曲四種題目的總權重相同；混音的吉他部分照演奏者分組，完整編曲照曲目分組。
標註裡「找到不算對也不算錯」的音不拿來訓練。需要 scikit-learn（裝 librosa 時會一起裝）。

用法：python eval/train_verifier.py            訓練並覆寫 audio_pause/verifier.npz
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from chords import FS, test_set  # noqa: E402
from datasets import band, guitar, mix, piano  # noqa: E402

from audio_pause.notes import estimate_a4, find_notes  # noqa: E402
from audio_pause.pitch import pitch_freezer  # noqa: E402
from audio_pause.verify import FEATURES, MODEL, Past, candidates, predict  # noqa: E402

SETS = ("guitar steady", "guitar attack", "piano steady", "piano attack", "mix steady", "mix attack", "band steady", "band attack", "band anywhere", "synth")
KINDS = ("guitar", "piano", "mix", "band")


def prepare(job) -> dict:
    name, q = job
    x, fs, t0 = (q.x, FS, q.t0) if name == "synth" else q.load()
    s = pitch_freezer(x, fs, t0).state
    a4 = 440.0 if name == "synth" else estimate_a4(s.sine_freqs, s.sine_amps)
    old = {n.midi for n in find_notes(s.sine_freqs, s.sine_amps, a4=a4)}
    skip = set(getattr(q, "optional", ()))
    cand = {m: v for m, v in candidates(s.sine_freqs, s.sine_amps, a4, Past(x, fs, t0)).items() if m not in skip}
    return {"set": name, "name": q.name, "truth": set(q.midi), "old": old - skip, "cand": cand}


def assign_folds(rows: list[dict]) -> None:
    shapes: dict[tuple, int] = {}
    for r in rows:
        if r["set"].startswith(("guitar", "mix")):
            r["fold"] = int(r["name"][:2])
        elif r["set"].startswith("band"):
            r["fold"] = int(r["name"][5:10]) // 2 % 3  # dev 都是偶數號
        elif r["set"] == "synth":
            r["fold"] = -1
        else:
            shape = tuple(sorted(m - min(r["truth"]) for m in r["truth"]))
            r["fold"] = shapes.setdefault(shape, len(shapes) % 3)


def fit(rows: list[dict], drop: tuple[int, ...] = ()):
    """drop 是要拿掉的線索（消融用）：訓練時全部設成 0，樹就用不到它。"""
    from sklearn.ensemble import HistGradientBoostingClassifier

    n = {k: sum(r["set"].startswith(k) for r in rows) for k in KINDS}
    X = [v for r in rows for v in r["cand"].values()]
    y = [m in r["truth"] for r in rows for m in r["cand"]]
    w = np.array([1.0 / n[r["set"].split()[0]] for r in rows for _ in r["cand"]])
    model = HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=20, learning_rate=0.06, min_samples_leaf=150, early_stopping=False, random_state=0)
    X = np.array(X, dtype=float)
    X[:, list(drop)] = 0.0
    return model.fit(X, y, sample_weight=w / w.mean())


def export(model) -> dict[str, np.ndarray]:
    """把 sklearn 的樹攤平成 verify.predict 用的陣列。"""
    trees = [p[0].nodes for p in model._predictors]
    roots = np.cumsum([0] + [len(t) for t in trees[:-1]])
    flat = np.concatenate(trees)
    shift = np.repeat(roots, [len(t) for t in trees])
    return {
        "roots": roots.astype(np.int32),
        "feature": flat["feature_idx"].astype(np.int32),
        "threshold": flat["num_threshold"].astype(float),
        "left": (flat["left"] + shift).astype(np.int32),
        "right": (flat["right"] + shift).astype(np.int32),
        "leaf": flat["is_leaf"].astype(bool),
        "value": flat["value"].astype(float),
        "baseline": np.array(float(np.ravel(model._baseline_prediction)[0])),
        "features": np.array(FEATURES),
    }


def scores(rows: list[dict], pick) -> str:
    cells, real = [], []
    for name in SETS:
        sel = [r for r in rows if r["set"] == name]
        tp = sum(len(pick(r) & r["truth"]) for r in sel)
        got, want = sum(len(pick(r)) for r in sel), sum(len(r["truth"]) for r in sel)
        p, r_, f = tp / max(got, 1), tp / want, 2 * tp / (got + want)
        cells.append(f"{p:.2f} {r_:.2f} {f:.3f} {np.mean([pick(r) == r['truth'] for r in sel]):4.0%}")
        real += [f] if name != "synth" else []
    return " | ".join(cells) + f" | real F1 {np.mean(real):.3f}"


def main() -> None:
    jobs = [(f"{d.__name__} {w}", q) for d in (guitar, piano, mix, band) for w in ("steady", "attack") for q in d("dev", w)]
    jobs += [("band anywhere", q) for q in band("dev", "anywhere")]
    jobs += [("synth", q) for q in test_set()]
    with Pool(6) as pool:
        rows = pool.map(prepare, jobs, chunksize=8)
    assign_folds(rows)
    real = [r for r in rows if r["fold"] >= 0]
    time_cues = tuple(FEATURES.index(k) for k in ("independent_db", "past_db"))
    for key, drop in (("p", ()), ("p_no_time", time_cues)):
        for f in (0, 1, 2, -1):
            model = fit([r for r in real if r["fold"] != f], drop)
            for r in rows:
                if r["fold"] == f:
                    r[key] = dict(zip(r["cand"], model.predict_proba(np.array(list(r["cand"].values()), dtype=float))[:, 1])) if r["cand"] else {}
    print("cross-validated on dev: P R F1 exact for", " | ".join(SETS))
    print("energy stop (find_notes)  ", scores(rows, lambda r: r["old"]))
    for t in (0.35, 0.4, 0.45, 0.5, 0.55):
        print(f"verified, threshold {t:.2f}  ", scores(rows, lambda r, t=t: {m for m, p in r["p"].items() if p >= t}))

    print("without time cues, 0.45   ", scores(rows, lambda r: {m for m, p in r["p_no_time"].items() if p >= 0.45}))

    final = fit(real)
    z = export(final)
    X = np.array([v for r in rows for v in r["cand"].values()], dtype=float)
    assert np.allclose(predict(X, z), final.predict_proba(X)[:, 1], atol=1e-9), "匯出的樹和 sklearn 的結果不同"
    np.savez_compressed(MODEL, **z)
    print(f"wrote {MODEL.name}: {len(z['roots'])} trees, {len(z['leaf'])} nodes, trained on {len(real)} questions, {sum(len(r['cand']) for r in real)} candidates")


if __name__ == "__main__":
    main()
