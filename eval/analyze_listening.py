"""統計聽測結果（scripts/make_listening_test.py 產生的網頁）。

把每個人傳回來的結果（以 AUDIOPAUSE: 開頭的一長串字）各存成一個 .txt，放進 outputs/listening/results/，然後執行：
    python eval/analyze_listening.py
一個檔裡有好幾個人的結果、前後夾著其他文字都可以；同一個人交兩次只算最後一次。
同一個人把 A、B 兩份題本都做了的話，只算先做的那份（第二份的題目都聽過了）；加 --all-runs 可以兩份都算。

印出：
- 第一部分：各方法「像不像」「舒不舒服」的平均分數。先算每個人在各片段的平均，再算人與人之間的平均和 95% 信賴區間。
  S+N 和其他方法的差別用 Wilcoxon signed-rank 檢定（成對、以人為單位）。
- 第二部分：一般暫停和扒譜凍結兩個條件的正確率、命中率、誤報率和 d'；每個人兩個條件的差，同樣用 Wilcoxon 檢定。
  另外以題目為單位再比一次（每一題在兩份題本裡各是一個條件），兩種算法都顯著才算穩。
主要的比較事先定好：第二部分看「所有題目、凍結減一般暫停」；吉他和完整編曲分開的數字只是參考。
另存一張圖 outputs/listening/listening_results.png。
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
METHOD_NAMES = {"random_phase": "Random phase", "phase_vocoder": "Phase vocoder", "sines_only": "Sines only", "sine_noise": "Sines+Noise", "comfort": "Comfort S+N"}
SCALES = {"like": "Similar to the paused moment", "comfort": "Pleasant to listen to"}


def read_results(folder: Path) -> list[dict]:
    """讀資料夾裡所有 .txt，回傳每個人的結果（同一個 pid 只留最後完成的那次）。"""
    people = {}
    for path in sorted(folder.glob("*.txt")):
        for blob in re.findall(r"AUDIOPAUSE:([A-Za-z0-9+/=]+)", path.read_text(encoding="utf-8", errors="ignore")):
            try:
                r = json.loads(base64.b64decode(blob).decode("utf-8"))
            except ValueError:
                print(f"[warn] {path.name}: 有一段結果讀不出來（可能複製時被截斷）")
                continue
            if r["pid"] not in people or r.get("finished", "") >= people[r["pid"]].get("finished", ""):
                people[r["pid"]] = r
    return list(people.values())


def first_runs(people: list[dict]) -> tuple[list[dict], list[dict]]:
    """同一個人做了不只一份題本時，只留最早開始的那份。回傳 (留下的, 排除的)。

    兩份題本是同樣的題目、條件對調。做第二份時每一題都已經聽過另一個版本，所以不能當成另一位受試者。
    用「暱稱加瀏覽器」判斷是不是同一個人；沒填暱稱的一律當成不同的人。
    """
    kept, dropped = {}, []
    for r in sorted(people, key=lambda r: r.get("started", "")):
        name = (r.get("who", {}).get("name") or "").strip()
        person = (name, r.get("ua", "")) if name else r["pid"]
        if person in kept:
            dropped.append(r)
        else:
            kept[person] = r
    return list(kept.values()), dropped


def mean_ci(values) -> tuple[float, float]:
    """(平均, 95% 信賴區間的半寬)，用 t 分布；只有一個人時半寬是 nan。"""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), float("nan")
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def wilcoxon(a, b) -> float:
    """成對的 Wilcoxon signed-rank 檢定的 p 值；人太少或完全沒差別時回傳 nan。"""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(d) < 5 or not np.any(d):
        return float("nan")
    return float(stats.wilcoxon(d).pvalue)


def quality_table(people: list[dict], key: dict) -> dict[str, dict[str, list[float]]]:
    """{量尺: {方法: [每個人的平均分數]}}。只算每個人所有方法都評過的片段。"""
    out = {s: defaultdict(list) for s in SCALES}
    for r in people:
        per = {s: defaultdict(list) for s in SCALES}
        for answers in r["quality"].values():
            done = {sid: a for sid, a in answers.items() if sid in key["quality"] and a.get("like") and a.get("comfort")}
            if len(done) < len({v["method"] for v in key["quality"].values()}):
                continue
            for sid, a in done.items():
                for s in SCALES:
                    per[s][key["quality"][sid]["method"]].append(a[s])
        for s in SCALES:
            for m, v in per[s].items():
                out[s][m].append(float(np.mean(v)))
    return out


def dprime(hits: int, signal: int, false_alarms: int, noise: int) -> float:
    """d'，命中率和誤報率用 log-linear 修正（各加 0.5），避免 0 或 1 時變成無限大。"""
    z = NormalDist().inv_cdf
    return z((hits + 0.5) / (signal + 1.0)) - z((false_alarms + 0.5) / (noise + 1.0))


def probe_table(people: list[dict], key: dict, kind: str | None = None) -> dict[str, dict]:
    """{條件: {"acc": [每個人的正確率], "hits", "signal", "fa", "noise"}}。"""
    out = {c: {"acc": [], "hits": 0, "signal": 0, "fa": 0, "noise": 0} for c in ("stop", "freeze")}
    for r in people:
        right = defaultdict(list)
        for a in r["probe"]:
            k = key["probe"].get(a["sid"])
            if k is None or (kind and k["kind"] != kind):
                continue
            c = out[k["condition"]]
            right[k["condition"]].append(int(a["ans"] == int(k["present"])))
            c["signal" if k["present"] else "noise"] += 1
            c["hits" if k["present"] else "fa"] += int(a["ans"] == 1)
        if len(right) == 2:
            for cond, v in right.items():
                out[cond]["acc"].append(float(np.mean(v)))
    return out


def by_item(people: list[dict], key: dict) -> tuple[np.ndarray, np.ndarray]:
    """每一題在兩個條件下的正確率 (一般暫停, 凍結)；只留兩個條件都有人作答的題目。"""
    right = defaultdict(lambda: {"stop": [], "freeze": []})
    for r in people:
        for a in r["probe"]:
            k = key["probe"].get(a["sid"])
            if k:
                right[k["item"]][k["condition"]].append(int(a["ans"] == int(k["present"])))
    both = [v for v in right.values() if v["stop"] and v["freeze"]]
    return np.array([np.mean(v["stop"]) for v in both]), np.array([np.mean(v["freeze"]) for v in both])


def report(people: list[dict], key: dict) -> str:
    lines = [f"{len(people)} listeners: " + ", ".join(f"{r['who'].get('name') or r['pid']} ({r['form']})" for r in people)]
    lines.append("forms: " + ", ".join(f"{f} x{sum(r['form'] == f for r in people)}" for f in "AB"))
    q = quality_table(people, key)
    for s, title in SCALES.items():
        lines.append(f"\nPart 1 - {title} (1-5), mean +- 95% CI over listeners; p: Wilcoxon vs Sines+Noise")
        base = q[s].get("sine_noise", [])
        for m, name in METHOD_NAMES.items():
            if m in q[s]:
                mean, half = mean_ci(q[s][m])
                p = "" if m == "sine_noise" or len(q[s][m]) != len(base) else f"   p = {wilcoxon(q[s][m], base):.3f}"
                lines.append(f"  {name:<16} {mean:4.2f} +- {half:4.2f}{p}")
    lines.append("\nPart 2 - is the probe tone in the paused chord?  accuracy mean +- 95% CI | hit rate | false-alarm rate | d'")
    for kind in (None, "guitar", "band"):
        t = probe_table(people, key, kind)
        if not t["stop"]["acc"]:
            continue
        lines.append(f"  {kind or 'all items'}")
        for cond, name in (("stop", "ordinary pause"), ("freeze", "pitched freeze")):
            c = t[cond]
            mean, half = mean_ci(c["acc"])
            d = dprime(c["hits"], c["signal"], c["fa"], c["noise"])
            lines.append(f"    {name:<15} {mean:4.0%} +- {half:4.0%} | {c['hits'] / max(c['signal'], 1):4.0%} | {c['fa'] / max(c['noise'], 1):4.0%} | {d:+.2f}")
        diff = np.array(t["freeze"]["acc"]) - np.array(t["stop"]["acc"])
        mean, half = mean_ci(diff)
        lines.append(f"    freeze - pause  {mean:+4.0%} +- {half:4.0%}   Wilcoxon p = {wilcoxon(t['freeze']['acc'], t['stop']['acc']):.3f}   better for {int(np.sum(diff > 0))} of {len(diff)} listeners")
    stop, freeze = by_item(people, key)
    if len(stop):
        mean, half = mean_ci(freeze - stop)
        lines.append(f"  by item ({len(stop)} items heard in both conditions): freeze - pause {mean:+4.0%} +- {half:4.0%}   Wilcoxon p = {wilcoxon(freeze, stop):.3f}")
    who = defaultdict(list)
    for r in people:
        acc = [int(a["ans"] == int(key["probe"][a["sid"]]["present"])) for a in r["probe"] if a["sid"] in key["probe"]]
        if acc:
            who[r["who"].get("music", "?")].append(float(np.mean(acc)))
    lines.append("  overall accuracy by musical training: " + ", ".join(f"{k}: {np.mean(v):.0%} (n={len(v)})" for k, v in who.items()))
    return "\n".join(lines)


def figure(people: list[dict], key: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, accent, muted = "#1f2937", "#2563eb", "#9ca3af"
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "text.color": ink, "axes.labelcolor": ink})  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), constrained_layout=True, dpi=150, width_ratios=[1.3, 1.3, 1])
    q = quality_table(people, key)
    for ax, (s, title) in zip(axes, SCALES.items()):
        ms = [m for m in METHOD_NAMES if m in q[s]]
        stat = [mean_ci(q[s][m]) for m in ms]
        ax.bar(range(len(ms)), [a for a, _ in stat], yerr=[0.0 if np.isnan(h) else h for _, h in stat], capsize=5,
               color=[accent if m in ("sine_noise", "comfort") else muted for m in ms])  # fmt: skip
        ax.set_xticks(range(len(ms)), [METHOD_NAMES[m].replace(" ", "\n", 1).replace("+", "+\n") for m in ms])
        ax.set_ylim(1, 5)
        ax.set_ylabel("Rating (1-5)")
        ax.set_title(title)
    t = probe_table(people, key)
    stat = [mean_ci(t[c]["acc"]) for c in ("stop", "freeze")]
    axes[2].bar([0, 1], [100 * a for a, _ in stat], yerr=[0.0 if np.isnan(h) else 100 * h for _, h in stat], capsize=5, color=[muted, accent])
    axes[2].axhline(50, color=ink, lw=1, ls="--")
    axes[2].text(-0.45, 52, "chance", ha="left", fontsize=13)
    axes[2].set_xticks([0, 1], ["Ordinary\npause", "Pitched\nfreeze"])
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("Correct (%)")
    axes[2].set_title("Probe note: in the chord?")
    fig.suptitle(f"Listening test, {len(people)} listeners (bars: mean, whiskers: 95% CI)", x=0.01, ha="left", fontsize=14)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "outputs" / "listening" / "results")
    ap.add_argument("--key", type=Path, default=ROOT / "outputs" / "listening" / "key.json")
    ap.add_argument("--all-runs", action="store_true", help="同一個人做了兩份題本時兩份都算（預設只算先做的那份）")
    args = ap.parse_args()
    key = json.loads(args.key.read_text(encoding="utf-8"))
    people = read_results(args.results)
    if not people:
        print(f"{args.results} 裡沒有找到結果。把每個人傳回來的那串字各存成一個 .txt 放進去。")
        return
    if not args.all_runs:
        people, dropped = first_runs(people)
        for r in dropped:
            print(f"[note] {r['who'].get('name')} 做了不只一份題本，只算先做的那份（排除 {r['form']} 卷 {r['pid']}）")
    print(report(people, key))
    out = args.results.parent / "listening_results.png"
    figure(people, key, out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
