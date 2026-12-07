# Audio Pause

ASAS 2026 期末專題：暫停時讓聲音延續。用 Sines + Noise 分解凍結暫停那一刻，並和兩個基準（隨機相位、phase vocoder）比較。
完整說明與決定見 `PROJECT_BRIEF.md`（§0 是最新的決定）。

## 環境

```powershell
conda env create -f environment.yml
conda activate audio-pause
```

## 使用

把測試素材（wav）放進 `data/clips/`，輸出會寫到 `outputs/`（兩者都不進 git）。
批次輸出腳本 `scripts/render_examples.py` 在步驟 2（Baseline A）加入。

## 測試

```powershell
python -m pytest -q
```
