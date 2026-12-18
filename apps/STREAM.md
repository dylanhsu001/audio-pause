# Audio Pause — 舒適延音演算法與即時播放介面

本部分包含舒適延音演算法（Comfort）、即時串流播放（Streaming）及圖形化操作介面（GUI）。

主要目標是讓使用者能夠即時播放音樂，在指定位置凍結聲音並持續發聲，同時提供音色調整、音高控制及扒譜功能的操作介面。

## 1. 安裝與執行

請先按照專案根目錄的 README.md 建立 Python 環境。

GUI 使用 PyQt5 及 QtMultimedia，建議使用 Python 3.11 和 NumPy 2。

進入專案根目錄後，執行以下指令：

```bash
conda activate audio-pause
conda install -c conda-forge "pyqt=5" "numpy>=2"
```

執行自動化測試：

```bash
python -m pytest -q
```

啟動 GUI：

```bash
python apps/stream.py
```

## 2. 音檔與示範素材

支援 libsndfile 可讀取的 WAV、MP3 音檔，播放時統一轉換為 48 kHz 單聲道訊號。

音檔請自行放置於 `data/clips/`，此資料夾已由 `.gitignore` 排除，請勿將歌曲或私人錄音上傳至 GitHub。

GUI 提供以下示範功能：

| 功能 | 說明 |
|---|---|
| Chord demo | 沒有弦樂示範音檔時，自動產生合成和弦 |
| Strings demo | 使用弦樂片段，展示聲音凍結與延音效果 |
| Vocal demo | 使用人聲片段，展示針對歌聲調整的延音效果 |

若要使用原先的弦樂及人聲示範，請自行將以下檔案放入 `data/clips/`：

- `Strings-12s.wav`
- `Vocal-7s.wav`

未提供示範音檔時，仍可透過 Open file 載入自己的音樂。

## 3. 基本操作

| 功能 | 說明 |
|---|---|
| Open file | 載入音檔 |
| Play / Pause | 一般播放與暫停 |
| Freeze | 凍結目前位置，持續合成並播放當下的聲音 |
| Resume | 結束凍結並接續原曲 |
| Stop | 停止播放並回到起點 |
| -5 s / +5 s | 後退或前進五秒 |
| Volume | 調整整體播放音量 |
| Reconnect audio | 重新連接音訊輸出裝置 |
| Export 5 s | 將目前設定的延音結果輸出為五秒 WAV |

一般 Pause 會停止發聲，Freeze 則會持續產生凍結位置的聲音。

Export 5 s 會依照目前參數重新合成延音，不包含先前拖曳滑桿的操作過程。

### 指定凍結時間

1. 在 Target (s) 輸入希望凍結的時間，單位為秒。
2. 選擇演算法與預設參數。
3. 按下 Freeze at target。
4. 系統會從目標時間前兩秒開始播放，並在指定位置自動凍結。

其他時間控制功能：

- Use position：將目前播放位置填入 Target。
- Go：直接跳至指定時間。
- Stop：停止播放，保留 Target 設定，方便比較不同方法。

### 波形與頻譜顯示

- 上方 Waveform 顯示原始音檔波形。
- 下方 Output Spectrum 顯示目前輸出聲音的頻譜。
- 可使用滑鼠滾輪或 + / - 按鈕縮放波形。
- Fit 可恢復完整音檔的波形範圍。
- 點擊波形可跳至對應的播放位置。

## 4. 凍結方法（Method）

| 方法 | 說明 |
|---|---|
| Sine + Noise | 將訊號分解為正弦與雜訊成分，再分別進行延音合成 |
| Phase Vocoder | 使用頻域分析及相位延續進行聲音凍結 |
| Random Phase | 保留頻譜大小並使用隨機相位重新合成 |
| Waveform Loop | 尋找相似波形片段並循環播放，搭配平滑交疊處理 |

Sine + Noise 為目前主要使用的方法。

Phase Vocoder 和 Random Phase 作為比較基準。

Waveform Loop 為實驗方法，部分素材可能出現明顯的循環感與抖動。

## 5. 舒適延音演算法（Comfort）

舒適延音模式以聽感自然度及長時間聆聽的舒適性為主要目標。

在原本的 Sine + Noise 架構下，加入不同的分析參數、音色調整及即時控制功能。

### Preset

| 預設模式 | 說明 |
|---|---|
| Standard | 一般音樂使用的基本設定 |
| Vocal | 縮短分析時間範圍，改善人聲延音效果 |
| Soft | 將部分正弦能量分散至鄰近頻率，使音色較柔和 |
| Bow | 增加正弦能量的頻率分散程度，模擬弦樂質感 |
| Vivaldi · Low 2 | 針對特定弦樂片段的低頻改善設定 |
| Vivaldi · Bow 4 | 結合特定低頻修正與弦樂音色調整 |

### Transient

| 模式 | 說明 |
|---|---|
| Back | 偵測到暫態時，嘗試往前尋找較穩定的分析位置 |
| Split | 分別處理正弦成分與雜訊成分的分析位置 |
| Off | 直接使用指定時間進行分析 |

Back 模式限制最大回溯時間，避免分析位置與使用者指定的位置相差過遠。

### 即時聲音控制

以下功能可在 Sine + Noise 凍結期間即時調整。

| 控制項 | 功能 |
|---|---|
| Sine level | 正弦成分音量 |
| Noise level | 雜訊成分音量 |
| Sine decay | 正弦成分每秒衰減量（dB/s） |
| Noise decay | 雜訊成分每秒衰減量（dB/s） |
| Pitch | 整體移調，單位為半音 |
| Pitch drift | 音高微擾，單位為 cents |
| Level motion | 各正弦成分的振幅微擾，單位為 dB |
| Reset controls | 恢復預設控制參數 |

微擾動的目的是減少長時間固定頻率及振幅所造成的機械感。

Pitch drift 和 Level motion 的預設值分別為 2 cents 和 1 dB，將兩者設為 0 即可關閉。

### 人聲測試建議設定

在目前的人聲示範片段中，以下設定的主觀聽感較佳：

| 參數 | 設定 |
|---|---|
| Method | Sine + Noise |
| Preset | Vocal |
| Transient | Off |
| Sine level | 100% |
| Noise level | 35% |
| Target | 4.000 s |

降低 Noise level 可以減少部分人工合成雜訊，同時保留一定程度的背景質感。

此設定為特定測試片段的聽感結果，其他歌曲仍可依照實際情況調整。

Reset controls 會將 Noise level 恢復為 100%。

## 6. 扒譜功能整合（Transcription）

GUI 已整合原有的 `apps/transcribe.py`，可直接透過介面指定分析時間。

### 操作方式

1. 使用 Open file 載入音檔。
2. 播放至希望分析的位置並按下 Freeze。
3. 按下 Use position，將目前位置填入 Target。
4. 按下 Transcribe target。
5. 等待背景分析完成。

也可以直接在 Target 輸入希望分析的時間。

### 輸出結果

分析結果會儲存於 `outputs/notes_*/`，包含：

- 音符辨認結果及鍵盤圖（PNG）。
- 保留音高成分的凍結聲音（WAV）。
- 每個辨認音符的獨立聲音（WAV）。
- 程式執行紀錄（run.log）。

扒譜功能以原始音檔及指定時間進行分析，使用原有的扒譜演算法，與 GUI 中的舒適延音參數分開處理。

目前採用背景程序執行離線分析，尚未支援即時麥克風輸入或即時逐音播放。

## 7. 程式架構

| 檔案 | 功能 |
|---|---|
| `apps/stream.py` | GUI 主程式及扒譜功能整合 |
| `apps/comfort.py` | 舒適延音演算法及動態參數控制 |
| `apps/comfort_texture.py` | 音色與正弦能量分布調整 |
| `apps/stream_transport.py` | 播放、定位、凍結及恢復控制 |
| `apps/stream_output.py` | 音訊輸出及背景執行緒 |
| `apps/stream_scope.py` | 波形與頻譜視覺化 |
| `apps/stream_loop.py` | Waveform Loop 實驗方法 |
| `tests/test_stream_*.py` | 相關功能的自動化測試 |

舒適演算法提供以下統一介面：

```python
apps.comfort.comfort_freezer(x, fs, t0)
```

其回傳的物件繼承共用的 `SineNoiseFreezer`，保留原本的分析與合成架構。

GUI 使用獨立的 Qt 音訊工作執行緒處理音訊分析與輸出，並透過緩衝區維持連續播放。

本部分未修改原本共用的 DSP 核心預設值、扒譜模型、訓練資料及評估程式。

## 8. 目前限制

- 目前以 48 kHz 單聲道進行播放與處理。
- 分析及合成時間受到電腦效能與訊號複雜度影響，仍可能發生緩衝不足（Underrun）。
- 部分人聲及複雜音樂在長時間凍結後仍可能產生機械感。
- 各 Preset 的最佳設定會因音樂種類及凍結位置而異。
- Waveform Loop 可能產生重複感及接縫。
- 扒譜功能目前為指定時間點的離線分析。












# Comfort / streaming

Run from the repository root. Use the README environment with Python 3.11 and NumPy 2.
The desktop player additionally uses PyQt5 with QtMultimedia. In the activated
audio-pause environment run the following.

    conda install -c conda-forge "pyqt=5" "numpy>=2"
    python -m pytest -q
    python apps/stream.py

The default demo synthesizes a chord. Local files are optional and must stay
under ignored data/clips/. For the private listening examples place the original
12-second Strings-12s.wav and 7-second Vocal-7s.wav clips there. Never commit recordings.

- Open file loads a WAV or MP3 supported by libsndfile. Playback is 48 kHz mono.
- Freeze sustains the current position. Resume continues. Pause mutes.
- Target (s) and Freeze at target play two seconds of lead-in. Stop unlocks presets.
- Sine + Noise / Vocal, Transient Off, Noise 35% is the listening choice for the
  vocal excerpt at 4.000 s. This is not a universal optimum. Reset returns to 100%.
- Use position copies the playhead to Target. Transcribe target runs the existing
  apps/transcribe.py in a separate process on the original file at that time.
  Look in outputs/notes_*/ for the keyboard PNG, pitched and solo WAVs, and run.log.
  This is offline analysis. No microphone or sample-accurate live pitch preview.
- Export 5 s renders a new hold, not a recording of slider movements.

The shared entry point is apps.comfort.comfort_freezer(x, fs, t0). It inherits
SineNoiseFreezer. The GUI sends controls to a separate Qt output worker.
Analysis occurs in this worker with buffered output, so slow devices can still
underrun. The two reference methods use the team's shared defaults. Waveform Loop
is experimental. No changes to shared defaults, training data, model or evaluation.
