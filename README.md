# Audio Pause

ASAS 2026 期末專題（Topic 3）：音樂按下暫停時，讓那一刻的聲音延續下去。

專題分成三部分，共用同一套分析與合成：

| 部分 | 目標 | 主要檔案 |
|---|---|---|
| 扒譜演算法 | 停在一個和弦上，列出這一刻有哪些音，可以單獨聽其中一個音。精準優先 | `audio_pause/notes.py`、`pitch.py`、`verify.py`、`apps/transcribe.py`、`eval/` |
| 舒適演算法 | 同樣把聲音延續下去，聽起來舒服優先 | `apps/comfort.py`、`comfort_texture.py`，說明在 [apps/STREAM.md](apps/STREAM.md) |
| 串流 | 即時播放，按下暫停就接上凍結的聲音 | `apps/stream.py` 和 `apps/stream_*.py`，說明在 [apps/STREAM.md](apps/STREAM.md) |

**負責舒適和串流的同學請先看** [PROJECT_BRIEF.md](PROJECT_BRIEF.md) 第 0 節的「介面約定」和「串流需要知道的」。

做法是 Sines + Noise（S+N）分解，另外實作隨機相位（Baseline A）和 phase vocoder（Baseline B）當比較基準。

不做樂器分離，也不輸出完整樂譜。所有決定、進度和已知限制都在 [PROJECT_BRIEF.md](PROJECT_BRIEF.md)，第 0 節最新，和後面各節不一致時以第 0 節為準。

## 安裝（只要做一次）

1. 安裝 [Miniforge](https://conda-forge.org/download/)（已經有 Anaconda 或 Miniconda 就不用）。
2. 把專案抓到自己的電腦，見下面的「共同編輯」。
3. 打開 Miniforge Prompt（或 Anaconda Prompt），用 `cd` 切到專案資料夾，執行：

```
conda env create -f environment.yml
conda activate audio-pause
python -m pytest -q
```

最後一行顯示全部 passed 就是裝好了。`environment.yml` 有更新時，執行 `conda env update -f environment.yml` 補裝新套件。之後每次打開新的視窗，都要先執行 `conda activate audio-pause`。

## 使用

音檔不在 GitHub 上（有版權問題），要自己放進 `data/clips/`，wav 和 mp3 都可以。產生的檔案會寫到 `outputs/`。
這兩個資料夾的內容都不會上傳。

下面的 `song.mp3` 和 `86.83`（暫停的秒數）請換成自己的。檔名有空格時要用雙引號包起來。

**扒譜**：列出音名，輸出鍵盤圖、只留音高的凍結聲音，以及每個音單獨的檔。加 `--register` 會另存低、中、高音域。

```
python apps/transcribe.py "data/clips/song.mp3" --t0 86.83 --name song
```

**比較三種凍結方法**：輸出「播到暫停點 → 凍結 → 恢復播放」的 wav。

```
python scripts/render_examples.py "data/clips/song.mp3" --t0 86.83 --method all --pre 3 --post 2 --name song
```

**畫比較圖**：原音、A、B、S+N 的頻譜圖。

```
python scripts/plot_compare.py "data/clips/song.mp3" --t0 86.83 --name song
```

**找適合的暫停點**：替 `data/clips/` 裡的每個檔建議一個聲音穩定的時間。

```
python scripts/suggest_t0.py
```

**評分**：用有標準答案的合成和弦算正確率，不需要音檔。

```
python eval/eval_notes.py
```

也可以用有標註的錄音評分（`--data piano`、`--data guitar`、把兩者混在一起的 `--data mix`，或 20 首完整編曲的 `--data band`）。資料集要自己下載，網址和放置位置寫在 `eval/datasets.py` 開頭。
要看每個音單獨的音量準不準，用 `python eval/eval_solo.py`（需要 BabySlakh 和 PIANO-AUG）。
預設只跑調參數用的那一半；**`--split test` 是保留組，已經用來打最終分數，不要再看著它調參數**。
改了 `pitch.py`、`notes.py` 或 `verify.py` 的線索之後，要用 `python eval/train_verifier.py` 重新訓練（約 15–40 分鐘，看電腦忙不忙）。

其他參數可以在指令後面加 `--help` 查看（`suggest_t0.py` 除外，它只接受資料夾路徑）。

## 聽測

聽測是一個網頁，音檔都嵌在裡面，用瀏覽器打開就能作答，約 10 分鐘。分兩部分：
第一部分把五種凍結方法匿名並排，評「像不像停住那一刻」和「舒不舒服」；
第二部分在音樂停住後接一個單音，問它在不在停住那一刻的聲音裡，比較一般暫停和扒譜凍結。

1. 產生網頁（需要 GuitarSet、BabySlakh 和 `data/clips/` 的三首歌，約 1 分鐘）：

```
python scripts/make_listening_test.py
```

   輸出在 `outputs/listening/`：`listening_test_A.html` 和 `listening_test_B.html`。
2. **題本 A、B 各發給一半的人**（同一題在兩份題本裡是不同條件）。請對方戴耳機、用電腦的瀏覽器打開。
3. 做完後畫面會出現一長串以 `AUDIOPAUSE:` 開頭的字，請對方按「複製結果」貼回來，或下載結果檔傳回來。
4. 每個人的結果各存成一個 `.txt`，放進 `outputs/listening/results/`，然後執行：

```
python eval/analyze_listening.py
```

   會印出各方法的平均分數、兩個條件的正確率和檢定結果，並存一張圖 `outputs/listening/listening_results.png`。
   每個人只做一份題本。同一個人兩份都做了的話，只算先做的那份（第二份的題目都聽過了）；加 `--all-runs` 可以兩份都算。

注意：
- `outputs/listening/key.json` 記錄每個匿名代號是哪個方法、哪個條件，**不要給受試者**；重新產生網頁後代號不變。
- 網頁裡有三首商業歌曲各 4.5 秒的片段，只給受試者聽，**不要放到公開的網路上**。要公開就加 `--public`，只用 CC BY 的素材。
- 手機直接打開別人傳來的 HTML 檔常常不能執行（尤其 iPhone），請用電腦。

## 檔案在哪裡

| 位置 | 內容 |
|---|---|
| `audio_pause/freeze.py` | 三種凍結方法，共用同一個介面 |
| `audio_pause/sinusoidal.py`、`noise.py` | S+N 的正弦和雜訊兩部分 |
| `audio_pause/transient.py` | 停在鼓點等暫態上時的處理 |
| `audio_pause/notes.py` | 把泛音歸組成音，估計調音基準 |
| `audio_pause/verify.py`、`verifier.npz` | 判斷每個候選音是不是真的在響，以及訓練好的模型 |
| `audio_pause/pitch.py` | 扒譜用的凍結設定，低頻改用較長的分析窗 |
| `audio_pause/player.py`、`stft.py` | 播放流程與淡入淡出、STFT 工具 |
| `apps/` | 扒譜助手、舒適演算法、串流播放介面 |
| `scripts/` | 產生比較用的聲音和圖、聽測網頁 |
| `eval/` | 合成和弦題目與評分、聽測結果統計 |
| `tests/` | 自動測試 |

## 共同編輯

用 [GitHub Desktop](https://desktop.github.com/) 就可以，不需要打指令。

第一次：登入後選 File → Clone repository，選 `audio-pause`，再選要放的資料夾。看不到的話，先到信箱接受邀請。

之後每次：

1. **開工前**先按 Fetch origin，出現 Pull origin 就按下去，拿到別人的最新修改。
2. 修改檔案。改到程式的話，執行 `python -m pytest -q` 確認測試都過。
3. 在左下角用一句話寫下改了什麼，按 Commit to main。
4. 按 Push origin 上傳。**只 commit 沒有 push，別人看不到。**

約定：

- 盡量只改自己負責的檔案。`audio_pause/` 裡除了 `notes.py`、`pitch.py`、`verify.py` 都是共用的，要改先在群組說一聲。
- 出現 conflict 時先不要亂按，到群組問。
- 不要上傳歌曲、別人的錄音，或含學號的報告。
- 改變做法或參數時，把決定和理由記到 `PROJECT_BRIEF.md` 第 0 節。
