# Audio Pause — ASAS 2026 期末專題 Project Brief

> 給 Claude Code 的專案說明。請先讀完整份文件再開始；**§11「待決定事項」的問題請在動工前先問我**。
> 每完成 §9 的一個步驟，請輸出可聽的 wav 給我確認，再進下一步。

---

## 0. 決定與修正（2026-12-07，優先於後面各節）

**§11 的決定**
- 應用方向：不做「鼓繼續播」的選擇性暫停（那需要對 t0 之後持續做音源分離，S+N 會變配角）。改成**凍結後可操控**：暫停後正弦、雜訊各有獨立的音量與衰減，加整體移調。有餘裕再加音名顯示（方向 B）或保留共振峰的移調彈奏（方向 E）。
- 分工：見下面「分工（2026-12-16）」，取代原本「程式全部由 Claude Code 實作」和 §10 的 3 人分工建議。
- Demo：先做離線 wav 比較，有餘裕再做 `sounddevice` 即時播放器（暫定）。
- 立體聲：先只做 mono，介面預留聲道軸（暫定）。
- Proposal：還沒繳或不用繳。
- 專案位置：`D:\ASAS\audio-pause`。外派許可：DeepSeek、Gemini 都可以；自錄人聲、含姓名學號的報告先去掉或先問。

**和 Gemini 討論後的技術修正（2026-12-06，audio-pause-consult）**
- 殘差：不用時域相減。改成頻域遮掉峰值主瓣 → 頻軸中值濾波 → 倒頻譜平滑，得到雜訊包絡。
- 分析窗：正弦分析改用 Blackman-Harris（Hann 旁瓣只有 −31 dB，會抓到假峰），補零 4 倍。主瓣較寬，低音素材 N 用 8192。
- 微擾動：§6.3 的「頻率 < 1%」太大（約 17 cents）。改成 1–3 cents 的整體漂移（維持諧波比），主要靠各 partial 獨立的調幅（0.5–1.5 dB、慢於 3 Hz）。數值是起始值，用耳朵調。
- Baseline A：隨機相位重疊相加會掉約 4 dB（Hann 75% overlap），增益用 $\sqrt{\sum w^2}$ 正規化；三法輸出對齊 RMS 再比較。
- Baseline B：加 identity phase locking，當成公平的強基準。
- 客觀指標：同窗長的 log-spectral distance 對 A 天生有利，另外用 32k 長窗看頻譜（諧波變寬、雜訊變線譜）。
- 聽測：並排的 MUSHRA 式評分，加「播到 t0 就停」當脈絡、「單一 frame 循環」當低錨點。
- 架構：分析結果存成 `FreezeState`（正弦頻率、振幅、相位＋雜訊包絡），分析與合成分開；`render` 有狀態（相位、overlap 尾端）。
- 過渡：進入凍結時振盪器從 t0 量到的相位起跳；恢復播放用約 30 ms 等功率 crossfade。
- 報告用圖：母音的 32k 長窗頻譜四宮格（原音、A、B、S+N）。
- 不做：1x→0x 速度滑桿（方向 D），列為未來工作。

**進度（2026-12-07）**
- 步驟 1–5 完成：骨架、Baseline A、Baseline B（含 identity phase locking）、S+N freeze、比較圖。測試 `python -m pytest -q`。
- 步驟 6 的微擾動完成，預設 2 cents、1 dB（聽過靜止／輕微／較強後選定）。緩慢衰減併到步驟 7；vibrato 循環列為未來工作。
- 步驟 6 的暫態處理完成。三種方法預設都開（`transient=True`，分析避開 onset，相位仍外推到 t0），比較才公平；
  `transient=False` 是不處理，S+N 另有 `transient="split"`（正弦取 t0、雜訊取 onset 之前）。
  使用者在 Avicii 鼓點（87.095 秒）聽過三種後選「往回找」，理由：凍結時持續的低頻、高頻雜訊聽起來吵，
  只留中頻的持續音最舒服。這是聽感上的發現，步驟 7 的操控和步驟 8 的聽測題目要納入（「舒不舒服」和「像不像」可能是兩回事）。
  依此加了試驗參數 `focus_hz=(低, 高)`，只留指定頻段。
- 步驟 7（凍結後可操控：正弦、雜訊各自的音量與衰減、移調）目前只有 `sine_gain`、`noise_gain` 兩個參數。步驟 8（評估）還沒開始。
- S+N 的正弦判斷：峰比周圍（300 Hz 內第 25 百分位數）高 12 dB 就當正弦；較弱的要每個 frame 追得到、振幅穩定、主瓣相似度 ≥ 0.93。
  「相鄰 frame 的相位差符合頻率」分不出正弦和雜訊（白雜訊的峰 87% 會通過），沒有採用；這點可以寫進報告。
- 已知限制：4096 點窗分不開很近的低頻泛音（低音多的素材試 `n_fft=8192`，但有顫音的弦樂會變差）；
  合奏弦樂原音的峰寬約 30 Hz，慢速微擾動補不回來，S+N 聽起來比原音單薄。
- 素材：`data/clips` 是三首商業錄音的 mp3（Avicii、Vivaldi、Yamê），暫停點 86.83／173.61／33.07 秒。
  Yamê 的暫停點只有低音沒有人聲，要換；還缺純語音和自錄或 CC 素材。
- 執行前要 `conda activate audio-pause`（直接呼叫環境裡的 python.exe 會找不到 libsndfile）。

**目的與範圍（2026-12-14 決定，取代上面「凍結後可操控」的應用方向）**
- 目的：**扒譜助手**。停在和弦上，知道這一刻有哪些音、能單獨聽其中一個音。以精準為優先，不是舒適或好聽。
- 不做：樂器分離、完整樂譜。鼓等沒有音高的成分由 S+N 分到雜訊，扒譜時關掉。
- 必做：泛音歸組（正弦 → 音）、音名與鍵盤圖、單獨聽一個音、分音域、關雜訊；
  用有標準答案的素材（合成和弦、不同音色混合、自彈）算每個音的正確率，比較「峰直接當音」和「泛音歸組後」。
- 有餘裕：用立體聲左右音量比把正弦依位置分組。未來工作：一起起音／一起顫音的歸組、接現成的分離模型。
- 原理上的極限要在報告裡量化：八度分不清、五度共用泛音、低音解析度不足。
- 扒譜用的設定和凍結的預設不同：微擾動關、雜訊關、停在暫態上往後取（`ahead`，比較數字見下），這些由應用層設定，不改 Freezer 的預設值。

**分工（2026-12-16）**
- 扒譜演算法：使用者這邊（和 Claude Code）。`notes.py`、`apps/transcribe.py`、`eval/`。以精準為優先。
- 串流：一位同學。把凍結做成即時播放，按下暫停就接上。
- 舒適演算法：一位同學。同樣是凍結，以聽起來舒服為優先。
- 三者共用 `audio_pause/` 的 S+N 分析與合成。扒譜和舒適是同一個分析的兩種設定，串流負責播放兩者。

**介面約定（建議，待三方確認）**
- 每個模式提供一個函式 `(x, fs, t0) -> Freezer`，扒譜的是 `audio_pause/pitch.py` 的 `pitch_freezer`。
  串流只呼叫這個函式和 `Freezer` 的 `render_split(n)`／`render(n)`／`pause_fade`，不必知道裡面怎麼算。
- 舒適演算法先用現有參數調（`sine_gain`、`noise_gain`、`drift_cents`、`am_db`、`focus_hz`、`transient`）；
  參數不夠時在自己的檔案寫 `SineNoiseFreezer` 的子類別。不改 `freeze.py` 的預設值，否則比較圖和既有數字會跟著變。
- 舒適可以從這個聽感發現開始：凍結時持續的低頻、高頻雜訊聽起來吵，只留中頻最舒服（一個人、一首歌，還需要聽測）。
- `freeze.py`、`sinusoidal.py`、`noise.py`、`transient.py`、`player.py` 是共用檔，要改先在群組說。

**串流需要知道的（2026-12-16 在使用者的電腦上量，三首歌、四個暫停點、兩種設定）**
- `render` 可以一小段一小段要：每次 512 點和一次全部產生的結果完全相同。
- 建立 `Freezer` 會做分析，中位數 24–45 ms、最久 61 ms，比一個 512 點區塊（10.7 ms）長，**不能放在音訊 callback 裡**。
  播放檔案時可以把 t0 訂在按下後約 0.1 秒，先在另一個執行緒分析好再接上。
- 產生 512 點通常 0.1–2.5 ms，但偶爾超過 10.7 ms（最久 19 ms），要先在佇列裡存幾個區塊，不能剛好用多少算多少。
- 不需要整首歌：只給 t0 之前 1.5 秒，結果和給整首相同（1 秒不一定夠）。
- 以上是一般凍結的數字。**扒譜的 `pitch_freezer` 加了長窗後比較慢**：建立時中位數 97–265 ms、最久 621 ms，t0 要訂得更晚或先出聲再換。
  它最多用到 t0 之後 0.45 秒的聲音，找下一個 onset 看到 0.7 秒，所以要給 t0 前 1.5 秒、後 0.75 秒。
  四個暫停點有三個和給整首完全相同；停在鼓點上的那個會因為 onset 估計差一點點而略有不同。
  播放檔案沒問題；麥克風即時輸入拿不到未來的聲音，要多等，或改用一般凍結的 `back`。
- 目前只支援 mono。

**扒譜的進度（2026-12-14）**
- 完成：`audio_pause/notes.py`（泛音歸組、調音基準估計）、`apps/transcribe.py`（音名、鍵盤圖、只留正弦的凍結、每個音單獨一個檔、分音域）、
  `eval/chords.py` 與 `eval/eval_notes.py`（174 題合成和弦的評分，可用 `--set`、`--transient` 做消融）。
- 成績（合成素材，只能當上限；12/14 的參數，最新數字見「用有標註的錄音評分」）：歸組後 P 1.00、R 0.97、F1 0.98、全對 95%；每個峰直接當音的 P 只有 0.12。
- 停在鼓點上的分析方式（F1，鼓點前後和弦不變／鼓點同時換和弦）：不處理 0.90／0.14，往回找 0.95／0.27，
  分開處理（正弦取 t0）0.83／0.23，往後取（ahead）0.99／0.95。扒譜用 ahead；「分開處理」兩種情況都輸給往回找。（2026-12-16 重跑，四種都用 4096 點窗、`octave_db=5`；參數是在同一批合成題上調的，沒有保留題，分數偏樂觀。）
- 和 Gemini 討論（audio-pause-notes-consult）後採納：階數最大公因數為 1、能量門檻當停止條件、八度的偶數階檢查、
  容許誤差收緊到 12 cents、暫態往後取、同音合併、調音基準。不採納：缺泛音懲罰（消融顯示會打壞只有奇數泛音的音色）、
  改用稀疏 NNLS（現有做法已達標，時間不夠）。
- 真實音樂暴露的問題：根音位置的大三和弦，和弦音剛好都落在低音的泛音上，會被併成一個低音。
  對策是容許誤差收緊（平均律大三度比第 5 泛音高 14 cents）加上「泛音不該比前兩個強 6 dB 以上」；
  代價是人聲母音這類有共振峰的聲音可能多報音，還沒在真實素材上驗證。
- 還沒做：低音用長窗（450 Hz 以下 8192 或 16384 點）、音名類別（不分八度）的指標、更接近真實的素材（殘響、自彈錄音）、
  聽測（Gemini 建議用「探針音」：播凍結音後接一個單音，問它在不在和弦裡，不需要樂理）、立體聲位置分組。

**用有標註的錄音評分（2026-12-16）**
- 使用者手上沒有樂器，改用公開資料集（都是 CC BY 4.0，報告要引用）：GuitarSet（真人木吉他）、
  PIANO-AUG（鋼琴音源外掛，沒有殘響，不是真實錄音）。出題規則和分組見 `eval/datasets.py`。
- 分成 dev（調參數）和 test（保留，定案後才跑）。吉他照演奏者分，鋼琴照最低音的奇偶分。到目前為止 test 沒有跑過。
- 鋼琴 dev 的基準（869 題，現行參數，4096 點窗，暫停在和弦穩定時）：P 0.55、R 0.58、F1 0.57、全對 34%；
  不分八度的 F1 是 0.77。剛彈下去 0.05 秒暫停時 F1 0.54。每個峰直接當音的 F1 是 0.23。
  照題目的最低音分：E3 以上 0.89，E2–D#3 0.43，E2 以下 0.11。合成題的 0.98 高估了很多，合成題低音太少。
- 原因是窗太短：4096 點的 Blackman-Harris 主瓣寬約 86 Hz，低音的泛音間隔比它小就分不開。
  MIDI 60 以上的音 96% 以上找得到基音，MIDI 48–53 剩 67%，36–41 剩 22%。
- 初步試驗（dev 的三分之一，290 題，只改窗長）：4096 → 8192 → 16384 點，整體 F1 0.55 → 0.67 → 0.72，
  E2–D#3 0.38 → 0.72 → 0.74，E2 以下 0.09 → 0.28 → 0.44，E3 以上 0.88 → 0.89 → 0.90。
  代價：16384 點要約 0.5 秒的穩定聲音，剛換和弦就暫停、或有顫音的弦樂可能變差，還沒驗證。
- 窗加長後剩下的錯以多報為主（P 0.65、R 0.80）；E3 以上（4096 點窗）的多報有九成和真正的音差整數個八度。

**扒譜的改進（2026-12-16，以下都是 dev，test 還沒跑）**
- 改了兩件事：1 kHz 以下改用「放得進前後兩個 onset 之間的最長窗」（6144–16384 點，`audio_pause/pitch.py`）；
  八度檢查的門檻 `octave_db` 從 5 提高到 12。

| dev 的 F1（音名不分八度） | 改之前 | 改之後 |
|---|---|---|
| 吉他，和弦穩定時（322 題） | 0.72（0.88） | 0.76（0.88） |
| 吉他，剛彈下去 0.05 秒（322 題） | 0.68（0.85） | 0.77（0.89） |
| 鋼琴，和弦穩定時（869 題） | 0.57（0.77） | 0.81（0.90） |
| 鋼琴，剛彈下去 0.05 秒（869 題） | 0.54（0.78） | 0.80（0.90） |
| 合成題（174 題） | 0.98（1.00） | 0.97（0.99） |

- 整題全對：吉他 15% → 25%，鋼琴 34% → 51%。鋼琴 E2–D#3 的 F1 0.43 → 0.85，E2 以下 0.11 → 0.59。
- 窗長固定 16384 點時吉他反而變差（0.718 → 0.706，窗跨過下一次撥弦），所以要自動挑長度。
- `octave_db` 的代價：合成題的八度從 0.95 掉到 0.85。整個關掉八度檢查，真實題的分數幾乎一樣（四組平均 0.768 對 0.770，用 dev 的一半題目量），
  也就是說「偶數階泛音突出就是有高八度」這個線索在真實樂器上幾乎沒有用。可以寫進報告。
- 其他歸組參數（`rise_db`、`tol_cents`、`max_harm`、`power`、`missing_penalty`）單獨調都沒有明顯幫助。
- 剩下的漏音原本以為是「低音把和弦音當成自己的泛音吃掉」，逐一查過後發現不是主因，見下。

**候選＋驗證（2026-12-16，扒譜現在用的方法，`audio_pause/verify.py`）**
- 吉他 dev 漏掉 363 個音的原因：音較小聲、被「能量占比低於 3% 就停」擋掉 125；基音被算進低八度的音 100；
  基音沒量到只有泛音 52；基音在但沒被當候選 42；被算進其他音程的低音只有 13；其餘 31 幾乎沒有能量。
- 做法：先寬鬆列出候選（涵蓋 95% 以上的正確音，每題約 30 個），每個候選算 13 個線索
  （基音與泛音的音量、泛音有幾個在、比低音的相鄰泛音高多少、像不像低八度音的泛音、音域、偏離半音幾 cents 等），
  交給 150 棵小決策樹（gradient boosting）判斷。用 dev 的 2382 題、約 7.2 萬個候選訓練，吉他和鋼琴權重相同。
- 選方法時比過（dev 的交叉驗證，四組平均 F1）：原本 0.774；logistic regression 0.78，加第二輪 0.80；決策樹 0.825。
  決策樹再加第二輪和更多八度線索沒有更好，所以用最簡單的那個。（這一步鋼琴只用三分之一的題目。）
- 鋼琴的交叉驗證依和弦種類分組，測試的和弦種類完全沒訓練過，分數沒有下降，代表不是在背和弦。
- Gemini 討論（audio-pause-grouping-consult）：採納「依和弦種類驗證」「吉他鋼琴權重 1:1」「八度看前三個泛音」
  「1.5 倍頻要 0.5 倍頻也在才算」；後兩項做了但沒有更好，最後沒用。沒採納「只修補 find_notes」，沒有實測支持。

**保留組的最終分數（2026-12-16，方法先 commit 定案（`6dc9f63`）再跑，只跑一次）**

| F1（整題全對） | 最初版本 | 加長窗、調八度門檻 | 加候選＋驗證（最終） | 最終，不分八度 |
|---|---|---|---|---|
| 吉他，和弦穩定時（316 題） | 0.68（9%） | 0.75（24%） | **0.80（29%）** | 0.89 |
| 吉他，剛彈下去 0.05 秒（316 題） | 0.66（5%） | 0.79（28%） | **0.84（34%）** | 0.93 |
| 鋼琴，和弦穩定時（885 題） | 0.55（35%） | 0.78（46%） | **0.84（64%）** | 0.90 |
| 鋼琴，剛彈下去 0.05 秒（885 題） | 0.54（34%） | 0.78（47%） | **0.85（67%）** | 0.90 |

- 最終版的 P／R：吉他 0.85／0.76 和 0.87／0.82，鋼琴 0.84／0.85 和 0.84／0.86。每個峰直接當音的 F1 是吉他 0.31、0.28，鋼琴 0.22、0.18。
- 鋼琴依最低音分（和弦穩定時）：E3 以上 0.95，E2–D#3 0.91，E2 以下 0.65。純八度疊音只有 0.64，是剩下最難的。
- 保留組的限制：吉他六個人彈同一批曲目，測的是沒聽過的演奏者，不是沒聽過的曲子；鋼琴是同一個音源、同樣的和弦種類，只是根音不同，
  而且不是真實錄音。兩者都是單一樂器，**沒有測過有鼓、人聲、多種樂器的混音**。
- 混音的反例：Avicii 86.83 秒只列出 D2 A3 B3，沒有 F#4，但 F#4 在頻譜裡幾乎是最強的峰（-2 dB）。
  低音 D2 的第 3–6 泛音剛好是 A3、D4、F#4、A4，單看一瞬間的頻譜，「一個泛音很亮的 D2」和「D2 上面疊 D 大三和弦」很難分開。
  模型只看過吉他和鋼琴，傾向前者。可能的出路：立體聲左右位置分組、看音是不是同時開始。這首歌沒有標準答案，哪個對要用耳朵確認。
- 找音名另外要 50–360 ms，播放凍結的聲音不需要等它。

**混音（2026-12-17，現在的版本，`faf3a69` 定案後才跑保留組）**
- 立體聲分組沒有做：Avicii 的 A3、F#4、A4 和低音 D2 一樣都接近中央，靠左右分不開。
- 改用時間：泛音不會比基音早出現。Avicii 暫停前 0.6 秒，D2 比現在小 58 dB（還沒響），D4、F#4、A4 卻已經和現在差不多大聲，所以它們是獨立的音。
  做成兩個線索（`verify.py` 的 `Past`）：往前看 1 秒，「它在而低音還不在」的證據有多強，以及它之前的音量。
- 混音題（`--data mix`）：真人吉他＋暫停前 0.15–0.8 秒才進來的鋼琴低音或和弦（挑有共同音名的，泛音才會重疊）＋七成有合成的鼓。
  是自己混的，不是真實編曲，也沒有人聲。

| 保留組 F1（整題全對） | 上一版 | 現在 |
|---|---|---|
| 混音，和弦穩定時（234 題） | 0.73（5%） | **0.77（11%）** |
| 混音，剛彈下去 0.05 秒（233 題） | 0.75（7%） | **0.80（14%）** |
| 吉他，兩種情況 | 0.80、0.84 | 0.81、0.84 |
| 鋼琴，兩種情況 | 0.84、0.85 | 0.83、0.82 |

- 混音不分八度的 F1 是 0.90 和 0.93；P 約 0.87，R 0.70 和 0.73，仍以漏音為主。
- 吉他和鋼琴的保留組這是第二次跑（第一次是上一版），沒有拿它調任何東西。鋼琴下降是因為訓練題加了混音，換取混音的進步。
- 消融（dev 交叉驗證，門檻 0.45）：時間線索讓混音 0.787 → 0.807、0.798 → 0.820，吉他略降 0.007 和 0.013，鋼琴幾乎不變。
  混音進步的另一部分來自用混音題訓練。
- Avicii 86.83 秒：從 D2 A3 B3 變成 D2 A3 B3 D4 A4，**仍然沒有 F#4**（機率 0.14）。時間證據很強，但訓練題裡同樣是「第 5 泛音」的情況只有 13 題，
  其中約一半是真的音。沒有為這一首歌去調。

## 1. 課程與繳交資訊

- 課程：Analysis and Synthesis of Audio Signals (ASAS)，清華大學電機系，劉奕汶老師
- 題目：老師建議題目 Topic 3「Audio Pause」
- 分組：2–3 人（建議 3 人），不接受個人專題
- **期末報告：2026/12/23（三）課堂口頭報告**
- 配分：期末專題佔總成績 20%（口頭報告 10%、書面報告 10%）
- 撰寫本文件時為 12/6，距離報告約 2.5 週 → 範圍要收斂，先求核心可聽、再加應用

## 2. 題目原始描述（老師簡報）

> **Idea:** When we pause a video, the picture stays still. However, when we pause an audio, the sound just stops. Can we make the sound sustain instead?
>
> **Suggestions:** Use Sine + Noise decomposition to sustain the sinusoidal part and the stationary noise part. Think of this as if we slow down the sound indefinitely.

## 3. 背景與定位

- **理論基礎**：Spectral Modeling Synthesis（SMS，Serra & Smith 1990）的 deterministic + stochastic 分解。
  - Sines + Noise (S+N)：用濾波過的雜訊取代大量正弦，表示類雜訊成分。
  - Sines + Noise + Transients (S+N+T)：再加入獨立的暫態模型。
- **現有類似效果**（都用在音樂創作，且都是「整段頻譜一起凍結」）：
  - Electro-Harmonix Freeze 吉他效果器：踩下踏板讓音符/和弦無限延音。
  - Ableton Live 11 的 Spectral Time（Freeze 區塊），常用來把瞬間延長成 pad / drone。
- **我們的差異化**：因為有正弦 / 雜訊 /（暫態）分解，可以對不同成分做不同處理——保持相干 vs 隨機化、選擇性凍結、把正弦成分轉成音名……
  報告必須能回答：**「為什麼不直接用現成的 spectral freeze？」**

## 4. 研究問題

**主問題**：哪些成分需要保持相位相干、哪些需要隨機化，才能讓定格的聲音既像暫停那一刻，又不顯得機械？

子問題：
1. 暫停點落在暫態（鼓聲、子音起始）或靜音上時要怎麼處理？
2. 完全靜止 vs 加入微小隨機擾動 / 保留 vibrato，哪種聽起來更自然？
3. S+N 分解相對於簡單基準（§6.2 的 A、B）的優勢，在哪類素材最明顯？

## 5. 應用方向（尚未決定，見 §11）

核心引擎（§6）共用；應用層挑 1 個（最多 2 個）。

| 代號 | 方向 | 說明 | 評估方式 |
|---|---|---|---|
| **A** ⭐ | 選擇性暫停 | 只凍結和聲（正弦），鼓/節奏（雜訊 + 暫態）照常播放；或反過來節奏停、人聲繼續。分解本身就是功能，DJ / 現場表演可用 | 聽測 |
| **B** ⭐ | 扒譜 / 練琴助手 | 停在和弦上讓它持續響，邊聽邊在樂器上找音；再把凍結的正弦成分轉成音名顯示在鍵盤上。注意多聲部時泛音會被誤判成音符 | 音名/和弦正確率 + 使用者試用 |
| **C** | 封包遺失補償（PLC） | 通話掉封包 = 幾十毫秒的被迫暫停。Interspeech 2022 Audio Deep PLC Challenge（Microsoft）有真實封包遺失紀錄的資料集與 PLCMOS 指標。比較：填靜音 / 重複上一包 / S+N 延續 | PLCMOS、MOS，最容易量化 |
| **D** | 1x → 0x 速度滑桿 | 暫停 = 播放速度 0 的極限。可用於影片慢動作配音、剪輯時拖曳時間軸的聲音回饋 | 聽測 |
| **E** | 把暫停瞬間變成樂器 | 凍結的正弦成分整體移調，用鍵盤彈出「那一刻音色」的旋律/和弦（加法合成） | demo 為主 |

建議：兼顧有趣與好評估 → **A 或 B**（兩者都必須有分解才做得到）；想走工程路線 → **C**。

## 6. 系統設計

### 6.1 核心流程

```
輸入：音檔 x、取樣率 fs、暫停時間 t0
  │
  ├─ 分析：取 t0 之前約 100–200 ms 的多個 STFT frame（避免只用單一 frame）
  │    ├─ 正弦：peak picking + 拋物線內插（dB magnitude）→ 跨 frame 匹配/平均 → {f_k, a_k}
  │    ├─ 殘差：原訊號 − 正弦重建 → 平滑頻譜包絡（cepstral smoothing 或分頻帶能量）
  │    └─ 暫態檢查：若 t0 附近有 onset，往前找最近的穩態片段再分析
  │
  ├─ 合成（無限長、串流式 block-based）
  │    ├─ 正弦：oscillator bank，固定 f/a，相位連續（可選：微擾動 / vibrato 循環）
  │    └─ 雜訊：每 frame 新的隨機相位 × 包絡，Hann 窗 75% overlap-add → 不會聽出循環
  │
  └─ 過渡：暫停 / 恢復各做 20–50 ms crossfade；可選「緩慢衰減」模式（像延音踏板）
```

### 6.2 比較的三種方法

| 方法 | 做法 | 預期特性 |
|---|---|---|
| **Baseline A**：random-phase freeze | 取 t0 的 magnitude spectrum，每 frame 配新的隨機相位重複合成（Paulstretch 式） | 最簡單；音調成分會糊成閃爍的雜訊感 |
| **Baseline B**：phase-vocoder freeze | magnitude 固定，相位依各 bin 頻率（或 instantaneous frequency）持續前進 | 音調較乾淨，但可能有金屬感 / phasiness |
| **Proposed**：S+N freeze | 正弦用 oscillator（相位連續）；雜訊用包絡 + 隨機相位 | 目標：音調乾淨、雜訊自然、無循環感 |

三者請用同一個介面（§8），方便批次輸出比較。

### 6.3 建議起始參數（需實驗調整）

- fs：44.1 kHz 或 48 kHz；**先做 mono，再擴充 stereo**
- 分析窗：Hann 或 Blackman-Harris，N = 4096（約 93 ms @44.1k），低音多的素材可加長；hop = N/4
- Peak 門檻：相對最大峰 −60 dB 起跳；最多保留 60–100 個峰
- 微擾動：頻率 < 1%、振幅數 dB、調變率 < 5 Hz 的平滑隨機訊號（低通濾波雜訊）
- Vibrato 保留：擷取 t0 前 0.5–1 s 的 partial 軌跡循環播放，或參考 order-2 sinusoidal modeling（Marchand & Raspaud）
- 立體聲：正弦相位左右一致；雜訊若左右各自獨立隨機，聲像會變寬 → 做成選項並在報告中討論

### 6.4 邊界情況

- 停在靜音 → 輸出靜音，或往前找最近的非靜音片段（設計選擇，需決定）
- 停在暫態 / 爆破音 → 往回找穩態片段
- 多聲部音樂 → 峰值很多、相近的峰可能合併
- 鋼琴等本身會衰減的聲音 → 凍結在衰減中的某一點，是否要模擬自然衰減？
- 錄音本身的殘響 → 會被分到正弦或雜訊，觀察其影響

## 7. 實驗與評估

**測試素材**（每類 1–2 段，5–10 秒；優先使用自錄或 CC 授權素材）：
- 獨唱人聲
- 有 vibrato 的弦樂
- 鋼琴
- 多聲部流行歌
- 語音：分別停在母音 / 擦音 / 爆破音
- 環境聲

**主觀評估**：找同學聽測（10 人以上），3 種方法 × 各素材，分別評分：
1. 自然度
2. 像不像暫停的那一刻

（1–5 分 MOS 或 MUSHRA-like；若做微擾動，可作為額外變因）

**客觀評估**：
- 定格輸出的長時平均頻譜 vs 暫停點頻譜的距離（log-spectral distance）
- 是否有可察覺的循環（例如包絡的自相關）
- 運算量：產生 1 秒輸出所需時間（能否即時）

**應用專屬**：C → PLCMOS / 與資料集基準比較；B → 音名正確率。

## 8. 技術棧與專案結構

- 開發環境：Windows 筆電，已安裝 Anaconda / miniconda → 使用 conda env
- Python 3.10+：`numpy`, `scipy`, `soundfile`, `librosa`（STFT / onset 偵測）, `matplotlib`
- Demo：`sounddevice`（即時播放器）或 Gradio / Streamlit（網頁 demo），待 §11 決定

```
audio-pause/
├─ README.md
├─ PROJECT_BRIEF.md          # 本文件
├─ environment.yml
├─ .gitignore                # 排除 data/、outputs/
├─ audio_pause/
│  ├─ __init__.py
│  ├─ stft.py                # 窗函數、STFT / ISTFT、overlap-add 工具
│  ├─ sinusoidal.py          # peak picking、拋物線內插、partial 匹配、oscillator bank
│  ├─ noise.py               # 殘差、頻譜包絡、雜訊合成
│  ├─ transient.py           # onset / 暫態偵測、穩態片段搜尋
│  ├─ freeze.py              # Baseline A / B / S+N，統一介面
│  └─ player.py              # 串流式播放：play / pause(freeze) / resume + crossfade
├─ apps/                     # 應用層（依 §5 選定方向）
├─ scripts/
│  ├─ render_examples.py     # 批次輸出：每個素材 × 每種方法
│  └─ make_listening_test.py # 產生聽測題目（隨機順序、匿名檔名）
├─ eval/                     # 客觀指標、聽測結果分析
├─ data/clips/               # 測試素材（不進 git）
├─ outputs/                  # 輸出 wav / 圖（不進 git）
└─ tests/
```

統一介面建議：

```python
class Freezer:
    def __init__(self, x: np.ndarray, fs: int, t0: float, **params):
        """在 t0 附近做分析，建立要凍結的模型。"""

    def render(self, n_samples: int) -> np.ndarray:
        """串流式產生接下來 n_samples 個樣本；可無限次呼叫。"""

# 實作：RandomPhaseFreezer (A)、PhaseVocoderFreezer (B)、SineNoiseFreezer (Proposed)
```

## 9. 給 Claude Code 的第一批任務（依序）

1. **專案骨架**：建立 §8 的結構、`environment.yml`、`.gitignore`、README。
2. **Baseline A**：實作 random-phase freeze；`scripts/render_examples.py` 能對一個 wav、給定 t0 輸出「原音播到 t0 → 凍結 5 秒 → 恢復播放」的 wav。
   - 驗收：暫停 / 恢復處無爆音（crossfade 正確）；凍結段的長時頻譜與 t0 頻譜接近。
3. **Baseline B**：實作 phase-vocoder freeze，同樣輸出比較 wav。
4. **S+N freeze**：實作 `sinusoidal.py` + `noise.py`。
   - 單元測試：合成訊號（例如 440 Hz + 880 Hz 正弦 + 白雜訊），檢查估到的頻率誤差 < 1 Hz、雜訊包絡大致平坦。
5. **比較圖**：原音 / A / B / S+N 的頻譜圖並排，存到 `outputs/`。
6. **進階選項**：暫態處理、微擾動、vibrato 循環、緩慢衰減模式。
7. **應用層 + demo**：依 §11 決定的方向實作。
8. **評估**：聽測素材產生腳本、客觀指標、結果分析圖表。

## 10. 時程（12/6 → 12/23）

| 日期 | 工作 |
|---|---|
| 12/6–12/9 | 專案骨架、Baseline A / B、收集素材；**決定應用方向** |
| 12/10–12/14 | S+N freeze 離線版、暫態處理、微擾動 |
| 12/15–12/17 | 應用層 + 互動 demo |
| 12/18–12/20 | 聽測 + 客觀指標 |
| 12/20–12/22 | 書面報告、投影片、demo 彩排 |
| **12/23（三）** | **課堂報告** |

**3 人分工建議**：
- 成員 1：正弦分析與合成（`sinusoidal.py`）
- 成員 2：雜訊與暫態（`noise.py`、`transient.py`）
- 成員 3：播放器介面、應用層、聽測與評估

## 11. 待決定事項（動工前請先跟我確認）

- [ ] 應用方向：A / B / C / D / E 選哪個？（目前傾向 A 或 B）
- [ ] 組員與分工
- [ ] Demo 形式：離線 wav 比較 / Python 即時播放器 / 網頁
- [ ] 是否處理立體聲
- [ ] Proposal 是否已繳交、老師有無回饋

## 12. 參考資料

**Sines + Noise / SMS**
- X. Serra & J. O. Smith, "Spectral Modeling Synthesis: A Sound Analysis/Synthesis Based on a Deterministic plus Stochastic Decomposition," *Computer Music Journal* 14(4), 1990.
- SMS Tools（UPF MTG）：https://www.upf.edu/web/mtg/sms-tools
- J. O. Smith, *Spectral Audio Signal Processing* — Spectral Modeling Synthesis：https://ccrma.stanford.edu/~jos/sasp/Spectral_Modeling_Synthesis.html
- D. Ellis, Sinewave and Sinusoid+Noise Analysis/Synthesis in Matlab：https://www.ee.columbia.edu/~dpwe/LabROSA/matlab/sinemodel/
- T. Virtanen, *Audio Signal Modeling with Sinusoids plus Noise*（MSc thesis）：https://homepages.tuni.fi/tuomas.virtanen/papers/MScThesis.pdf

**時間拉伸 / 凍結**
- S. Marchand & M. Raspaud, "Enhanced Time-Stretching Using Order-2 Sinusoidal Modeling," DAFx 2004：https://dafx.de/paper-archive/2004/P_076.PDF
- "Noise Morphing for Audio Time Stretching"（arXiv 2312.14586，文中整理了 Paulstretch、S+T+N 等極端時間拉伸文獻）：https://arxiv.org/abs/2312.14586
- L. Fierro, A. Wright, V. Välimäki, M. Hämäläinen, "Extreme audio time stretching using neural synthesis," ICASSP 2023.

**封包遺失補償（方向 C）**
- L. Diener et al., "INTERSPEECH 2022 Audio Deep Packet Loss Concealment Challenge"：https://arxiv.org/abs/2204.05222
- 資料集：https://github.com/microsoft/PLC-Challenge

**現有 freeze 效果（定位比較用）**
- Ableton Live 11 Spectral Time：https://www.ableton.com/en/blog/spectral-sound-a-look-at-live-11s-new-spectral-devices/
- Electro-Harmonix Freeze（Sound On Sound 評測）：https://www.soundonsound.com/reviews/electro-harmonix-freeze
