# studio：JetBot 網頁工作室

在車上（或 PC 上）開一個網頁，像 Jupyter 一樣用瀏覽器連進來：輸入密碼登入 → 選任務 → 調參數 → 啟動 → 看即時畫面。

- **只在區網使用**（沒有 HTTPS）。不要把 port 開到外網。
- 網頁行程（tornado）不載入 torch；每個任務在自己的「任務行程」（runner）裡跑，只有它碰相機和馬達。網路再塞也只影響網頁行程。

```
瀏覽器 ──HTTP / WebSocket──► 網頁行程（tornado，python3 -m studio）
                               │ 127.0.0.1 TCP（JSON 標頭 + JPEG）
                               ▼
                           任務行程（python3 -m studio.runner）：相機、推論、控制、馬達
```

實作入口見 [Code Map](CODE_MAP.md)。

## 頁面

- **首頁**：任務清單（開發中的任務灰色顯示）、目前執行中的任務、背景工作（訓練、TRT 轉換）、硬碟配額。上方一直顯示 CPU／GPU／RAM／硬碟，資源不足時出現黃色警告。
- **任務頁**：左邊即時畫面＋啟動／停止，右邊參數表單＋preset（載入／另存／刪除），下面即時狀態和事件紀錄。
- **緊急停止**：每一頁右上角都有紅色按鈕，快捷鍵是**空白鍵**（在輸入框裡打字時不算）。

## 安全機制

登入依連線來源 IP 計算 5 分鐘內的失敗次數。第 5 次失敗回傳 HTTP 429 和 `Retry-After`，60 秒後可重試。成功登入清除該來源的失敗紀錄。限速狀態存於 Studio 行程記憶體，重啟會重置。反向代理部署時，Studio 會依實際連線 IP 計數，若多個使用者共用代理來源，應在可信代理層按原始來源 IP 限速。失敗與開始冷卻會寫入日誌，登入表單內容不寫入。


| 狀況 | 結果 |
|---|---|
| 按緊急停止／空白鍵 | 馬上停馬達（測試：0.05 秒） |
| 所有開著的任務頁都沒有回應超過「斷線容忍時間」（關掉分頁、Wi-Fi 斷線、網頁行程卡住） | 停馬達。預設 **5 秒**（使用者決定：短暫的 Wi-Fi 不穩不要讓循線的車停下來）；手動駕駛時可以調短，最短 0.3 秒。測試：設 0.3 秒時 0.55 秒停車 |
| 沒有任何頁面在回應時要開動 | 拒絕（`link_down`） |
| 網頁行程當掉／被 kill | 任務行程的連線斷掉 → 馬上停馬達並結束（測試：0.15~0.65 秒） |
| 任務行程當掉／被 kill | 網頁行程在 0.25 秒內發現，車上會執行 `python3 -m studio.motor_guard` 直接透過 I2C 停馬達（**還沒在實機測過**） |
| 任務行程收到 SIGTERM／Ctrl-C | 先停馬達再結束 |

頁面每 0.1 秒送一次心跳；網頁行程只在最近 0.3 秒內有頁面心跳時，才轉送心跳給任務行程；只有任務行程套用「斷線容忍時間」（兩邊都套的話時間會加倍，測試時發現並修正）。

## 影像串流（不排隊）

- 任務行程只保留最新一筆畫面（`LatestSlot`）。
- 網頁行程只在**有瀏覽器準備好**時才向任務行程要下一張；瀏覽器**顯示完**這張並回 `ack` 之後，才會收到下一張。網路慢 → FPS 變低，但畫面永遠是最新的，不會越積越多。
- JPEG 品質依來回時間自動調整：超過 0.5 秒降 10（最低 30），低於 0.15 秒升 5（最高 85）。
- 測試：不回 ack 時 1.5 秒內不會收到第二張；回 ack 之後馬上收到最新的一張（中間的都跳過）。

## 資源與配額（Jetson Nano 4 GB）

`studio/config.py` 的 `BUDGET_MB`：

| 項目 | 預算 |
|---|---|
| 模型（`project4/models`、`models_trt`、`$STUDIO_HOME/models/p6_drive`） | 600 MB |
| 資料集與錄影（`~/.studio/recordings` + `project4/runs`） | 2000 MB |
| 地圖（M4） | 300 MB |
| 日誌（伺服器日誌每檔 1 MB × 5 輪替、任務行程日誌、工作日誌） | 100 MB |
| 硬碟保留空間 | 700 MB |
| RAM 警告門檻（可用記憶體） | 500 MB |
| 網頁行程 RAM | 150 MB |
| 任務行程 RAM | 1500 MB |

- 同時只能有一個任務使用相機和馬達；第二個任務會被拒絕並顯示原因。
- 背景工作（訓練、TRT 轉換）一次一個，排隊執行；TRT 轉換需要 GPU 和大部分 RAM，有任務在跑時會等。工作的紀錄在 `~/.studio/jobs/<id>/`，關掉瀏覽器不影響；伺服器重開時正在跑的工作會標成「中斷」。

## Project 6

操作與程式入口見 [Project 6 Studio](../../project6/doc/PROJECT6_STUDIO.md)。Project 6 的 TensorRT 與 Project 4 的模型庫各自使用對應格式。

## 任務：車道線跟隨（`lane_follow`）

把 `project4` 包成網頁，程式都是從 `project4/` 匯入的，沒有複製。

| 頁面 | 在哪裡用 | 內容 |
|---|---|---|
| 任務頁 `/task/lane_follow`（行駛） | 車（電腦上用 PyTorch 模型＋假馬達也能看） | 選模型 → 載入時 sanity 比對 → 即時畫面（綠點、轉向條）→ 開始行駛／停止、錄製 CSV、推論速度比較；右邊是 `live_demo` 的全部控制選項（⚡ 可在行駛中改）；控制週期 p50／p95 和各段耗時 |
| `/lane/datasets` | 電腦 | `project4/data` 底下的資料集（單一資料夾或 train/validation/test）、張數、縮圖（綠點＝標籤）、切換「車道線標示後」、檢查壞檔 |
| `/lane/training` | 電腦（車上會被拒絕） | 表單對應 `train.py` 的每個選項（預設值和 `train.py`／各網路 `DEFAULTS` 相同，有測試檢查）；背景執行、即時 loss 曲線（val px）、進度和剩餘時間、取消；GPU 記憶體不足時自動把 batch 減半重試（最多 3 次） |
| `/lane/models` | 兩邊 | `models/`、`models_trt/` 的模型與 `.json`（val／test 誤差、sanity、TRT 比對結果與延遲）、勾兩個並排比較、下載、上傳、刪除；車上可以「轉 TensorRT」（背景工作，有任務在跑時會等） |

模型從電腦到車上：電腦的模型庫按「下載」（`.pth` 和 `.json`），到車上的模型庫「上傳」，再按「轉 TensorRT」。

行駛頁的模型資料夾預設「自動」：車上用 `models_trt/`（和 `live_demo` 一樣只用 TRT），電腦上用 `models/`。資料夾位置可以在 `config.json` 用 `lane_data_dir`、`lane_models_dir`、`lane_trt_dir` 改。

## 任務：避障＋點選目標前進（`navigate`）

- 在畫面上**點一下**設定目標（換算座標時用圖片實際顯示的大小和位置）；追蹤器（模板比對）每幀找到目標，追丟就停車。
- 空地估計不用模型：起步時正前方那一塊當作地板，學它的顏色；畫面下半部分成 N 個扇區，每個扇區算出「可以往前走多遠」（畫面上的半透明色塊）。白膠帶算地板。
- 規劃：目標所在的扇區夠空就往目標走，不夠就往最近的空扇區繞；**正前方太近（預設 15 cm）或任何扇區近於 8 cm 就停車**（最後一道保護，不依賴模型）。距離用相機模型換算成公尺（需要正確的相機高度、傾角、視角）：這顆廣角往下的相機，畫面下方 40% 只看得到車前幾公分，所以不能用「畫面比例」當距離。輸出和車道線模型一樣是一個目標點，所以直接交給 `project4/control.py`。目標夠低（靠近車子）就算到達。
- 標註（互動式模仿學習）：每次點選＝`xy_<x>_<y>_<id>.jpg`（和 dataset_xy 同格式，`train.py` 可以直接用）、緊急停止＝「前方有障礙」、沒人介入的行駛畫面＝「正常行駛」（每秒最多一張）。存在 `~/.studio/recordings/navigate/`，有配額。
- 學習版：下載標註 zip → 電腦上解壓到 `project4/data/` → 訓練頁選 `navigate_labels/xy` → 轉 TRT → 在任務頁載入、模式切成學習版。停車規則仍然有效。
- 為什麼不用深度模型：見 `tasks/navigate/SPIKE.md`（Nano 4 GB 的 RAM／GPU 要留給控制模型；地板比對在 CPU 上每幀幾毫秒）。

## 任務：目標物搜尋＋3D 地圖（`search`）

1. **登錄目標物**：任務頁「目標物登錄」上傳 1~10 張不同角度的照片。每張會算 ORB 特徵點，太少（素色、反光）會標「難辨識」；兩張以上會互相檢查（用其他照片能不能認出這一張）。
2. **開始搜尋**：車子用前沿探索（往「已知空地和未探索區域的交界」走），避障和停車規則沿用 M3；每幀：
   - 位置：車前地板投影成鳥瞰圖（公尺），前後兩張比對 → 2D 位移和轉角（視覺里程計，不需要輪子編碼器；比例來自相機高度）。
   - 地圖：扇區的可通行距離 → 2D 佔據格（空地／障礙／未探索）＋行駛路線。
   - 偵測：先用顏色篩（幾乎不花時間），可能有時再做 ORB 比對＋RANSAC；連續 K 幀命中才算找到 → 停車、拍照、估計目標物在地圖上的位置。
3. **3D 地圖**：跑完後在搜尋紀錄按「建 3D 地圖」（背景工作）：地板像素＋關鍵幀之間三角化的特徵點 → `.ply`（MeshLab／CloudCompare 可開）。
4. **地圖檢視** `/search/map/<id>`：2D 地圖（路線、起點、目標物）、3D 點雲（拖曳旋轉、縮放，手機可用，沒有用外部函式庫，車子的區網沒有網路也能開），點目標物標記看照片；下載 `.ply`、軌跡 CSV。

**相機參數很重要**：離地高度決定地圖比例（請實際量）；JetBot 的 IMX219-160 是魚眼鏡頭，要準確定位請先校正：拍 15~30 張棋盤格照片 → `python3 -m studio.tasks.search.calibrate <資料夾>` → 把產生的 JSON 路徑填到「校正檔」。技術選擇和合成場景的數字見 `tasks/search/SPIKE.md`。

## 寫一個新任務

在 `studio/tasks/<任務名>/` 建資料夾：

- `__init__.py`：只放宣告 `TASK = {...}`（不能 import torch，網頁行程會讀它）。欄位見 `studio/tasks/__init__.py`，參數格式見 `studio/params.py`。
- `runtime.py`：`TaskRuntime` 的子類別（`studio/runner.py`），在任務行程裡跑。要做的事：把要顯示的東西放進 `self.slot`、實作 `render()`（轉成 JPEG）、`command()`、`stop_motion()`（**一定要馬上停馬達、不能丟例外**）、`is_moving()`、`telemetry()`。會讓車子動的指令列在 `MOTION_COMMANDS`。
  - 自己開車、每幀「看畫面 → 決定馬達」的任務，改繼承 `studio/camloop.py` 的 `CameraLoopRuntime`（避障、搜尋都用它）：讀鏡頭的迴圈、鏡頭卡住停車、看門狗（`safety_timeout` 內沒有成功的一步就停車）、`stop_drive()`、每秒統計都在裡面。子類別只要設 `STOPPED_EVENT`、實作 `step(frame)`（回傳各階段秒數；每次送馬達指令後更新 `self.last_ok`），需要的話覆寫 `on_safety_stop(code)`。
- `page.html`（選用）：放在任務頁畫面下方的自訂內容和 script，可以用 `window.studio.control.command(name, args)`。
- `web.py`（選用）：`HANDLERS = [(pattern, Handler), ...]`，任務自己的頁面或 API（同樣不能 import torch）。

感測器：`ctx.sensors.get("camera")`。里程計、IMU、距離感測器的介面在 `studio/sensors.py`，目前車上只有鏡頭，`get()` 會回傳 `None`；之後加驅動只要繼承 `Sensor`。

介面文字：Python 裡一律英文（ASCII 規則），頁面用 `static/i18n.js` 翻成中文。

## 檔案

| 檔案 | 內容 |
|---|---|
| `__main__.py` | `python3 -m studio`（serve／set-password） |
| `config.py` | 設定檔 `~/.studio/config.json`（密碼雜湊、cookie 金鑰、port、相機）、角色判斷、資源預算 |
| `auth.py` | PBKDF2-SHA256 密碼、登入失敗鎖定、簽章 cookie |
| `params.py` | 參數驗證（float／int／bool／choice／string）、preset |
| `server.py` | 頁面、JSON API、路由 |
| `stream.py` | 影像 WebSocket（ack 背壓）、控制 WebSocket（心跳、緊急停止、指令、即時參數） |
| `runlink.py` | 網頁端：啟動任務行程、轉送心跳、最新一幀、任務行程死掉時跑 motor_guard |
| `runner.py` | 任務行程本體與 `TaskRuntime` 基底類別 |
| `camloop.py` | `CameraLoopRuntime`：避障、搜尋共用的鏡頭迴圈、看門狗、停車 |
| `safety.py` | `LinkWatchdog` |
| `jobs.py` | 裝置使用權、背景工作佇列、資源監控、硬碟配額 |
| `ipc.py` | 兩個行程之間的訊息格式 |
| `hardware.py`、`sensors.py` | 馬達（沒有車時用假的）、感測器介面 |
| `motor_guard.py` | 最後手段：直接透過 I2C 停馬達 |
| `tasks/` | 任務：`drive_check`（相機與馬達檢查）、`lane_follow`（車道線跟隨）、`navigate`（避障＋點選目標）、`search`（目標物搜尋＋地圖） |
| `templates/`、`static/` | 頁面與前端（不需要建置工具） |
| `deploy/` | systemd service 與安裝腳本 |
| `tests/` | 測試 |

## 正式版運作時測試改動

在 Linux server 的儲存庫根目錄建立獨立 worktree，將測試站放到另一個埠。修改測試站的程式後，重啟測試站即可。正式版的程式、設定、照片和模型由自己的目錄管理。

```bash
git fetch origin
git worktree add --detach ../EIIARI-studio-test origin/codex
cd ../EIIARI-studio-test
conda activate eiiari
export STUDIO_HOME="$HOME/.studio-test"
python -m studio set-password
python -m studio --role pc --camera dummy --address 0.0.0.0 --port 8891
```

首次設定測試站時才需要 `set-password`。從同一區網用伺服器 IP 的 8891 埠開啟測試站。GitHub Actions 在 push 與 PR 檢查 Project 6、Studio 登入與採集、啟動依賴及網頁操作。實機 TensorRT 和馬達驗收見 [Studio README](../README.md#project-6-冒煙測試)。

PC 網站若需要部署時保持入口可用，可讓反向代理指向目前版本。新版使用另一埠啟動，先用 `curl --fail http://127.0.0.1:8891/healthz` 檢查 Web 回應，再登入確認要使用的頁面，通過後重載代理設定切流量。WebSocket 與進行中的任務仍可能需要重新連線。車端部署須先停止任務再重啟，避免兩個版本同時使用相機、馬達或 TensorRT。

Project 7 的採集和推論分別由 [p7_capture](../tasks/p7_capture) 與 [p7_drive](../tasks/p7_drive) 提供。兩者沿用 Studio 任務程序的相機預覽與斷線保護，資料寫入 Studio 的 `recordings/p7_capture`，引擎位於 `models/p7_drive`。推論共用 [Project 7 脫困策略](../../project7/recovery.py)，轉檔工作呼叫 `python -m project7.tensorrt`。CI 會跑 [Studio Project 7 測試](../tests/test_p7.py) 和 Project 7 核心測試。
