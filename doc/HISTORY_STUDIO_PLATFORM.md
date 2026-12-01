# 歷史紀錄 · STUDIO PLATFORM

原 HANDOFF 的紀錄，現行入口見 [HANDOFF](../HANDOFF.md)。

原工作分支 `studio-dev` 從 `project4` 的 `c7a9067` 開出。

## 任務目標

依使用者提供的 `TASKS.md`（2026-11-22）：

- **M0**：`project4/live_demo.ipynb` 的推論＋控制和畫面顯示拆成兩個執行緒，網路慢時只讓畫面變慢，不拖累推論和送馬達。
- **M1**：新資料夾 `studio/`，像 Jupyter 一樣在車上開網頁：密碼登入、任務清單、參數表單、不排隊的影像串流、集中的安全停車、資源管理。
- **M2**：任務一「車道線跟隨」：把 `project4` 包成網頁（資料集、訓練設定與執行、模型庫與 TRT 轉換、行駛頁）。
- **M3**：任務二「避障＋點選目標前進」（互動式模仿學習）。
- **M4**：任務三「目標物搜尋＋3D 地圖」。

## 使用者對 TASKS.md 0.4 的回答（2026-11-22）

| 問題 | 回答 | 影響 |
|---|---|---|
| 板子 | **Jetson Nano 4 GB**（Python 3.6.9，HANDOFF 記錄的是對的；「8 GB」是講錯） | 車上一律 Python 3.6、JetPack 4；RAM 預算全部按 4 GB（CPU 與 GPU 共用）重算 |
| 感測器 | **只有鏡頭**，但要留其他感測器的接口 | `studio/sensors.py` 定義感測器介面，目前只實作相機；里程計／IMU／距離感測器是空的介面。M4 的位姿只能靠視覺 |
| 訓練在哪裡跑 | **全部在 PC**，車上只做 TRT 轉換 | studio 分成 PC 與車兩種角色：訓練頁只在 PC 開放；車上的模型庫負責上傳與 TRT 轉換 |
| 網頁範圍 | **只在區網** | 不做 HTTPS；密碼（PBKDF2）＋簽章 cookie＋登入失敗鎖定就夠 |

## 重要決策

- 沿用 `project4` 的規則：車上會 import 的模組保持 Python 3.6 相容；每行有實質內容的程式碼上一行都要有英文註解；程式碼和訊息只寫英文、JSON 只用 ASCII；文件可以寫中文。
- `project4/` 不搬動，`studio` 以匯入的方式重用它，不複製程式碼。
- **M0：推論迴圈從 notebook 搬到模組 `project4/drive.py`**（TASKS 原本只說改 notebook）。理由：(1) 才能在沒有 Jupyter 的情況下寫回歸測試；(2) M2 的 studio 行駛頁要用同一個迴圈，不能有兩份。notebook 只剩介面。
- `DriveLoop` 不認識 ipywidgets，也不輸出中文：停車原因、事件都是英文代碼（`drive.STOP_CODES`），介面自己翻譯。
- 事件（模型載入、停車、錯誤）也交給顯示執行緒更新介面 → 推論執行緒**完全不寫 widget**（TASKS M0-3 原本允許出錯時寫 `model_info`）。代價：按停車後按鈕變色最多慢一個顯示週期，但馬達是立刻停的。
- 顯示調整規則：畫一張超過預算（1/目前 FPS）→ FPS ×0.7、JPEG 品質 −10（下限 1 FPS／40）；約 1 秒都在預算一半以內 → +1 FPS、品質 +5（上限 `DISPLAY_FPS`／80）。
- **斷線容忍時間（`link_timeout`）預設 5 秒**（使用者決定，2026-11-22），範圍 0.3～10 秒，每個任務都有、執行中可以改。解決 TASKS M1-7（0.5 秒停車）和 M0-8（網路卡住照常循線）的衝突。關掉分頁也是等這個時間才停（不另外立刻停，因為 Wi-Fi 不穩也會讓連線斷掉）；要立刻停就按緊急停止。
- 只有任務行程套用 `link_timeout`；網頁行程只看「最近 0.3 秒內有沒有頁面心跳」來決定要不要轉送心跳（兩邊都套的話時間會加倍，測試時發現並修正）。
- studio 的介面文字：Python 一律英文（ASCII 規則），頁面上用 `studio/static/i18n.js` 翻成中文；HTML／JS 檔可以直接寫中文。
- 單一密碼、使用者名稱固定為 `operator`（TASKS 只要求密碼登入）。
- 任務行程和網頁行程之間用 127.0.0.1 TCP（不是 Unix socket），PC 是 Windows 也能跑；任務行程要回傳啟動時拿到的隨機 token。
- 任務行程只有在網頁行程要畫面時才壓 JPEG（沒人看就不花 CPU）。
- `motor_guard.py`：任務行程被 kill 時，馬達驅動晶片會保持最後的速度，所以網頁行程要另外開一個行程直接透過 I2C（Adafruit_MotorHAT，channel 1、2）停馬達，失敗才退回 `jetbot.Robot().stop()`。
- 車上 studio 跑在 jetbot 的 Jupyter 容器裡（torch／jetbot 只在容器裡）；`STUDIO_HOME=/workspace/.studio` 放在持久化的 volume 上。
- **停車距離用公尺**（M4 模擬時發現）：這顆廣角往下的相機，畫面下方 40% 只看得到車前約 3 cm，原本「畫面比例 0.12」其實只有 4 cm。`Planner` 加上 `distance`（相機模型換算），navigate／search 的停車距離預設 15 cm、可通行 35 cm，另外任何扇區近於 8 cm 也停車（側前方的障礙）。navigate 因此多了相機參數（視角、高度、傾角）。
- **停止任務不是緊急停止**：網頁行程停止任務時改送 `halt`（以前送 `estop`，害 navigate 每次停止任務都多存一張「前方有障礙」標註）；緊急停止也只有在**行駛中**按才存成標註。
- `dummy` 相機改成每秒 30 張（以前每次 `read()` 都是新畫面，navigate／search 的迴圈空轉到 2000 FPS 吃滿一顆 CPU）。
- M4 不用現成 SLAM：地板鳥瞰視覺里程計（尺度來自相機高度）＋2D 佔據格，3D 在跑完後離線重建（`tasks/search/SPIKE.md`）。地圖檢視器自己用 canvas 畫，不用 three.js（車子的區網可能沒有網路，不能靠 CDN）。
- `'opencv'` 來源打不開時改成直接報錯（以前會一直回傳 None），和 `'csi'` 一致，notebook 會顯示「未連接鏡頭」。

## 已完成

### M0 相機預覽與推論解耦（2026-11-22）

| ID | 狀態 | 內容 |
|---|---|---|
| M0-1 量測 | ✅ 程式完成，⏳ 車上數字待量 | `DriveLoop` 每秒更新：控制 FPS、控制週期 p50／p95（最近 300 步）、讀圖／前處理／推論／控制平均耗時；顯示端：實際／目標 FPS、JPEG 品質、畫一張的時間、每秒跳過幾筆。都顯示在 stats 列，也寫進 CSV（新增 8 欄） |
| M0-2 `LatestSlot` | ✅ | `project4/latest_slot.py`：`put`／`get`／`wait_newer(seq, timeout)`／`close`，`threading.Condition` |
| M0-3 拆推論執行緒 | ✅ | `project4/drive.py` 的 `DriveLoop`：讀圖、標車道線、推論、控制、送馬達、寫 CSV、看門狗；結果 `put` 進信箱；不碰任何 widget |
| M0-4 顯示執行緒 | ✅ | `DisplayWorker`：`wait_newer` → `render(item, quality)`；FPS／JPEG 品質自動調整；也負責把事件顯示到介面 |
| M0-5 相機非阻塞 | ✅ | `camera.ThreadedReader` 包住 `'csi'`、`'opencv'`；`'folder'` 改成同一張圖回傳同一個物件 |
| M0-6 暫停／結束 | ✅ | `DriveLoop.pause()/resume()`（benchmark 用）、`close()` 先停馬達再結束執行緒；結束按鈕：推論 → 顯示 → 相機 |
| M0-7 回歸測試 | ✅ | `tests/test_decoupling.py`、`tests/test_latest_slot.py`、`tests/test_live_demo_nb.py` |
| M0-8 實機驗證 | ⏳ 需要使用者在車上做 | 見「下一步」 |
| M0-9 文件 | ✅ | `project4/README.md`：檔案表、`camera.py`、`live_demo` 架構圖與調整規則、測試表、疑難排解 3 條 |

### M1 studio 平台骨架（2026-11-22）

| ID | 狀態 | 內容 |
|---|---|---|
| M1-1 骨架 | ✅ | `studio/`；`python3 -m studio`，預設 port 8890；PC 上實際啟動並用 HTTP 走過完整流程 |
| M1-2 tornado | ✅ | 支援 tornado 5.1+／6.x、Python 3.6（不用 `asyncio.run`／`create_task`）；Python 3.6.15 + tornado 6.1 的 docker 裡測試全過 |
| M1-3 密碼登入 | ✅ | `set-password`、PBKDF2-SHA256 100k 次＋salt、`config.json` 權限 600、簽章 cookie（HttpOnly）、5 次鎖 60 秒、登出、XSRF |
| M1-4 任務清單 | ✅ | 掃描 `studio/tasks/`；`drive_check`（ready）、`navigate`／`search`（灰色「開發中」）。`lane_follow` 在 M2 加 |
| M1-5 參數表單 | ✅ | `params.py` 驗證＋`static/form.js` 依同一份 schema 產生表單；前後端都擋範圍外的值；preset 載入／另存／刪除；⚡ 參數執行中可改 |
| M1-6 影像串流 | ✅ | 瀏覽器顯示完才回 ack、沒 ack 不送下一張；JPEG 品質依來回時間調整。⏳ 瀏覽器開發者工具限速 3G 的實測還沒做 |
| M1-7 安全停車 | ✅（motor_guard 未實機測） | 見「測試指令與結果」 |
| M1-8 工作與資源 | ✅ | 同時只有一個任務；工作佇列（訓練／TRT 轉換用）；CPU／GPU／RAM／硬碟／行程記憶體；配額 |
| M1-9 開機自動啟動 | ✅ 寫好，⏳ 未在車上試 | `studio/deploy/studio.service`、`install.sh`；容器名稱 `jetbot_jupyter`、`/workspace/EIIARI` 是推測值 |
| M1-10 測試 | ✅ | `studio/tests/`，28 個 |
