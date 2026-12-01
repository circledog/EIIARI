# 歷史紀錄 · STUDIO TASKS

原 HANDOFF 的紀錄，現行入口見 [HANDOFF](../HANDOFF.md)。

### M2 車道線任務（2026-11-22）

| ID | 狀態 | 內容 |
|---|---|---|
| M2-1 任務模組 | ✅ | `studio/tasks/lane_follow/`：`runtime.py` 直接用 `project4/drive.py` 的 `DriveLoop`、`control.py`、`camera.py`、`loader.py`；沒有複製 project4 的程式 |
| M2-2 資料集頁 | ✅ | `/lane/datasets`：兩種格式、張數、縮圖＋標籤、車道線標示前後對照、檢查壞檔（完整解碼，和 `data_loader._readable` 同一種檢查） |
| M2-3 訓練設定頁 | ✅ | `/lane/training`：`TRAIN_SCHEMA` 對應 `train.py` 現有的選項。TASKS 寫的「一般／柏林噪聲／壓縮失真最多疊 2 種」是舊版；`train.py` 現在是單一 `--augment`（7 種方法最多疊 2 種），表單照現在的 `train.py` |
| M2-4 訓練執行 | ✅ | 背景工作；loss 曲線、進度、剩餘時間、取消；GPU 記憶體不足 → batch 減半重試（最多 3 次）；關掉瀏覽器不影響（工作屬於網頁行程，進度存在 `job.json`）。網頁伺服器重開時正在跑的訓練會標成「中斷」 |
| M2-5 模型庫 | ✅ | `/lane/models`：列表、`.json` 內容、比較兩個、刪除、上傳、下載、車上轉 TensorRT（`convert_trt.py` 背景工作，`needs_device_free`）。⏳ 車上的實際轉換還沒透過網頁跑過 |
| M2-6 行駛頁 | ✅（⏳ 實車） | 選模型 → sanity → 即時畫面、`live_demo` 的所有控制選項、開始／停止、錄 CSV（先查配額）、推論速度比較。⏳ M0-8 的網路干擾實車測試 |
| M2-7 文件 | ✅ | `project4/README.md`「live_demo.ipynb 和 studio 網頁的差別」、`studio/README.md` |

### M3 避障＋點選目標前進（2026-11-22）

| ID | 狀態 | 內容 |
|---|---|---|
| M3-1 spike | ✅ PC 部分，⏳ Nano 數字 | `tasks/navigate/SPIKE.md`、`spike.py`。決定：**預設用地板顏色比對（不用模型）**；深度模型要等 Nano 上 ≥ 8 FPS 再接。Depth Anything V2 沒量：連 huggingface.co 需要網路核准 |
| M3-2 空地估計 | ✅（合成圖） | `freespace.py`：HSV 直方圖反投影、N 個扇區的可通行距離、白膠帶算地板、半透明色塊疊圖。合成圖「前方有障礙」20/20；⏳ 20 張真實照片 |
| M3-3 點選與追蹤 | ✅ | 頁面依圖片實際顯示大小換算座標（object-fit contain 的留白也算進去）；`tracker.py`：三種尺度的模板比對＋「比第二名高 0.1 以上才算」＋只在強匹配時更新模板；追丟（連續 5 幀）就停車。合成全景轉 30°（112 px）仍追到 |
| M3-4 規劃 | ✅（⏳ 架高／實地） | `planner.py`：目標扇區／最近空扇區；正前方 < `stop_distance` 一律停車；輸出目標點直接給 `control.py` |
| M3-5 標註收集 | ✅ | `dataset.py`：點選＝`xy_*.jpg`（`data_loader.XYDataset` 讀得到）、緊急停止＝`blocked/`、正常行駛＝`free/`（每秒最多 1 張）、`labels.jsonl`、配額；zip 下載 API |
| M3-6 微調 | ✅ 流程（改成在 PC 上訓練） | 使用者決定訓練只在 PC：zip 下載 → PC 訓練頁 → TRT → 任務頁載入、切學習版。學習版保留停車規則。⏳「保留的 20% 標註上誤差下降」要有真實標註才能驗證 |
| M3-7 測試與文件 | ✅ | `studio/tests/test_navigate.py`（9 個）、`studio/README.md` |

### M4 目標物搜尋＋3D 地圖（2026-11-22）

| ID | 狀態 | 內容 |
|---|---|---|
| M4-1 spike | ✅ 合成場景，⏳ 實車 | `tasks/search/SPIKE.md`：選 (a) 地板鳥瞰視覺里程計＋(c) 跑完後重建，不用 (b) 現成 SLAM。合成 5 m 方形回到起點 3 cm／1.3°。⏳ 實車繞 5 m 方形 |
| M4-2 目標物登錄 | ✅ | 上傳 1~10 張；ORB 特徵數、「難辨識」警告、照片之間互相檢查；`~/.studio/targets/<名稱>/` |
| M4-3 偵測 | ✅（合成） | 顏色篩（直方圖反投影比例，和背景多寡無關）→ ORB＋比例測試＋RANSAC homography、外框要凸；連續 K 幀才算找到。3 個目標 × 30＋30 張：召回 84/90（93%）、誤報 0/90。第一版用整張圖的直方圖相關性，目標物只佔畫面 1/4 時會被背景蓋過（30 張漏掉 8 張）→ 改成反投影 |
| M4-4 定位與 2D 地圖 | ✅ | `odometry.py`、`grid_map.py`（log-odds；同一幀裡被打到的格子不會被旁邊的射線標成空地，測試時發現）；任務頁畫面右上角小地圖 |
| M4-5 探索 | ✅（模擬） | `explore.py`（前沿、原地轉向）＋M3 規劃器＋卡住偵測。模擬 3 m × 3 m：5/5 找到、0 碰撞（見 SPIKE.md 的修正過程）。⏳ 實車 |
| M4-6 3D 重建 | ✅ | `reconstruct.py`（背景工作）：地板點＋三角化點、體素合併、點數上限、`.ply`＋`cloud.json`；基線 < 5 cm 的關鍵幀對不三角化。合成場景點都在地板上（p95 < 1 mm） |
| M4-7 地圖檢視器 | ✅ | `/search/map/<id>`：2D 地圖（路線、起點、目標物）、3D 點雲（canvas，拖曳／滾輪／雙指）、點目標物看照片、下載 `.ply`／軌跡 CSV |
| M4-8 測試與文件 | ✅ | `test_search.py`（9）、`test_explore_sim.py`（1）、`studio/README.md`、SPIKE.md |
| 相機校正 | ✅ 工具 | `tasks/search/calibrate.py`（棋盤格 → 魚眼 K、D）。JetBot 的 IMX219-160 是魚眼，實車定位前要先校正 |
