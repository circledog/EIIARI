# 歷史紀錄 · STUDIO TESTING

原 HANDOFF 的紀錄，現行入口見 [HANDOFF](../HANDOFF.md)。

### 全部頁面的瀏覽器檢查（2026-11-22）

`studio/tests/test_pages_browser.py` ＋ `tests/browser/pages.js`：用 jsdom 對真的 studio 伺服器打開 8 個頁面、執行頁面的 JavaScript（fetch、WebSocket），四個任務都按啟動／停止。第一次跑就找到兩個 bug：行駛頁的模型清單在「執行中」狀態還沒到時就去拿、之後不再拿（清單永遠空的）；`dummy` 相機讓迴圈空轉。修正後 8 頁 0 個 JS 錯誤。

### 除錯／優化／重構（2026-11-23）

用 pyflakes、vulture 掃過，再逐一讀安全相關的程式（runner、runlink、stream、jobs、drive），每個修正都有測試。

**Bug**
| 問題 | 後果 | 修正 |
|---|---|---|
| `train.py` 的 `main()` 用到不存在的 `ap`（抽出 `build_parser()` 時留下的） | `--base` 配多個 `--seeds` 時 NameError，看不到原本的錯誤訊息 | `ap = build_parser()` |
| 任務行程死掉時，網頁端在 IOLoop 上用阻塞的 `subprocess.run` 跑 motor_guard（timeout 20 秒） | 這段時間所有頁面、WebSocket、緊急停止全部卡住 | 改在 executor 跑；跑完才釋放裝置（`RunnerLink.guarding`），也會關掉連線、讓等待中的指令立刻回錯誤（原本要等 60 秒逾時） |
| 「停止任務」時任務行程卡死、被 SIGKILL | 沒跑 motor_guard，馬達可能維持最後的速度 | 被 kill 時也跑 motor_guard，事件 `runner_killed` |
| 任務行程的 `send()` 遇到 JSON 編不了的值會丟 `TypeError` | 遙測或畫面執行緒直接死掉，頁面不再更新（沒有錯誤訊息） | 換成 `repr` 後照送，並發 `error` 事件 |
| 任務行程收到格式錯誤的訊息（`ValueError`） | 沒有走「網頁端斷線」的處理 | 一樣先停車再結束；結束清理每一步各自 try，一步失敗不會跳過後面（例如關相機失敗就沒停馬達） |
| 任務頁的心跳、指令用 0.5 秒才更新一次的 `self.link` | 任務剛啟動的 0.5 秒內心跳被丟掉，馬上按開車會被拒（`link_down`） | 每個訊息都重新查目前的任務 |
| `DriveLoop.pause()`（benchmark）之後的第一個週期包含整段暫停 | 控制週期 p95 被灌大 | 暫停時重設 |
| `DriveLoop` 換模型時 sanity 檢查或暖機丟例外 | 只看到 `loop_error`，沒有 `model_failed` | 一起包進 try |
| 縮圖 API 給不存在的 split | HTTP 500 | 400 |

**效能**（車上控制迴圈裡的週期性卡頓；PC 數字，Nano 大約慢 10 倍）
| 問題 | 修正 |
|---|---|
| 搜尋任務每 5 秒在控制迴圈裡重寫整個 `keyframes.json`（2000 個關鍵幀時 PC 3 ms，越跑越久） | 每個關鍵幀即時附加一行到 `keyframes.jsonl`，`keyframes.json` 只在結束時寫；3D 重建在任務行程當掉時改讀 `.jsonl`（最後半行跳過） |
| 地圖的 `image()` 每次把整條軌跡逐段畫（每幀加一點），而畫面每一幀都會畫小地圖 → 越跑越慢 | 軌跡只在換格子時記一點，用一次 `cv2.polylines` 畫 |
| `GridMap.update` 逐格 Python 迴圈 | 改成 numpy 向量化，結果和舊版逐格完全相同（600 個隨機位姿 × 3 種相機，差 0.0），快約 2 倍 |
| `quota_ok()` 快取過期時把**所有**配額類別的資料夾都掃一遍，而避障的標註、搜尋的關鍵幀是在控制迴圈裡呼叫它 | 只算要問的那一類；第一次同步算，之後在背景執行緒重算、先用舊值，接受的寫入量先加進快取 |

**重構**
- `studio/camloop.py`：`CameraLoopRuntime`。避障和搜尋原本各有一份幾乎一樣的鏡頭迴圈、鏡頭卡住停車、看門狗、停車、每秒統計，現在共用；兩個任務只剩 `step(frame)` 和自己的狀態。新測試 `test_camloop.py` 直接測三種安全停車。
- 刪掉沒用到的 import、`GridMap.ray`／`ray_cells`。

驗證：studio PC 66 OK、Python 3.6 docker 66 OK (skipped=2)、project4 30 OK；探索模擬結果和改之前一模一樣（5/5、同樣的秒數）。

**看過但沒改的**：tornado 的逾時用 `time.time()` 當絕對時間，懷疑是 bug，但 tornado 6.1／6.6 的 `IOLoop.time()` 就是 `time.time()`，兩版都實測過逾時正常。project4 的 `test_data_loader` 在 3.6 image 裡失敗：查到是 image 裡 Pillow 8.4 和 OpenCV 4.5.5 解 JPEG 的結果不同（同一張圖差到 10 個灰階），車道線標示的門檻把差異放大；PC 上兩者完全相同。車上不受影響：sanity 檢查用 PNG，車上的畫面直接來自相機、沒有 JPEG。

## 未完成

- M0-8：Nano 實機驗證（限速／干擾 Wi-Fi 開車，看控制週期 p95 有沒有變）。M0-1 在 Nano 上的實際數字也還沒有。
- M2 需要車上驗證：上傳模型 → 網頁上轉 TensorRT → 行駛頁載入 TRT 模型開車；看控制週期 p95。
- M1 需要車上驗證：在 Jupyter 容器裡啟動 studio、`drive_check` 架高測試馬達方向、`motor_guard`（kill 任務行程時馬達有沒有停）、systemd 開機啟動、瀏覽器限速 3G 看畫面延遲。
- M3 需要車上：spike 數字、20 張真實照片的障礙判斷、架高與實地繞箱子、收集標註後訓練學習版並比較。
- M4 需要車上：相機校正、量相機高度／傾角、實車繞 5 m 方形看里程計誤差、3 m × 3 m 場地搜尋 5 次、實際照片的偵測召回率。
- 沒有用真正的瀏覽器（Chrome／手機）看過版面，只有 jsdom（不排版、不解碼圖片）。

## 測試指令與結果

```bash
# Python 環境（sandbox）：scratchpad/venv，Python 3.12，torch 2.15（CPU 執行），tornado 6.6
cd project4 && python -m unittest discover -s tests
# → Ran 17 tests, OK（開工前的基準）
# → M0 之後：Ran 30 tests, OK（約 55 秒）

# M0-7 解耦測試（假相機 30 FPS、假模型 5 ms、torch 單執行緒）
python -m unittest tests.test_decoupling -v
# → 控制週期 p95：顯示正常 36~39 ms，顯示每張慢 0.5 秒 37~40 ms（4 次都 < 10%）
#   顯示：60 張 → 8 張（1.8 FPS），JPEG 品質 80 → 40，每秒跳過約 28 筆，記憶體成長 < 1 MB
#   close()：兩個執行緒 1 秒內結束、馬達 0；看門狗／相機卡住都會停車
#   ThreadedReader.read()：200 次最慢 < 1 ms（grab 每次阻塞 50 ms）

# live_demo.ipynb 無頭執行（nbclient，假畫面、假馬達、常數輸出的 ResNet-18，CPU）
python -m unittest tests.test_live_demo_nb -v
# → 載入 → 開車（按鈕「停止」、左馬達 0.21）→ 控制週期 p95 84.6 ms → 顯示慢 0.5 秒後 80.8 ms、
#   顯示 1.8 FPS、JPEG 40、仍在行駛 → 停車（按鈕變回「開始行駛」、顯示「手動停止」）→
#   結束：0.52 秒、沒有執行緒殘留、馬達 0

# M1：studio 測試（PC，Python 3.12 + tornado 6.6；任務行程用假畫面、假馬達）
cd studio/tests && python -m unittest discover -s .
# → Ran 28 tests, OK（約 25 秒）
#   [safety] 斷線（link_timeout 0.3、hold_time 1.0）→ 0.55 秒停車（改之前是 2 倍時間，見重要決策）
#   [safety] 緊急停止 → 0.05 秒
#   [safety] 網頁端連線關掉 → 任務行程 0.15~0.65 秒內停車並結束（exit code 2）
#   [safety] 任務行程 SIGKILL → 0.25 秒內執行 motor_guard，裝置釋放
#   串流：不回 ack 1.5 秒內沒有第二張；回 ack 後收到最新一張（跳過中間的）
#   第二個任務被拒絕（409，訊息有任務名稱）；網頁行程沒有 import torch／cv2／numpy
# 同一組測試在 docker（Python 3.6.15、tornado 6.1、torch 1.10.2 CPU）→ Ran 28 tests, OK
# project4 的 M0 測試在同一個 docker → test_decoupling + test_latest_slot 12 個 OK
#   （test_data_loader 在 3.6 image 裡失敗，但原本的 c7a9067 也一樣失敗：image 的套件版本太舊，和這次修改無關）
#   3.6 上 tracemalloc 看到 13 MB「成長」→ 是還沒被 GC 回收的循環垃圾，gc.collect() 後只剩 0.6 MB；測試改成量之前先 gc.collect()

# 手動走一次（PC）：set-password → python -m studio --camera dummy → 登入 → 範圍外參數 400 →
#   啟動 drive_check 3.5 秒 → 第二次啟動 409 → 停止 → 任務頁 200

# M2：studio/tests/test_lane.py（PC）→ 10 個 OK；整個 studio → Ran 38 tests, OK；project4 → 30 OK
#   真的 train.py（tiny 資料集、1 epoch、--no-pretrained）透過 job 佇列跑完，進度解析到 epoch 1
#   行駛（CPU、ResNet-18、torch 1 執行緒、假畫面）：控制 16.5 FPS、週期 p50 58~66 / p95 74~75 ms、推論 56 ms
# studio 在 Python 3.6 docker → Ran 38, OK (skipped=1：image 沒有 torch_pruning，訓練只在 PC 跑)
# 真實資料手動檢查（PC，folder 相機輪播 splits/test，models 用主機的兩個 aug2 模型）：
#   資料集 dataset_xy 200 張（壞檔 0）、splits 277/60/61；兩個模型載入後 sanity 都通過（8 張，差 0.000 px）；
#   畫面 meta 有預測值。開車後很快自己停：folder 相機每秒只有 2 張，0.5 秒的相機逾時正確觸發

# M3：studio/tests/test_navigate.py → 9 個 OK；整個 studio → Ran 47 tests, OK（PC）；Python 3.6 docker → 47 OK (skipped=1)
#   [navigate] 合成圖「前方有障礙」20/20
#   追蹤器第一版在無關畫面上分數 0.64~0.8 還一直升（模板被更新成錯的東西）→ 加上唯一性條件、只在強匹配時更新模板
# spike（python -m studio.tasks.navigate.spike）：PC 地板比對 0.33~0.89 ms、追蹤 1.2~2.9 ms（224~320）

# M4：test_search.py 9 個、test_explore_sim.py 1 個 OK
#   [search] 里程計 5 m 方形：3.0 cm、1.3°、0 次失敗；偵測召回 84/90、誤報 0/90；重建點 |z| p95 < 1 mm
#   [explore-sim] 5/5 找到（31~149 s）、0 碰撞
# 瀏覽器：test_pages_browser.py → 8 頁 0 個 JS 錯誤（需要 node + npm install jsdom）
# 最後一次全部（PC）：studio Ran 58 tests OK（約 2 分鐘）、project4 30 OK
# Python 3.6 docker：studio 58 OK (skipped=2：image 裡沒有 torch_pruning、node)

# 除錯／優化／重構之後（2026-11-23）
# studio（PC）→ Ran 66 tests, OK；Python 3.6 docker → Ran 66, OK (skipped=2)；project4（PC）→ 30 OK
#   [safety] 斷線 0.60 s、緊急停止 0.05 s、SIGKILL → motor_guard 0.25 s、網頁端斷線 → 任務行程 0.55 s 結束
#   [explore-sim] 5/5（31~149 s）、0 碰撞（和改之前相同）
# pyflakes：只剩刻意的 import（noqa）

# 其他檢查
vermin --no-tips -t=3.6- latest_slot.py drive.py camera.py   # → Minimum 3.3 ✅；notebook 的 code cell 也是 3.2 ✅
# 註解規則檢查（scratchpad/check_comments.py，AST 找每個 statement 上一行是不是註解）→ 新檔 0 個問題
```

**找到的測試環境問題**：PC 上 torch 預設用 12 個執行緒，小 tensor 的前處理反而抖動（控制週期 p95 58 ms，單執行緒 39 ms），和顯示無關。測試裡固定 `torch.set_num_threads(1)`；Nano（4 核）上要不要設，等 M0-1 的實際數字再決定（README 疑難排解有寫）。

## 下一步

1. **（使用者，車上）M0-8**：把 `project4/*.py`、`live_demo.ipynb` 同步到 Nano，照常開 `live_demo`，開車時：
   - 正常 Wi-Fi 跑 1 分鐘，記下 stats 列的「控制週期 p50 / p95」和各段耗時；
   - 用手機熱點／離遠一點／瀏覽器開發者工具限速，再跑 1 分鐘，看 p95 有沒有變、畫面有沒有降 FPS／JPEG、看門狗會不會誤停；
   - 兩次都按「錄製 CSV」，把 CSV 傳回來就能畫圖。
2. **（使用者，車上）M1**：照 `studio/README.md`「車上」一節啟動，打開 `http://<車子 IP>:8890`，跑「相機與馬達檢查」（架高），確認畫面和馬達方向；在任務頁按住前進時把分頁關掉，看 5 秒後有沒有停。
3. **（使用者，車上）M2**：模型庫上傳 `.pth`＋`.json` → 轉 TensorRT → 行駛頁載入、架高測試、跑道上開；看 stats 的控制週期 p95，和 `live_demo` 比較。
4. **（使用者，車上）M3**：`python3 -m studio.tasks.navigate.spike` 的數字貼回來；「避障＋點選目標」架高測試、地上放箱子試繞路／停車；拍 20 張有／沒有障礙的照片。
5. **（使用者，車上）M4**：拍棋盤格校正相機 → 量相機高度／傾角填進參數 → 地上貼一個 5 m 的方形繞一圈看「位置」回到多少 → 3 m × 3 m 場地放箱子和目標物搜尋 5 次。
6. 用真的瀏覽器（電腦和手機）看一次每一頁的版面。
7. Depth Anything V2：要量的話需要核准 huggingface.co 的網路存取（sandbox 目前被擋），或在別的電腦匯出 ONNX 帶到車上用 `spike.py --depth-onnx` 量。
   - 3.6 測試環境：本機 Docker image `studio-py36`（Python 3.6.15、tornado 6.1、torch 1.10.2 CPU、opencv 4.5.5），Dockerfile 在 scratchpad/py36（sandbox 重開就沒了，要重建）。
