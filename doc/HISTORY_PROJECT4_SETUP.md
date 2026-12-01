# 歷史紀錄 · PROJECT4 SETUP

原 HANDOFF 的紀錄，現行入口見 [HANDOFF](../HANDOFF.md)。

原工作分支 `feat/pipeline`，worktree `/home/user/projects/EIIARI-pipeline` 從 `main` 開出。

## 任務目標

把 Project 4（JetBot 道路跟隨）拆成模組，並做一個可切換變因的 live demo notebook：

```
Data Loader → Data Augmentation → Model training → Model compression      (PC)
Camera Input → Model inferencing → Motor controlling                       (Jetson Nano)
```

| 檔案 | 內容 |
|---|---|
| `data_loader.py` | `XYDataset`，路徑參數，預設 `data/dataset_xy_2026-10-21/dataset_xy` |
| `preprocessing.py` | 只做車道線標示：白膠帶塗成紅色，彎道也適用；固定開啟、即時做、不存檔。訓練在 DataLoader 裡（augmentation 之後）呼叫 `mark_lanes_pil()`，車上用 `apply_frame()` |
| `augmentation.py` | 三組開關：一般（幾何＋色彩）、柏林噪聲、壓縮失真（JPEG / 144p）。全關＝原樣輸出 |
| `resnet18.py` | ResNet-18（ImageNet pretrained）+ `fc=Linear(512,2)`，加上它自己的 `train()` 和 `DEFAULTS` |
| `mobilenet_v2.py` | MobileNetV2（ImageNet pretrained）+ `classifier[1]=Linear(1280,2)`，加上它自己的 `train()` 和 `DEFAULTS` |
| `metrics.py` | MSE 和像素誤差（平均、x／y、p95） |
| `sanity.py` | 權重 SHA256、訓練時存的比對畫面與車上比對 |
| `convert_trt.py` | 車上把 `models/` 的模型轉成 TensorRT 放到 `models_trt/`，並比對、計時 |
| `loader.py` | 共用：`build_model(arch)`、`detect_arch`、依 state_dict 重建剪枝後網路、PyTorch／TRT 載入、`.json` |
| `compression.py` | DepGraph 剪枝（torch-pruning `MetaPruner` + `GroupMagnitudeImportance(p=2)`）、MACs/params、ONNX 匯出、engine 包裝 |
| `camera.py` | 相機輸入（jetbot.Camera / OpenCV / 假畫面）與前處理 |
| `control.py` | 轉向角（預設隊友公式，可切投影片公式）＋ PID ＋ 平滑＋差速控制（第十四階段） |
| `train.py` | PC 訓練入口：依任務呼叫各網路的 `train()`；baseline → 剪枝 → finetune → 匯出，可多 seed |
| `live_demo.ipynb` | Nano 上推論＋控制，只列 TensorRT 模型，「開始行駛／停止」按鈕、安全機制 |

## 重要決策

- 「DCP」依使用者提供的前次交接文件解讀為 **DepGraph 結構化剪枝**（torch-pruning），不是 Discrimination-aware Channel Pruning。
- 網路：投影片的 ResNet-18，加上 other model 的 MobileNetV2（第十一階段）。每個網路一個檔，共用功能在 `loader.py`；不再用 `model.py` 這個名稱，避免和 `models/` 資料夾搞混。
- augmentation 是訓練期變因 → live demo 的「切換變因」＝切換不同條件訓練出的 checkpoint。
- 前處理沿用課程慣例：相機給 BGR，訓練時 `[::-1]` 把 RGB 轉 BGR，兩邊都是 BGR 進網路。
- 修正課程 `XYDataset` 不看 `random_hflips` 的 bug；驗證集不做任何 augmentation。
- 現有資料集只有 jpg、沒有 metadata → 預設 train/val 隨機 9:1（固定 seed）。之後新拍的資料連 `metadata/` 一起複製，就可以用 `--split session` 照拍攝段落切（第六階段）。
- Nano 是 **Python 3.6.9**（原本收集 notebook 的 metadata 寫的），板子會 import 的模組保持 3.6 相容：不用 dataclass、walrus、`from __future__ import annotations`、`list[int]` 型別、`datetime.fromisoformat`。
- 前處理固定開啟、沒有開關、不存檔。訓練順序是「讀圖 → augmentation → 標車道線」，車上是「相機 → 輸入干擾 → 標車道線」，噪聲對偵測的影響兩邊一致（第十一階段）。
- 控制改用隊友的公式和控制器（第十四階段，取代第四階段「預設和投影片完全一樣」）；投影片公式保留成介面上的切換按鈕。
- 換模型後清空相機佇列：jetbot 來源用重啟管線，另外提供 `'csi'`（`drop=true`）來源（第四階段）。
- 資料收集不在這個分支的範圍：收集 notebook（隊友版與課程原始版）、`lane_label.py`、`使用說明.txt` 都已刪除（第八階段）。第六、七階段的紀錄保留作歷史，內容要看 git 歷史（`14f384d` 之前）。
- 前處理**只做車道線標示**（第九階段，取代第五、八階段的 ROI／固定 y／排除清單）：逐像素偵測白膠帶並塗成純紅色疊在原圖上，模型仍吃 3 通道彩色圖；不用直線擬合，所以彎道可以用。標籤（檔名的綠點）只用來檢查偵測結果，偵測本身不依賴它，因為車上推論時沒有標籤。
- **程式註解規則**（使用者要求，第十二階段）：每行有實質內容的程式碼，上一行都要有一條英文註解；不可寫在同一行後面。常見的 library import、單獨的括號／收尾、docstring 不加。多行的敘述只在第一行上方加一次。之後新增或修改程式都要照做。
- `project4/data` 在 worktree 裡是指向 `/run/sandbox/source/project4/data` 的 symlink（gitignore 已改為 `/data` 才能涵蓋 symlink）。

## 已完成

- 讀完投影片（84 頁）與前次交接文件，建立 worktree。
- 寫完全部模組：`data_loader.py`、`augmentation.py`、`model.py`、`compression.py`、`camera.py`、`control.py`、`train.py`、`live_demo.ipynb`。
- 控制依投影片 P.75 `execute()`：`y=(0.5-xy[1])/2`、`angle=atan2(x,y)`、`steering=Kp·angle+Kd·Δangle+bias`、左 `speed+steering`／右 `speed-steering`，clip 到 [0,1]。
- augmentation 驗證：幾何變換後標籤誤差平均 0.65 px（最大 2.1 px，來自點的取樣）；全關時回傳同一個物件。
- 之後的修改依序寫在下方「第二階段」到「第七階段」。

## live_demo.ipynb 功能（目前版本，第十四階段）

- 下拉選單只列 `models_trt/` 的 TensorRT 模型，一開始「未載入模型」，選了才載入；載入完成就開始推論，停車時也繼續推論。
- 載入時跑 sanity 比對（綠＝通過、紅＝沒通過→禁止開車、橘＝舊模型沒有比對資料）。`.json` 有 SHA256 時先比對，不對就拒絕載入。
- 「開始行駛」單一按鈕：綠色「開始行駛」↔ 紅色「停止」；安全機制停車時自動變回綠色並顯示原因。「開始推論」按鈕已移除。
- 安全機制（開車時）：輸出 NaN／超出畫面／目標太近、相機沒有新畫面、看門狗逾時（滑桿可調，預設 0.5 秒）、推論錯誤（停車並卸載模型）、切換模型。
- 控制選項全部是按鈕或滑桿：轉向角公式、max／min speed、kp、ki、kd、bias、轉彎減速、角度平滑、馬達變化率、馬達上限、內側輪可反轉、安全逾時、輸入干擾、錄製 CSV。
- 偵測不到 JetBot 就用假馬達；鏡頭打不開就顯示「未連接鏡頭」。沒有車也能看介面。
- 第 5 節 `benchmark()` 會先停車、暫停迴圈，量完自動恢復。第 6 節「結束」按鈕釋放相機。

## 使用流程

PC / Colab（`pip install -r requirements-pc.txt`）：

```bash
cd project4
python train.py --data data/splits --general --perlin --prune 0.3 0.5           # 產出 models/<網路>_<aug>_{base,pruned30,pruned50}.{pth,json}
python train.py --data data/splits --arch mobilenet_v2 --general --prune 0.3
python train.py --data data/splits --general --seeds 0 1 2 --prune 0.3          # 多 seed：平均 ± 標準差
python preprocessing.py review --data <資料夾>                                  # 前處理後的圖 + 標籤總覽
```

Nano：把 `project4/*.py`、`live_demo.ipynb` 同步到板子，PC 的 `models/*.pth` 和同名 `.json` 放到板子的 `models/`，然後：

```bash
python3 convert_trt.py          # 轉成 TensorRT 放到 models_trt/，每個模型顯示 PASSED / FAILED
```

再開 `live_demo.ipynb` 由上往下執行。

完整的車子操作步驟（DEMO 前一天建 engine、當天架高測試、調參順序、疑難排解）都寫在 `project4/README.md`。

## 第二階段（README 與 DEMO 操作）

- `project4/README.md` 改寫：各模組簡介、PC 訓練指令、DEMO 前一天建 TRT engine、DEMO 當天操作步驟、調參順序（P.72）、報告證據清單、疑難排解。
- `compression.wrap_trt_engine` 會自動產生 TRT 版的 `.json`（label 加上 `| TensorRT`），讓下拉選單分得出 PyTorch 版和 TRT 版。用假 engine 測過 ✅
- live_demo：切換模型時自動取消「允許移動」，避免新模型一載入完車子就自己開走。nbclient 測過：切換前左馬達 0.546 → 切換後 0 / 0、`allow_move=False` ✅
- notebook 由 scratchpad 裡的 `make_nb.py` 產生（沒有進 repo）；之後改 notebook 可以直接在 Jupyter 裡改。

## 第三階段（板子實測回報的修正，2026-11-02）

使用者在 Nano 上實測時遇到的問題與修正：

- `TypeError: unexpected keyword argument 'weights'`：Nano 上是舊版 torchvision（< 0.13），`_resnet18(False)` 呼叫 `resnet18(weights=None)` 時丟出 `TypeError`，原本只接 `AttributeError`。已改成 `except (AttributeError, TypeError)`。`_trt_input_dtype` 不動。
  - 已測：模擬舊版的兩種失敗情況（拒絕 `weights=`、沒有 `ResNet18_Weights`），都能退回用 `pretrained=` ✅
- 畫面沒更新：真正原因是上面的 `TypeError` 讓推論迴圈在載入模型時就結束了。現在迴圈出錯時，會把錯誤和完整 traceback 顯示在模型選單下方，並把 `state['model']` 清空，修好後可以直接重按開始。
- Run All 會跑到「6. 結束」並關掉相機：改成按鈕（照使用者提供的程式碼），另外加上 `state['closed']`，按過結束之後再按開始會提示要 Restart Kernel。
- `camera.py` 維持原版（沒有 `start()`）。板子上曾經加過、後來又還原的 `start()` 和 preview 執行緒都不是原因，repo 裡沒有加。
- 已測（nbclient，模擬 Run All，連結束按鈕的 cell 一起執行）：相機沒被關掉、推論正常；選壞掉的模型時紅字和 traceback 有顯示；換回正常模型後可以重新開始；按結束後再按開始會被拒絕 ✅

## 第四階段（髮夾彎控制、換模型後畫面延遲，2026-11-02）

- 使用者回報：車子會壓到彎道內側（Kp 0.2、Kd 0.01）；資料集只有直道和一般彎道，沒有髮夾彎。
  - 抽樣檢查標籤：急彎 / 雙線轉角處，有些標籤點靠近粗線；x 分布兩端很少（`[3,23,24,50,48,28,20,4]`），缺少快壓線時往回拉的畫面；y 從 72 到 212 都有，標記遠近不一致。
- `control.py` 新增兩個選項，預設關閉，關閉時和投影片公式一模一樣：
  - `turn_slowdown`：`speed_eff = speed·max(0, 1 − k·|angle|)`。
  - `allow_reverse`：馬達下限改成 −1。
  - live_demo 加了「轉彎減速 k」滑桿、「內側輪可反轉」開關，左右馬達讀數改成 −1~1，另外顯示實際 speed。CSV 多了 `speed_eff`、`turn_slowdown`、`reverse` 三欄。
- 換模型後畫面持續延遲：jetbot 的 `appsink` 沒有設 `drop`，載入模型時 GIL 被佔住，相機執行緒停下、畫面堆積，之後永遠消化不掉。修法：
  - 每個相機來源都加了 `flush()`。jetbot 來源用 stop + start 重啟管線，並等到新畫面進來；opencv 來源設 `BUFFERSIZE=1`，再一直 grab 到真正需要等待為止。
  - 換模型的順序改成：載入 → warmup 3 次 → flush → 開始使用。由 `FLUSH_ON_SWITCH` 控制。
  - 新增 `'csi'` 來源：自己建 GStreamer 管線，`appsink drop=true max-buffers=1 sync=false`。**沒有在實機上測過**。
  - 畫面和讀數最多每秒更新 `DISPLAY_FPS=15` 次（控制仍然每幀都做），避免 Wi-Fi 送不完、在瀏覽器端排隊。
- 已測（假的 jetbot 模組，`fakejet/`：appsink 式的無上限佇列，讀取速度等於相機速度，載入時讓相機停 2 秒）：
  - 不 flush：換模型前畫面落後 2.07 秒（第一次載入），換模型後 4.03 秒，而且會累加。
  - flush：0.08 秒 → 0.09 秒 ✅
  - 新的控制選項有正確傳到控制器；vermin 檢查 3.6 相容 ✅
- 沒有實機驗證：jetbot `Camera.stop()` / `start()` 重啟在 Nano 上是否穩定、要多久；`'csi'` 管線字串（照 jetbot 0.4 的預設：3280×2464、sensor-mode 3）。

## 第五階段（preprocessing.py，2026-11-02；ROI／固定 y／排除清單已被第九階段取代）

使用者要求：在 data loader 和 augmentation 之間加一個 `preprocessing.py`，並更新 ipynb 和文件。

- 分類：標籤清理、ROI、固定 y 屬於前處理，這次已實作。合成偏離畫面（隨機）屬於 augmentation，Huber loss 是訓練設定，推論平滑屬於控制，這三項都**還沒做**。
- `Preprocessor(roi_top=0, fixed_y=None, exclude=None)`：三個開關全關時不做任何處理。
  - 訓練：`__call__(PIL, x, y)`。順序是先 fixed_y，再裁切並換算標籤。
  - 車上：`apply_frame(frame)` 走同一段 PIL 程式，`to_full(xy)` 把預測點換算回完整畫面座標。
  - `config()` 存進 `.json` 的 `preprocessing` 欄位（含 `exclude_path`），`from_config()` 讀回來；舊模型沒有這個欄位＝不處理。
- `data_loader`：切分先在全部 200 張上做，再從兩邊拿掉排除的圖，所以有沒有排除，驗證集都是同一批圖。
- `train.py`：新增 `--roi-top`、`--fixed-y`、`--exclude`。檔名和 label 會帶上前處理的 tag。`--base` 會沿用 baseline 的前處理設定和排除清單（如果檔案還在）。
- `live_demo`：載入模型時建立對應的 Preprocessor，推論前套用；預測點換算回完整畫面後再給控制和顯示。被裁掉的部分變暗，並畫一條青色線。benchmark 也有套用前處理。
- `camera.draw_overlay(..., roi_top=0)` 新增畫出 ROI 的功能。
- 已測：
  - 標籤換算和 `to_full` 來回一致，誤差 0；fixed 0.65 + roi 0.3 → 標籤落在裁切後的正中間，換算回完整畫面是 0.3 ✅
  - 訓練端和車上端的輸入，同一張圖差 0 ✅
  - 排除清單 2 張：200 → 198 張，切分 179 / 19 ✅
  - `train.py --roi-top 0.3 --fixed-y 0.65 --exclude … --general --prune 0.3 --onnx` 3 epochs：val 0.0275 ✅；`--base` 沿用前處理和排除清單 ✅
  - `preprocessing.py review --model …` 產生依誤差排序的總覽圖 ✅
  - notebook（folder 相機）：新模型 roi 0.3 / fixed_y 0.65 有套用、畫面上方有變暗；換回舊模型時 roi 0 ✅；vermin 3.6 ✅

## 第六階段（資料收集檢查與修正，2026-11-02）

檢查 `project4_data_collection_gamepad.ipynb` 的發現：
- 200 張中只有 2 張 y=145（自動標記），**198 張是手動點的**，y 從 72 到 212，沒有統一規則。
- 自動標記（`detect_indoor` + 65% 高度取中點）在舊資料上只有 74/200 有效，跟手動標籤 x 的差距中位數 14 px。
- 只能直線前進，偏離／回正的畫面要手動擺；搬資料時 `metadata/` 沒有一起複製；只擋同一幀，不擋近似重複；手動點選用 widget 設定寬度換算座標（瀏覽器縮圖時會偏）；相機還沒出影格時直接報錯。

做了什麼：
- `lane_label.py`：把偵測程式從 notebook 搬出來，演算法**維持原樣**；`compute_midpoint()` 取代 `draw_lane_midpoint` 的計算部分；新增 `draw_guides()`；`python lane_label.py eval [--sheet]` 離線評估。
  - **試過但沒採用**：(a) 從畫面底部往上追蹤膠帶，取代用畫面中線分左右 → 72 vs 74，沒有改善；(b) 只有一條線時用「半個車道寬」推估 → 彎道會指錯方向，誤差中位數 60 px。原因是彎道前方膠帶接近水平、內側膠帶在畫面外，在固定高度上本來就沒有中點。結論：彎道要靠手動點選加上固定規則。
- 收集 notebook（「Provided setup cell. Do not modify.」那兩格沒有動）：
  - 手動點選**鎖定 y 在 far_y=0.65**（`MANUAL_LOCK_Y`，介面有勾選框），`label_source='manual_click_y_locked'`，metadata 多記 `y_locked`。
  - 左圖顯示 65% 參考線，只畫在顯示圖上；存檔用的 `raw_jpeg` 不變（已測：等於原 frame 的 JPEG）。
  - 點選座標用 click event 的 `width`/`height`（widget JS 會送出實際顯示大小）換算，沒有的話退回 widget 寬度。
  - 「標籤 x 分布」HTML 長條圖（`X_BINS=8`），存檔後更新並標出剛存的那一格。
  - 近似重複：32×32 灰階平均差小於 `NEAR_DUP_THRESHOLD=3.0` 時先擋，同一幀再按一次才存；重開 kernel 會讀最新一張存檔來比較。
  - 相機沒有影格時等待，最多 10 秒。
  - markdown 說明、拍攝建議、搬資料要連 metadata 一起，都更新了。
- `data_loader.split_by_session()` / `make_loaders(split='session')` / `train.py --split session --metadata --segment-gap`：照 session 和時間間隔分段，整段放進 val；一定會留資料給 train；只有一段時報錯。切分資訊寫進模型 .json 的 `split`。
- README（新增「資料收集」小節、`--split`）、`使用說明.txt`（開頭新增「〇、這次更新」）。

已測：
- `lane_label.py eval`：74/200、差距中位數 14 px，和原 notebook 的程式結果完全相同 ✅
- 收集 notebook 用假的 jetbot / ClickableImageWidget 透過 nbclient 執行（測試腳本 `collect_test.py`，假模組在 scratchpad 的 `fakecollect/`）：
  - 等待相機 → 恢復 ✅；顯示圖 ≠ 存檔圖、存檔圖＝原 frame ✅；自動存檔 ✅
  - 近似重複第一次擋、第二次存，換場景直接存 ✅
  - 顯示為 112 px 時點 (30,20) → x=60、y 鎖在 145 ✅；舊版 widget 沒有 width → 用 224 換算 ✅
  - metadata 欄位正確、`_thumb` 不會寫進 JSON、x 分布會更新 ✅
- session 切分：200 張模擬 33 段 / 3 個 session / 5 張沒有 metadata → 179/21，沒有任何一段跨兩邊 ✅；notebook 格式的 metadata 讀得懂；只有一段時給出清楚的錯誤 ✅；`train.py --split session` ✅；預設 random 沒有改壞 ✅
- vermin：收集 notebook 的程式碼 3.5、其他模組 3.x ✅（板子是 Python 3.6.9，見 notebook metadata）

沒有實機驗證：收集 notebook 在 Nano 上的實際操作（手把、ClickableImageWidget 的版本是否會送 width）。

## 第七階段（手把自動連線與綁定，2026-11-02）

- 查了 ipywidgets 前端原始碼：`ControllerModel.initialize()` 在前端建立時就會開始 `wait_loop`（用 `requestAnimationFrame` 輪詢 `navigator.getGamepads()[index]`），不需要顯示 view；斷線時 `reset_gamepad()` 會回到 `wait_loop`。瀏覽器規定按過鍵才讀得到手把，這一步省不掉。
- 收集 notebook：
  - `GAMEPAD_INDEX=None` → 建立 0~3 號四個 `Controller`，介面用 `controller_box` 只顯示目前使用中的那一支。
  - `GamepadBinding(lane, controllers)` 改寫：監看每支的 `connected` / `buttons`，第一支「已連線且按鍵數量夠」的就自動綁定；使用中的那支斷線 → 解除綁定、停車、改用另一支已連線的（如果有）；按鍵列表變了 → 自動重綁；按鍵不足會提示；重新執行那一格時，已經連著的手把會直接綁定。每次綁定都會先 `stop_all()`（取消允許移動）。
  - 「綁定手把」按鈕改成「重新綁定手把」，會重新讀取按鍵編號。
  - markdown、`使用說明.txt`、README 都更新了。
- 已測（`gamepad_test.py`，在 kernel 裡用 `set_trait` 模擬前端送來的更新）：2 號連上 → 自動綁定 ✅；13 / 5 / 1 號鍵分別觸發拍照 / 前進 / 停止 ✅；斷線 → 解除綁定、停車 ✅；0 號重連（先送 connected 再送 buttons）→ 自動重綁並可拍照 ✅；只有 4 個按鍵 → 提示 ✅；重新建立時手把已連著 → 直接綁定 ✅；改按鍵編號後手動重綁 ✅。`collect_test.py` 回歸測試全過 ✅；vermin 3.5 ✅。
- 沒有實機驗證：Nano 上舊版 ipywidgets 的 Controller 行為（推測相同）、實體手把。
