# 歷史紀錄 · PROJECT4 TRAINING

原 HANDOFF 的紀錄，現行入口見 [HANDOFF](../HANDOFF.md)。

## 第十七階段（訓練實驗 notebook，2026-11-03）

使用者要求：寫一份 ipynb 跑訓練，每格一個訓練指令（`epochs = ...`、`model = ...`），印 test 結果；Run All 時先檢查同名檔案，已訓練過就不重訓；安裝環境的指令也要寫進去。使用者選擇：檔名自動由設定產生、跳過時印上次的 test 結果、要總表、實驗放 5 種網路＋augmentation 比較、不剪枝。

- 新增 `project4/train_experiments.ipynb`（17 格）：第 0 節安裝（沒有 pip 時先 `ensurepip`）、共用設定與 `run()`、5 種網路、ResNet-18 × 4 種 augmentation、總表。
- `run()` 用 subprocess 呼叫 `train.py --name <自動檔名>`，即時印出訓練 log；失敗時丟例外，讓 Run All 停在那一格。
- 單一 seed 檢查 `<name>_base.pth` + `.json`；多 seed 檢查 `<name>_seeds.json`，印平均 ± 標準差。
- `requirements-pc.txt`：`opencv-python` → `opencv-python-headless`（sandbox 測試時一般版缺 libGL 無法 import）。
- 已測（sandbox，1 epoch、真實 splits）：第一次 Run All 每個實驗都有訓練，與前面重複的 resnet18+general 自動跳過；第二次 Run All 全部跳過並印出相同結果；2 個 seed 的路徑和總表正確。

## 第十八階段（augmentation 改成 powerset、移除車上輸入干擾，2026-11-04）

使用者要求：augmentation 只剩一個開關（開 / 關），各方法沒有自己的開關；開的時候用 7 種方法（翻轉、旋轉、裁切、顏色、噪聲、模糊、壓縮）的 powerset 擴張訓練集；新增隨機方向的動態模糊；batch size 預設 16、epochs 10；車上推論**不應該主動加噪聲**。使用者選擇：組合內參數每次隨機、保留空集合（原圖）、模糊 3~15 px、方向 0~360°。

背景：使用者第十七階段的訓練結果（1660 Ti，單一 seed）是 resnet18 none 20.5 px 反而比 gen 26.7 px 好；舊版 `general` 每張圖都會做顏色抖動，所以訓練時完全看不到原圖。

- `augmentation.py`：`Augmenter(enabled)`，`aug(image, x, y, subset)`；`METHODS`、`SUBSETS`（128 種，空集合在 index 0）、`n_variants`、`tag()` = `aug` / `none`。新增 `motion_kernel()`、`motion_blur()`（cv2.filter2D，邊緣鏡像）。方法順序固定：flip → rotate → crop → color → noise → blur → compress。拿掉所有「機率觸發」（perlin_p、compression_p、hflip_p）；壓縮內部仍是 JPEG / 144p 各一半。
- `data_loader.py`：開 augmentation 時 `len = 圖片數 × 128`，樣本 `i` = 第 `i % 圖片數` 張圖 + `SUBSETS[i // 圖片數]`；`make_loaders(directory, augment, ..., batch_size=16)`；`split_info.train` 記的是圖片數。
- `train.py`：`--augment` 取代 `--general/--perlin/--compression`；`--batch-size` 預設 16；`.json` 的 `augmentation` = `{enabled, method: powerset, methods, variants_per_image, tag}`，另記 `n_train_samples`；`--base` 讀舊 `.json` 時任一舊開關為真就當作開。
- `resnet18.py`、`mobilenet_v2.py`：`DEFAULTS["epochs"]` 70 → 10（其他三個網路沿用 resnet18）。finetune 仍是 15 epochs，沒有改。
- `camera.py` 刪掉 `degrade()`；`live_demo.ipynb` 刪掉兩個「輸入干擾」按鈕、迴圈裡的 `degrade` 呼叫、CSV 的 `perlin` / `compression` 欄。車上畫面現在是 `camera.read()` → `mark_lanes` → 推論，中間沒有其他改動。
- `train_experiments.ipynb` 重新產生（18 格）：`run(arch, epochs, lr, augment, batch_size=16, seeds)`；第 1 節 5 種網路 augmentation 開、第 2 節 5 種網路 augmentation 關。舊的輸出（第十七階段的結果）不在新 notebook 裡；`models/` 裡的舊檔名（`_gen_e70_..._bs8`）不會和新檔名衝突。
- `preprocessing.py` 說明文字、README 同步更新（README 也回答了「這樣還算 augmentation 嗎」：算，offline augmentation）。
- 已測（sandbox CPU，每個 split 3 張）：`len` = 384、128 種組合都產生 224×224 且標籤在畫面內、空集合回傳原圖；`train.py --arch resnet18_dsnt --augment --epochs 1 --prune 0.3` 完整跑完；`--base` 沿用 `aug` 設定；7 種方法各自和全部疊加的預覽圖目視正確（標籤跟著翻轉 / 旋轉 / 裁切移動）。
- 訓練量：一個 epoch 277 × 128 = 35,456 張；10 epochs ≈ 22k 步（batch 16），約為舊設定（70 epochs × 277 / 8 ≈ 2.4k 步）的 9 倍。

## 第十九階段（augmentation 改成最多疊 2 種方法，2026-11-04）

使用者回報開了 augmentation 表現不好，懷疑旋轉 / 裁切後座標沒跟著動。

- 驗證標籤跟隨（在標籤位置畫高斯亮點，變換後量亮點中心，各 300 次）：翻轉 / 旋轉平均 0.02 px；裁切平均 0.05 px，最大 2.4 px（亮點在裁切框邊緣被切掉一半，量測誤差，不是 bug）；三者疊加平均 0.06 px。座標有正確跟著動。
- 推測主因是完整 powerset 太重（平均每張疊 3.5 種、7/8 的圖含模糊 / 壓縮 / 噪聲）；一般做法（AutoAugment 2 種、RandAugment 1~3 種）一張只疊少數幾種。使用者同意改成最多 2 種。
- `augmentation.py`：`MAX_METHODS = 2`，`SUBSETS` 只留大小 ≤ 2 的組合：原圖 1 + 單一 7 + 兩兩 21 = 29 種；`tag()` 改成 `aug2`（和舊的 128 種 `aug` 檔名分開，notebook 不會誤跳過）。`.json` 多記 `max_methods`。
- `data_loader.py`、`train.py` 說明、README、notebook 文字同步（×128 → ×29）。notebook 重新產生。
- 一個 epoch 277 × 29 = 8,033 張；預設 10 epochs、batch 16 ≈ 5k 步，約為舊設定（2.4k 步）的 2 倍。
- 已測：29 種組合都能跑、tiny split 長度 3 × 29 = 87。
- `train_experiments.ipynb` 的實驗依使用者要求換成 5 種網路 × augmentation 開 × 10 epochs（檔名 `<網路>_aug2_e10_lr0.001_bs16_seed0`），拿掉 augmentation 關的那 5 格。

## 第二十階段（移植隊友流程 ① 的訓練方式，2026-11-10）

使用者對結果不滿意，討論後決定先移植隊友流程 ① 的訓練方式（網路維持簡單）。使用者選擇：直接取代課程那套、超參數用常見值（隊友的 experiments.json 不在 zip 裡）、loss 預設 MSE 可選 Huber、MobileNetV2 比照 ResNet 部分凍結。

- 背景：使用者用 70 epochs 跑的 aug2 結果（`a99f7be`）：coord_dsnt 21.0、dsnt 22.5、resnet18 22.9、coord 24.4、mobilenet 24.8 px；x 誤差 9~12 px、y 16~21 px（y 約是 x 的兩倍）。
- 新增 `training.py`：`fit()` 共用迴圈。部分凍結（`TRAINABLE` 前綴；原本就凍結的參數不會被解凍，結束時恢復原本的 requires_grad）、BN 全部 eval、AdamW 兩組 lr（head = lr、backbone = lr × 0.1）、weight decay 1e-4、cosine 到 1e-6、clip 5、MSE 或 Huber（beta 0.1）、用 validation `mean_px` 挑模型、`min_epochs` 10 後 `patience` 5 提早停止、非有限 loss 直接報錯。回傳的 metrics 多 `best_epoch`，history 多 `lr`。
- `resnet18.py`、`mobilenet_v2.py`：`train()` 改呼叫 `training.fit`；`DEFAULTS` 加 `backbone_lr_scale`、`weight_decay`、`patience`、`min_epochs`；新增 `TRAINABLE` / `HEAD`。MobileNetV2 訓練 `features.0`、`features.11~18`、`classifier`。
- `resnet18_dsnt.py`：`TRAINABLE = backbone.conv1/layer3/layer4 + head`、`HEAD = head`；`make_loss(..., coordinate)` 座標項可選 MSE / Huber。`resnet18_coord.py`、`resnet18_coord_dsnt.py` 轉傳 `loss`。
- `train.py`：`--loss mse|huber`；`.json` 多 `training`（recipe 與數值）。剪枝後 finetune 也用同一套（lr = finetune_lr）。
- `train_experiments.ipynb`：每格多 `loss = "mse"`，檔名多 loss 一段（`resnet18_aug2_mse_e10_...`），不會和舊訓練方式的檔案撞名。
- 已測（sandbox CPU，tiny split）：5 個網路各跑 2 epochs，被改到的參數全部在 `TRAINABLE` 內、BN running stats 沒變、DSNT 固定層仍 requires_grad=False、結束後 flag 恢復；提早停止（patience 2、min 3）在第 4 epoch 停；`train.py --augment --loss huber --prune 0.3` 完整跑完；notebook `run()` 第二次正確跳過。
- 注意：預設 epochs 10 = `min_epochs`，所以 10 epochs 時提早停止不會觸發；要讓它作用，epochs 要設大一點（例如 30~70）。

## 第二十一階段（車上容器沒有 UTF-8 語系，2026-11-10）

- 車上 Jupyter 的 docker 容器語系是 ASCII：`convert_trt.py` 寫 `.json`（含中文 sanity 訊息）時出現 `UnicodeEncodeError`。
- 修正：所有文字檔的 `open()` 都指定 `encoding="utf-8"`（`loader.write_meta/read_meta`、`data_loader`、`train.py`、`live_demo` 的 CSV、`check_trt_coord.py`）；`convert_trt.py` 的 stdout 不是 UTF-8 時改包成 UTF-8。
- 已在 `LANG=C` 下驗證讀寫和印出中文都正常。
- 之後再改成不寫中文：`sanity.py` 的三個訊息改英文（所有 `.py` 現在都是純 ASCII）；`.json` 拿掉 `ensure_ascii=False`，一律只輸出 ASCII。`live_demo` 介面上的中文（按鈕、狀態文字）只顯示在瀏覽器，不寫檔、不印到終端機，保留。
- 車上要在 Jupyter 容器裡跑（SSH 的 `/usr/bin/python3` 沒有 torchvision、jetbot）；板子家目錄 = 容器的 `/workspace`。

## 第二十二階段（嚴格檢討後的 2、3 項：對照組、多 seed、轉向角、測試、版本，2026-11-16）

背景：車上 `convert_trt.py` 已成功轉出 TRT（使用者回報「轉換完成」，總結數字還沒貼）。使用者要求嚴格檢討，選做第 2 項（多 seed、轉向角誤差、不標車道線對照）和第 3 項（測試和產生器進 repo、`.json` 記 commit），並要求解決 augmentation 開／關訓練量不同的問題。

- `train.py --no-lanes`：原圖訓練。`data_loader`（`XYDataset` / `make_loaders` 的 `lanes`）、`sanity.make_sanity(lanes=)`、`.json` 的 `preprocessing = {"method": "none"}`、檔名 `_nolane`；`--base` 沿用 baseline 的設定。`live_demo` 依模型 `.json` 決定每幀要不要標（`state['lanes']`），舊模型照舊會標。
- `train.py --early-stop`：**提早停止改成預設關閉**（使用者指定用 `--early-stop` 打開）。`training.fit(early_stop=False)`，五個網路的 `train()` 都多 `early_stop` 參數。`.json` 的 `training.early_stop`。
- 公平比較：augmentation 開 5 epochs 和關 145 epochs 都是 40,165 個樣本（277 × 29 × 5 = 277 × 145）。
- `metrics.py`：`angle_deg`、`p95_angle_deg`（用 `control.py` 隊友公式換成角度再相減；停車線以下夾到 v = 0.98）。`train.py` 的 log、seed 總結都有。
- `version.py`：`code_version()`（git commit + dirty，只看 project4/ 的已追蹤檔），`.json` 的 `code_version`；`live_demo` 資訊列顯示比對結果（綠＝同一個 commit，橘＝不同／未知）。
- `resnet18_coord.py`、`resnet18_coord_dsnt.py` 補上 `TRAINABLE` / `HEAD`（和原本實際使用的一樣，方便測試和閱讀）。
- `tools/make_train_experiments.py`：notebook 產生器進 repo。`train_experiments.ipynb` 重新產生：第 1 節 aug 開 e5、第 2 節 aug 關 e145、第 3 節 aug 開 e5 不標車道線，每個 seeds 17 / 29 / 43，總表多轉向角。檔名 `<tag>_<aug>[_nolane]_<loss>_e<E>_lr<lr>_bs<bs>[_es]`（多 seed 沒有 seed 段）。之前給使用者的單 seed 指令產生的 `_seed0` 檔案不會被 notebook 重用。
- `tests/`（unittest，17 個測試，約 10 秒，不需要資料／GPU／網路）：`python3 -m unittest discover -s tests`。augmentation 標籤追蹤（翻轉有 ~1 px 的像素中心慣例差，容許 1.5 px）、訓練路徑 = 車上路徑、部分凍結 / BN / DSNT 固定層、early stop 開關、轉向角 = control.py、sanity lanes、版本比對、所有 `.py` ASCII、`.json` ASCII、notebook = 產生器。
- 驗證：17 個測試全過；`train.py --arch resnet18_dsnt --no-lanes --early-stop --seeds 1 2 --prune 0.3` 端到端跑完，`.json` 有 `preprocessing none`、`code_version`、`early_stop`、角度指標；`--base` 沿用 no-lanes；所有輸出模型 `load_model` + `sanity.check` 通過。`live_demo` 只確認 cell 能編譯，沒有實際跑。

## 未完成 / 未驗證

- 隊友流程 ① 的訓練方式已移植（第二十階段），但還沒在 GPU 上用真實資料訓練、和舊結果比較。
- CoordConv / DSNT 還沒有用真實資料完整訓練過，也還沒在車上轉 TRT（離線模擬全部 OK）。
- **TensorRT 路徑完全沒有測過**（sandbox 沒有 GPU／TensorRT）：`load_model` 讀 TRT `.pth` 的部分、`_trt_input_dtype`、`TRTModule` 跟 trtexec 建出的 explicit-batch engine 是否相容（前次交接列的最大風險）。
- **Nano 實測進度**：使用者在板子上跑過 live_demo，修好舊版 torchvision 的 `TypeError` 後，模型能載入、畫面能更新（第三階段）。以下**還沒在板子上驗證**：
  - 換模型時的 flush（jetbot `Camera.stop()` / `start()` 重啟要多久、穩不穩）、`'csi'` 來源的 GStreamer 管線字串。
  - 髮夾彎擴充（轉彎減速、內側輪反轉）的實際行駛效果。
  - 前處理在板子上的速度（每幀都做）與效果。
- 第十七階段的正式訓練結果已回報（見第十八階段背景），但都是單一 seed、舊版 augmentation；使用者用 128 種組合的版本訓練過 5 epochs（`_aug_e5_`），表現不好；改成 29 種（`aug2`）後還沒在 GPU 上訓練過。
- 剪枝後的 finetune 仍是 15 epochs；augmentation 開時每個 epoch ×128，要不要一起降低還沒決定。
- 還沒做的訓練改進：合成偏離畫面（augmentation）、Huber loss、推論平滑。
- live_demo 的測試腳本（假 jetbot、nbclient 模擬）和產生器 `make_nb.py` 沒有進 repo，`live_demo.ipynb` 直接修改。`train_experiments.ipynb` 的產生器已進 repo（`tools/make_train_experiments.py`，第二十二階段）。
- live_demo 的 `--no-lanes` 切換和版本比對只確認能編譯，還沒在車上或模擬器跑過。

## 測試指令與結果

以下是第一階段的測試；之後各階段的測試寫在該階段的「已測」裡。

Python 環境：`/tmp/claude-1000/.../scratchpad/venv`（Python 3.12，torch 2.15 CPU from PyPI，torch-pruning 1.6.0）。

```bash
# 1. Python 3.6 相容性（Nano 端模組）
vermin --no-tips -t=3.6- model.py control.py camera.py compression.py augmentation.py
# → Minimum required versions: 3.3  ✅

# 2. 真實資料 smoke test（200 張 → 180 train / 20 val）
python train.py --general --perlin --compression --epochs 2 --prune 0.3 --finetune-epochs 1 --onnx --workers 2 --out <tmp>/models
# → base val 0.0867；剪枝 30%：MACs 1.82G→0.84G、params 11.18M→5.27M，finetune 1 epoch 後 val 0.0435  ✅ 約 50 秒
python train.py --base <tmp>/models/resnet18_gen+perlin+comp_base.pth --prune 0.5 --finetune-epochs 1
# → MACs 1.82G→0.49G、params 11.18M→2.80M；檔名、augmentation 沿用 baseline 的 .json  ✅

# 3. 一致性
# - load_model 用 shape 重建 base / pruned30 → 與 onnxruntime 最大差 ~1e-7，opset 11，
#   op 只有 Add/Conv/Flatten/Gemm/GlobalAveragePool/MaxPool/Relu  ✅
# - 訓練前處理 (data_loader) vs 相機前處理 (camera.preprocess) 同一張圖：差 0  ✅
# - 控制：目標在右 (x=0.5,y=0.25)→ 左 0.63 / 右 0.00（右轉）；目標在左 → 左 0 / 右 0.74  ✅
# - augmentation 幾何標籤誤差平均 0.65 px  ✅

# 4. live_demo.ipynb 用 nbclient 無頭執行（CAMERA_SOURCE='dummy'、USE_ROBOT=False）
# → 推論 ~33 FPS（CPU）；未勾允許移動時馬達 0、勾了才送值；切模型＋輸入干擾正常；
#   停止後馬達 0、允許移動取消；CSV 263 行；benchmark：pruned30 12 ms、base 43 ms（CPU）  ✅
```

## 下一步

1. 使用者在本機開 `live_demo.ipynb` 看介面有沒有問題（PC 沒有 TRT，下拉選單會是空的；要看推論畫面可以暫時把 `MODELS_DIR` 改成 `models`，`CAMERA_SOURCE` 改成 `'opencv'` 或 `'folder'`）。
2. 補齊那 17 張壞檔（請隊友重傳），解壓到 `project4/data/splits/`；PC 上用 `--data data/splits` 訓練，用 test 的像素誤差（可加 `--seeds 0 1 2`）比較各種 augmentation 和模型。
3. 板子上跑 `python3 convert_trt.py`，驗證 torch2trt 轉換和 sanity 比對（風險最高）；失敗就試 `--method trtexec`。驗證換模型的 flush。
4. 在跑道上調控制參數（隊友的起始值還沒調過）；比較隊友公式和投影片公式。
5. 板子上比較 ResNet-18 和 MobileNetV2 的延遲（`convert_trt.py` 的 `trt_validation` 和 `benchmark()`）。
6. 車上跑 `python3 check_trt_coord.py`，確認 4 個 ResNet 網路在真的 TensorRT 上 OK（離線模擬已全部 OK）；結果貼回來。
7. 用新的 `train_experiments.ipynb`（5 種網路 × augmentation 開 / 關）正式訓練，比 test 像素誤差（建議 `--seeds 17 29 43`，和隊友一樣）。DSNT 運算量約 1.7 倍，要看 Nano 的延遲。
8. 用新的 `train_experiments.ipynb`（第二十二階段：aug e5 / 無 aug e145 / 不標車道線，各 3 seeds）訓練，比 test 的像素和轉向角誤差（平均 ± 標準差）。
9. 嚴格檢討的其他項目還沒做：多拍資料並照拍攝段落重切 train/val/test（可能有資料洩漏）、augmentation 設計和其他做法比較、Nano 上的延遲 vs 誤差、PID 從 CSV 分析、部署自動化、HANDOFF 精簡。pure pursuit：使用者決定**不做**（2026-11-03）。
