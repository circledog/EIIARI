# 歷史紀錄 · PROJECT4 MODELS

原 HANDOFF 的紀錄，現行入口見 [HANDOFF](../HANDOFF.md)。

## 第八階段（刪除資料收集、前處理開關，2026-11-02；前處理旗標已被第九階段的 `--lanes` 取代）

使用者要求：「刪掉 data collection」（確認範圍：三個全刪）、「Preprocessing 做成可開關」（確認：訓練用旗標開關）。

- 刪除 `project4_data_collection_gamepad.ipynb`、`data_collection_gamepad.ipynb`（課程原始）、`lane_label.py`，以及只描述收集 notebook 的 `使用說明.txt`。README 的「資料收集」小節、檔案表、已知風險裡的相關內容一併刪除。
- 保留 `--split session`：它只讀 `dataset_xy` 旁邊的 `metadata/*.json`（`session_id`、`captured_at`），不依賴收集 notebook。
- `train.py`：`--roi-top [FRAC]`、`--fixed-y [FRAC]` 變成開關，不給數值時用 `preprocessing.ROI_TOP_DEFAULT=0.3` / `FIXED_Y_DEFAULT=0.65`；新增 `--no-preprocess` 強制全關（也蓋過 `--base` 沿用的設定；baseline 有 ROI 時會印警告）。舊的寫法 `--roi-top 0.3 --fixed-y 0.65` 照樣能用。
- 已測：無參數 → 全關；`--roi-top` → 0.3；`--roi-top 0.4 --fixed-y` → 0.4 / 0.65；`--fixed-y --general` → 0.65；`--roi-top --no-preprocess` → 全關 ✅；以 `--roi-top --fixed-y` 訓練 1 epoch 的 baseline，`--base` 沿用 roi30+fy65、加 `--no-preprocess` 則全關 ✅。

## 第九階段（前處理改成只做車道線標示，2026-11-02；`--lanes` 開關與 `Preprocessor` 類別已被第十階段取代）

使用者要求：「Preprocessing 只做標示車道線，要能處理彎道」，並提供預計訓練的資料（`data.tar.gz`：198 張 224×224 魚眼畫面，另有 16 張 `.ipynb_checkpoints` 不會被讀到）。資料檔名的 xy 就是「綠點」，可以當行進方向的參考，但推論時沒有。確認的決定：結果直接畫在原圖上給模型看；ROI、固定 y、排除清單全部拿掉。

- 資料觀察：134 張 y=112、34 張剛好 (112,112)、16 張 x 在邊緣 0／223（急彎）。白膠帶的 LAB 亮度約 190~240，地板約 60~140；畫面上方有白牆、人、場外的木地板。
- `preprocessing.py` 重寫：`lane_mask()`、`mark_lanes()`、`Preprocessor(lanes, params)`。演算法見檔頭 docstring：亮度門檻加 top-hat 細條紋，再去掉位置高的大片亮區（牆），最後去雜點。kernel 依寬度 /224 等比例縮放。設定是 `{"lanes": bool, "params": {...}}`；舊模型的 `roi_top`／`fixed_y` 會印警告、當作沒有前處理。
- `review` 改成預覽工具：畫出紅色車道線和綠色標籤，`--model` 時依誤差排序；移除 `--exclude`。
- `train.py`：只剩 `--lanes`；`--base` 一定沿用 baseline 的設定（剪枝後的輸入要和 baseline 一致）。`data_loader` 移除排除清單；`camera.draw_overlay` 移除 `roi_top`。
- `live_demo`（`make_nb.py` 重新產生）：`frame = prep.apply_frame(frame)` 後推論並顯示，拿掉 `to_full`；model_info 顯示「前處理：標示車道線」；延遲改稱「前處理+推論」。
- 調整過程：原本的 top-hat 單一 kernel 會在鏡頭前寬膠帶中間挖洞，也會把牆壁和地板交界標進去 → 加亮度門檻；把「厚區塊」一律移除時，會連鏡頭前的寬膠帶一起刪掉 → 只刪位置高的；門檻 floor+45 會把灰色牆腳標進去 → 改成 +70；3×3 opening 會把遠處 1~2 px 的細線刪掉 → 細條紋不做 opening。
- 已測（scratchpad venv）：
  - 198 張：每張都有標出膠帶，0 張的標籤點落在紅色像素上，平均 5.8 ms／張 ✅；逐張看過總覽圖，彎道和髮夾彎都有標出來；剩下的誤判是畫面頂端的人和椅子、場外木地板的雜點。
  - 訓練路徑（PIL RGB → `Preprocessor` → `image_to_tensor`）和車上路徑（BGR → `apply_frame` → `camera.preprocess`）每隔 9 張比一次：最大差 0 ✅
  - `train.py --data <upload> --lanes --general --epochs 2 --prune 0.3 --finetune-epochs 1`：178/20、檔名 `resnet18_lanes_gen_*`、label 是 `pre=lanes`、`.json` 有參數 ✅；`--base` 沿用 lanes ✅
  - `live_demo` 用 nbclient 跑（folder 來源＝新資料、USE_ROBOT=False）：兩個 lanes 模型可以切換，model_info 顯示前處理，顯示畫面有紅色車道線（2.4% 像素），前處理+推論 19~28 ms（CPU），benchmark 正常 ✅
  - `preprocessing.py review`（有無 `--model`）✅；vermin `preprocessing.py camera.py data_loader.py` → 3.3 ✅
- 沒有實機驗證：Nano 上的前處理速度（OpenCV morphology 大約多 10~30 ms，推估）、實際相機畫面（未經 JPEG 壓縮）和訓練圖的差異。

## 第十階段（前處理固定開啟、輸出存成資料夾，2026-11-02；存檔與 `--preprocessed` 已被第十一階段取消）

使用者要求：「Preprocessing 的輸出在哪個資料夾？取消開關，但還是要留前處理過後的檔案。前處理做成函式給 train 叫，直接寫死在裡面，不用開關。」（第九階段的前處理是在 DataLoader 裡即時做的，沒有輸出檔案。）

- `preprocessing.py`：拿掉 `Preprocessor` 類別，改成函式：
  - `preprocess_dataset(src_dir, out_dir=None)`：把每張 `xy_*.jpg` 標好車道線後，存成同名的 PNG 到 `<src_dir>_lanes/`（無損），並寫入 `preprocessing.json`（參數、來源、張數）。已處理過的跳過；原圖不見的會刪掉；參數改了全部重做。
  - `apply_frame(frame)`：車上用，固定參數。
  - `CONFIG`：寫進模型 `.json` 的 `preprocessing`（加上 `dir`）。
  - CLI：`run`（只產生資料夾）、`review`（讀前處理後的資料夾）。
- 輸出放在原資料夾旁邊，這樣 `metadata/` 還是在同一層。`train.py` 的 `--split session` 預設改從 `--data` 找 metadata，所以 `--preprocessed` 指到別處也不受影響。
- `train.py`：拿掉 `--lanes`，新增 `--preprocessed DIR`（輸出位置，不是開關）。一開始固定呼叫 `preprocess_dataset()`，再用輸出資料夾建 DataLoader。檔名回到 `resnet18_<aug>_*`，label 拿掉 `pre=`。
- `data_loader.py`：拿掉 `preprocessor` 參數；`XYDataset` 同時讀 `xy_*.jpg` 和 `xy_*.png`。
- `live_demo`（`make_nb.py` 重新產生）：`from preprocessing import apply_frame as mark_lanes`，每幀固定套用；模型 `.json` 的 `preprocessing.method` 不是 `lane_marking` 時顯示紅字警告。
- 已測：
  - `train.py --data <copy>/dataset_xy --general --epochs 2 --prune 0.3`：產生 `dataset_xy_lanes/`（198 張 PNG＋`preprocessing.json`）；178/20；val loss 和第九階段完全相同（0.14322），表示處理結果一樣 ✅
  - 再跑一次：0 張新處理 ✅；刪掉 1 張原圖再跑：刪掉 1 張 PNG ✅
  - PNG（訓練）和 `apply_frame`（車上）餵進模型的 tensor 最大差 0 ✅
  - `live_demo` 用 nbclient 跑：可以切換模型、畫面有紅色車道線、benchmark 正常 ✅；`review --model` ✅；vermin 3.3 ✅

## 第十一階段（前處理改回即時、新增 MobileNetV2、拆分模型檔，2026-11-02）

使用者要求：
- 前處理不另存，改成即時標車道線。順序確認：先 augmentation 再標線，和車上一致。
- 測試腳本不保留，會在車上實測。
- 新增 other model；檔案名稱要區分，不要再用 `model`。確認：每個模型一個檔。

改動：
- `preprocessing.py`
  - 拿掉 `preprocess_dataset`、`default_output_dir` 和 `run` 子命令。
  - 新增 `mark_lanes_pil()`，給 DataLoader 用。
  - `CONFIG` 多一欄 `order: after_augmentation`。
  - `review` 直接讀原圖、即時標線。
- `data_loader.py`：`XYDataset.load()` 的順序是「讀圖 → augmenter → `mark_lanes_pil`」。驗證集也會標線，但不做 augmentation。只讀 `xy_*.jpg`。
- `model.py` 刪除，拆成三個檔：
  - `resnet18.py`、`mobilenet_v2.py`：各自只有 `NAME`、`FILE_TAG`、`LABEL`、`HEAD_KEY`、`build()`。
  - `loader.py`：`ARCHS`、`build_model`、`detect_arch`、通用的 `rebuild_from_state_dict`（depthwise conv 剪枝後 `groups` 跟著 channel 數）、`load_model`、`list_models`、`read_meta` / `write_meta`。
  - `compression.py` 改成 import `loader`。
- `train.py`
  - 新增 `--arch resnet18|mobilenet_v2`；`--base` 用 `detect_arch` 判斷網路。
  - 拿掉 `--preprocessed`。
  - 輸出檔名改成 `<FILE_TAG>_<aug>_*`（`resnet18_…`、`mobilenetv2_…`），label 改成 `<LABEL> | aug=… | …`。
- `live_demo.ipynb`（直接修改）：import 改成 `from loader import …`，流程說明同步更新。原本的順序已經是「`degrade` → `mark_lanes` → 推論」，不用改。

已測：
- 兩種網路都做了：建立 → 剪枝 30% → 從 state_dict 重建（差 0）→ 匯出 ONNX，和 onnxruntime 比對差 ≤1.2e-7 ✅。`detect_arch` 判斷正確 ✅。
  - ResNet-18：1.82G / 11.18M → 0.84G / 5.27M。
  - MobileNetV2：0.32G / 2.23M → 0.15G / 1.08M。
- `train.py` 加 `--general --perlin --epochs 2 --prune 0.3 --onnx --no-pretrained`，兩種網路都跑完 ✅。另外用 `--base mobilenetv2_..._base.pth --prune 0.5` 剪枝（0.09G / 0.58M）✅。
  - sandbox 連不到 download.pytorch.org，所以沒有測 MobileNetV2 下載預訓練權重。
- 訓練路徑（PIL → mark_lanes_pil → image_to_tensor）和車上路徑（BGR → apply_frame → camera.preprocess）餵進模型的 tensor 最大差 0 ✅。
- `live_demo` 用 nbclient 跑：5 個模型都能載入和切換，畫面有紅線，benchmark 正常 ✅。PC CPU 延遲：MobileNetV2 未剪枝 21.4 ms、剪枝 30% 13.7 ms；ResNet-18 未剪枝 21.4 ms、剪枝 30% 15.9 ms。
- `review --model` ✅；vermin 檢查 loader / resnet18 / mobilenet_v2 / preprocessing / data_loader / camera / compression → 3.3 ✅。

沒有實機驗證：
- MobileNetV2 在 Nano 上走 TensorRT。ReLU6 會匯出成 Clip，TensorRT 有支援。
- 板子上舊版 torchvision 有沒有 `mobilenet_v2`（0.3 版以後才有，JetPack 的版本應該有）。

## 第十二階段（每行加英文註解，2026-11-02）

使用者要求的規則：
- 註解放在所描述那行程式碼的**上一行**，用**英文**。
- 略過：常見的 library import、沒有實質內容的行（單獨的括號、分號、「end of dict」這類收尾）、docstring。

使用者以為之前提過這個要求，但對話紀錄和專案記憶裡都找不到；這次已寫進專案記憶（`line-comment-rule`）。

- 套用範圍：`project4/` 的 10 個 `.py`（augmentation、camera、compression、control、data_loader、loader、mobilenet_v2、preprocessing、resnet18、train），以及 `live_demo.ipynb` 的程式碼格。`train_model.ipynb` 是課程原始範例，沒有動。
- 處理方式：
  - 原本寫在同一行後面的註解，移到上一行。
  - notebook 原本的中文註解改成英文。介面上的中文字串和 markdown 說明不變。
  - `else:`、`except`、`finally:`、裝飾器、`def`、`class` 也都有註解。
  - 本專案自己的模組 import（例如 `from loader import …`）算實質內容，有加註解。
- 驗證：寫了檢查腳本，兩項都通過 ✅
  - 每個檔案、每個 notebook 程式碼格，加註解前後的 AST 完全相同，所以程式邏輯沒有任何改變。
  - 逐行檢查規則：每個需要註解的敘述上一行都是註解，而且沒有寫在同一行後面的註解；結果 0 個問題。
- 另外確認過：註解裡沒有中文；`train.py --arch mobilenet_v2 … --prune 0.3` 能跑完；`live_demo` 用 nbclient 跑正常。
- 順手修正：`compression.wrap_trt_engine` 的 docstring 原本寫 `model.load_model`，改成 `loader.load_model`。
- vermin 對 `train.py` 回報「`compression` 需要 3.14」，這是誤判：Python 3.14 新增了標準庫 `compression`，和本專案的 `compression.py` 同名。腳本所在的資料夾優先，所以實際 import 的是專案的版本；註解前就是這樣。

## 第十三階段（照隊友切好的 train / validation / test 資料夾訓練，2026-11-02）

使用者給了隊友切好的資料 `splits.rar`，內容是 `train/` 277 張、`validation/` 60 張、`test/` 61 張，合計 398 張：原本的 200 張加上新拍的 200 張，比例約 70/15/15。使用者確認的決定：
- 偵測到子資料夾就**自動**照資料夾用，不另外加旗標。
- `test` 只在最後評一次，寫進 `.json`。
- 壞檔跳過並警告。壓縮檔裡有 17 張解不開（train 14、validation 3），看起來是上傳不完整，解出來都是 0 byte。

改動：
- `data_loader.py`
  - 新增 `has_split_folders(dir)`：判斷是否同時有 `train/` 和 `validation/`。
  - `make_loaders` 改成回傳 `(train, val, test, augmenter)`。有子資料夾時照資料夾用（`split_info = {"split": "folders", 各資料夾張數, "skipped_unreadable"}`）；只有單一資料夾時和以前一樣用 random 或 session 切，test 是 `None`。
  - `XYDataset` 先完整解碼每張圖，讀不了的跳過，每個檔案只警告一次（`n_skipped`）。
- `train.py`
  - 新增 `report_test()`：base 和每個剪枝模型在 finetune 完、存檔前各評一次 test loss，印出來並寫進 `.json` 的 `test_loss`（沒有 test 時是 `null`）。用 `--base` 時也會印出 baseline 的 test loss。
  - 新增 `n_test`。有子資料夾又指定了 `--split` 或 `--val-ratio` 時，會印出提示說這兩個旗標被忽略。
- `live_demo.ipynb`：模型資訊列多顯示 `test loss`。
- README 已更新。

注意：新拍的那批是連拍，有 14 組相鄰的連續畫面（前後不到 2 秒）被分到不同資料夾，val 和 test 會稍微偏樂觀。使用者同意照隊友的分法用，不重切。

已測（sandbox，CPU）：
- `train.py --data splits --arch mobilenet_v2 --epochs 1 --prune 0.3 --finetune-epochs 1 --no-pretrained --workers 0`
  - 結果：263 train / 57 val / 61 test，跳過 17 張壞檔，有印出警告。
  - base 和 pruned30 都有印出 test loss，`.json` 裡有 `split`、`n_test`、`test_loss`。✅
- 指定 `--val-ratio 0.2` 時會印出被忽略的提示。✅
- 舊的單一資料夾：照常隨機切，`n_test` 是 0。✅
- 註解規則檢查（data_loader、train、live_demo）：0 個問題。✅
- sandbox 的共享記憶體太小，batch 32 加上多個 worker 會出現 `No space left on device (shm)`；這是 sandbox 的限制，PC 不受影響，改用 `--workers 0` 測。

## 第十四階段（移植隊友部署包的功能、重構訓練、新版 live_demo、TRT 轉換腳本，2026-11-03）

使用者提供隊友的部署包 `jetbot_bundle_spatial_single.zip`（只有部署用程式，沒有訓練程式；壓縮檔裡少了權重檔 `best_steering_model_xy.pth`）。比較後使用者決定全部移植。使用者的要求和決定：
- 每個網路的訓練流程寫在各自的檔案裡，成為一個函式；`train.py` 依任務呼叫不同網路。
- 多 seed 訓練做成 parser 選項。
- 控制選項一律是按鈕或滑桿。控制公式先用隊友的。
- `live_demo`：「允許移動」改成單一按鈕（按一下開始、再按一下停止，顏色和文字跟著變）；載入模型就開始推論，停車不停推論；移除「開始推論」按鈕；沒有車也要能看介面；沒有鏡頭時顯示「未連接鏡頭」；一開始顯示「未載入模型」，等使用者選。
- **下拉選單只列 TRT 模型**。新增車上轉換用的 `.py`；上傳的模型和轉換後的模型放在兩個資料夾（`models/`、`models_trt/`），都進 gitignore。
- CoordConv 沒有移植（第一題使用者沒有回答，之後要的話再加）。

改動：
- `resnet18.py`、`mobilenet_v2.py`：新增 `DEFAULTS`（epochs 70、lr 1e-3、finetune 15 / 1e-4）和 `train()`（Adam + MSE，依 validation MSE 保留最好的 epoch，記錄 val 像素誤差）。
- `metrics.py`（新）：`evaluate()` 回傳 mse、mae_x_px、mae_y_px、mean_px、p95_px（1 單位 = 112 px）。`mse` 和舊版 `evaluate` 的數值相同。
- `sanity.py`（新）：`file_sha256`、`make_sanity`（8 張 validation 畫面，標完車道線後存 PNG base64，加上 CPU FP32 的輸出）、`check`（FP32 容許 1 px，FP16／TRT 容許 2 px；結果是 passed／failed／missing）。
- `train.py`：
  - 改成呼叫 `arch.train()`；`--epochs` 等參數不給時用網路的 `DEFAULTS`。
  - `--seeds`（多 seed，檔名加 `_s<seed>`，輸出 `<name>_seeds.json` 平均 ± 標準差）。`--split-seed` 取代 `--seed`，切分保持固定。
  - `.json` 新增 `val_metrics`、`test_metrics`、`weights_sha256`、`sanity`（約 0.9 MB）。`best_val_loss`、`test_loss` 保留（MSE）。
  - `--base` 不能和多個 seed 一起用。
- `loader.load_model`：`.json` 有 `weights_sha256` 時先比對。`compression.wrap_trt_engine` 會寫入新檔的 SHA256。
- `control.py`：改寫成 `SteeringController.update(xy, now) -> (left, right, status)`。隊友公式（預設）／投影片公式、角度低通、PID（D 為每秒、I 限制 ±0.3）、速度介於 min／max、轉彎減速、slew、馬達上限 0.4、內側輪反轉；NaN／超出範圍／目標太近時回傳非 ok。`PDController` 和 `model_output_to_xy` 已移除。
- `convert_trt.py`（新，車上用）：預設 torch2trt（FP16，從 `.pth` 重建）；`--method trtexec`（需要 `.onnx`）。先檢查來源 SHA256 → 轉換 → 寫 `.json`（label 加「| TensorRT」、新 SHA256）→ 從硬碟重新載入 → sanity 比對 → 量延遲 → 寫入 `trt_validation`。已轉過的會跳過（`--force` 重轉）；一個失敗不影響其他。
- `live_demo.ipynb`：重寫，功能見上方「live_demo.ipynb 功能」。
- `camera.draw_overlay`：預測是 NaN／inf 時不畫（見下方「已測」）。
- `.gitignore` 加上 `/models_trt/`。README 全面更新。

**更正**：上一輪我跟使用者說投影片公式在目標點偏低時「目標在右卻往左轉」，這是錯的。實際上分母變負時，角度會超過 ±90°（轉太多），只有 x 接近 0 時才會在 ±180° 之間跳。`control.py` 的 docstring 和 README 已經寫成正確的說法。

**控制公式會不會影響訓練**：不會。模型學的是畫面到目標點，和控制無關，換公式不用重新訓練。

已測（sandbox，CPU）：
- `train.py --data splits --arch mobilenet_v2 --epochs 1 --prune 0.3 --finetune-epochs 1 --seeds 0 1 --onnx`：兩個 seed 都完成，印出 val／test 的平均 ± 標準差，`_seeds.json` 有寫出。seed 0 的 val MSE 和上一輪單 seed 相同（0.14252），可以重現。✅
- sanity：同一個模型差 0.000 px（通過）；換成另一個 seed 的權重差 24.4 px（失敗）；`.pth` 換掉但 `.json` 沒換時，SHA256 拒絕載入。✅
- 控制：目標在右邊時左輪比較快、在左邊時右輪比較快；NaN／超出範圍／目標太近時回傳 0 和原因；起步有 slew 漸增；max speed 0 → 不動。✅
- `convert_trt.py` 用**假的 torch2trt**（輸出加 1e-3 雜訊模擬 FP16）測流程：兩個模型 PASSED（約 0.2 px）、壞檔回報 SHA256 錯誤且不影響其他、第二次執行會跳過、`list_models` 顯示「| TensorRT」。✅
- `live_demo` 用 nbclient 跑兩種情境（假 TRT 模型）：
  - 沒有鏡頭：顯示「未連接鏡頭」佔位圖；載入模型、比對通過；按開始行駛顯示「未連接鏡頭，無法開車」。✅
  - 輪播資料夾：未選模型時無法開車 → 載入、比對通過 → 開始行駛（按鈕變紅色「停止」、馬達有值）→ 停止（變回綠色、馬達 0、推論繼續）→ NaN 輸出自動停車 → 推論卡 1.2 秒時看門狗停車 → sanity 失敗時無法開車 → benchmark 暫停並恢復迴圈 → 結束。✅
  - **測試中找到並修正一個真的 bug**：模型輸出 NaN 時，`camera.draw_overlay` 把 NaN 轉整數出錯，推論迴圈執行緒就這樣死掉，而且沒有任何提示（車子已經先停了，但之後畫面不再更新、也不能再開車）。舊版 `live_demo` 也有同樣的問題。修正：
    - `draw_overlay` 遇到 NaN／inf 就不畫點和轉向條。
    - 迴圈每一輪都包 `try/except`：出錯時停車、在模型資訊列顯示 traceback，迴圈繼續跑。
    - `benchmark()` 等迴圈暫停最多 10 秒，等不到就報錯，不會無限等待。
    - 修正後連續跑 3 次完整測試都通過，迴圈沒有再出錯。
- Notebook 用 Python 3.6 語法解析通過；Nano 端的模組通過 vermin 3.6 檢查（只有 `compression` 同名的已知誤判）；註解規則檢查 0 個問題。
- **還沒測**：真的 torch2trt／TensorRT 轉換與載入、Nano 上的舊版 ipywidgets 介面（按鈕圖示、ToggleButtons）、實車控制效果。

## 第十五階段（CoordConv：在模型裡加座標通道能不能轉 TensorRT，2026-11-03）

使用者決定：CoordConv 做成**獨立的模型**（不是訓練選項），座標通道在**模型裡面**處理，前處理和讀相機都不改；實際執行的都要是 TRT。隊友的模型用 ResNet 當基底，使用者稍後會提供原始碼，**在那之前不要猜它的結構、不要動手實作模型**。

torch2trt 原始碼分析（github NVIDIA-AI-IOT/torch2trt，看歷史版本）：
- `torch.cat` 的輸入有常數（buffer）時：2019-09-30 起用 `trt_()` 自動建立常數層，2020-09-01 起改用 `add_missing_trt_tensors`。這兩個時間點之後的版本**都能轉**。更早的版本不行。
- `Tensor.expand`（2021-01 才加入）直接讀 `input._trt`，對常數 buffer 做 expand **轉不了**。
- 結論：模型在 batch 1（推論和 TRT 追蹤時）直接 `cat([x, coords])`；訓練時 batch > 1 才用 expand（只在 PyTorch 跑）。
- ONNX（opset 11，batch 1）匯出後只有 Concat + 常數 initializer，沒有 Expand；onnxruntime 和 PyTorch 差 < 1e-6。trtexec 應該可以轉。

新增 `check_trt_coord.py`（車上執行，不用馬達和相機）：
- 印出 python／torch／TensorRT／torch2trt 版本，並檢查車上 torch2trt 的 cat 轉換器能不能處理常數。
- 測三種寫法：A `cat_const`、B `cat_expand`（預期失敗）、C `resnet18_coord`（真正模型會用的寫法），每種都用 torch2trt FP16 和 ONNX→trtexec 轉換，和 PyTorch FP32 比較（容許 2 px）。
- sandbox 只能跑 PyTorch／ONNX 的部分，已確認可以執行；**TensorRT 部分要使用者在車上跑**。

## 第十六階段（移植隊友的 CoordConv / DSNT，並在沒有 GPU 的情況下驗證 TRT 轉換，2026-11-03）

來源：使用者上傳的 `model_training_methods.zip`（隊友的訓練原始碼）。比較結果已回覆使用者：
- zip 裡有三套流程：① `train.py`（RGB、AdamW、部分凍結、BN 固定、cosine、Huber、用 px 選模型；它的 `experiments.json` 沒附）② `course_comparison.py`（課堂配方）③ `spatial_comparison.py`（課堂配方 + CoordConv / DSNT / 兩者，seed 17/29/43）。
- 資料切分和我們拿到的 `splits` 逐檔相同（277 / 60）。
- ①的訓練技巧**還沒移植**，等使用者決定。

新增三個網路（都用 `--arch` 選，每個網路一個檔）：
- `resnet18_coord.py`：座標通道在模型裡加（buffer `coords`，(2,H,W)），`conv1` 5 通道，多出的權重從 0 開始。batch 1 用 `view` 接上座標圖，訓練 batch > 1 才 `expand`。
- `resnet18_dsnt.py`：layer4 stride 1、1×1 卷積熱圖頭、28×28 softmax、期望座標；損失 MSE + 0.1·JS（`resnet18.train` 新增 `loss_fn` 參數）。bilinear 放大和期望值改成**固定不訓練的 Linear（bias 為 0）**，避開 `interpolate` 和 `torch.softmax`。
- `resnet18_coord_dsnt.py`：兩者合併。
- `loader.detect_arch` 改用各網路檔的 `KEYS`（全部存在、key 最多者勝出），取代 `HEAD_KEY`。
- `compression.prune_model`：DSNT 熱圖頭最後一層（1 通道）不剪。

PyTorch 端已測（`scratchpad/newmodels/test_models.py`）：
- 座標圖 = 隊友 meshgrid（差 6e-8）；預訓練剛載入時 coord 輸出 = 普通 ResNet-18（差 0）。
- DSNT 和隊友原寫法（interpolate + flatten softmax）差 < 3e-7，熱圖也一樣。
- batch 4 和 batch 1 結果一致；5 種網路都能正確判斷；訓練後固定層和座標圖不變。
- 剪枝 30% → 存檔 → 依形狀重建：差 0。MACs：coord 1.90G→0.89G、dsnt 3.06G→1.43G、coord_dsnt 3.14G→1.48G。
- ONNX（opset 11）+ onnxruntime 差 < 3e-7；op 只有 Add/Concat/Constant/Conv/Flatten/Gemm/GlobalAveragePool/Identity/MaxPool/Relu/Reshape/Softmax。

**離線 TRT 驗證**（使用者要求「一定有辦法，去查」）：新增 `check_trt_offline.py` + `fake_tensorrt/`。
- 做法：用**真的 torch2trt 原始碼**（git checkout 指定版本），接上模擬的 TensorRT API；torch2trt 照常建網路，模擬器依 TensorRT 語意（implicit / explicit batch）用 PyTorch 逐層算出結果。
- 用輸入 A 轉換、輸入 B 比對，所以被偷偷凍成常數的值也抓得到；torch2trt 印出 unsupported method 也判 FAIL；輸出幾乎不隨輸入變化時標 WEAK（測試權重太弱）。
- 抓不到：Nano 上建 engine 的限制、FP16 誤差 → 車上 `check_trt_coord.py` 仍是最後確認。
- 執行 GitHub 下載的 torch2trt 原始碼，使用者已同意（2026-11-03）。
- 結果（torch2trt 2019-10、2020-05、2020-09、v0.2.0、v0.3.0、v0.4.0 × TensorRT 7.1.3 / 8.0.1）：

  | 模型 | 結果 |
  |---|---|
  | resnet18、mobilenet_v2、resnet18_coord、resnet18_dsnt、resnet18_coord_dsnt | 全部 OK（誤差 ≤ 0.001 px） |
  | 對照：直接 cat (1,2,H,W) 常數 | 2020-09 前 FAIL（常數保留 batch 維度，已從原始碼確認），之後 OK |
  | 對照：expand 常數 | 全部 FAIL |
  | 對照：`torch.softmax` | 全部 FAIL（被凍成常數，差 2.8 px） |
  | 隊友原本的 DSNT | 2019 版被凍成常數（差 56 px），之後用到 resize（模擬器沒做；TensorRT 7 的 resize 沒有 half-pixel 模式） |

  第一版模型（buffer (1,2,H,W)、Linear 無 bias）在 2019 版失敗，所以改成 `view` 和 bias=0 的寫法。torch2trt v0.5（2024，動態形狀）用到模擬器沒做的層，不在範圍內（JetPack 4 也不用它）。
- `check_trt_coord.py`（車上）改成直接測 pipeline 的 4 個 ResNet 網路 + 2 個對照，同樣用兩組輸入比對。
