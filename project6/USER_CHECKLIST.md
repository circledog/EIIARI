# Project 6｜你需要完成的工作與操作指令

**實車 DEMO**　2026/12/07（一）12:00

**小組及個人報告**　2026/12/11（五）23:59，以 I 學園上傳時間為準。時間均為台灣時間。

本清單把工作分成電腦、Colab 與 JetBot 三個環境。終端機指令以 Bash 為例。每執行一個步驟，對照該段的產出再往下走。

## 你要做的事

- [ ] 確認組別、成員分工、場地及 JetBot 借用時段，準備雙線直線賽道和四張路牌。
- [ ] 在 JetBot 拍照，下載並備份原圖；按拍攝批次切分 train／val，用 LabelImg 標註並打包。
- [ ] 在自己的 Colab GPU 執行訓練與匯出，保留模型、參數、版本及驗證結果。
- [ ] 將模型傳至目標 Nano，建立引擎，先做靜態辨識和鏡頭預覽，再測實車。
- [ ] 錄製 DEMO、填寫實測與貢獻紀錄，依格式上傳小組封包和個人 PDF。

## 1. 取得程式並準備 JetBot

電腦與 JetBot 都需要程式。訓練端開啟 Colab 訓練本，JetBot 開啟推論與車控本，兩者以 `best.onnx` 交接。若兩端都能連 GitHub，在各自終端機執行下列指令。JetBot 端請放到 Jupyter 檔案瀏覽器可見的目錄，例如現有的 `Notebooks/`。

```bash
git clone --branch codex/project6-plan --single-branch https://github.com/hyouka0904/EIIARI.git
cd EIIARI/project6
```

如果已經 clone，進入現有儲存庫後切到工作分支。

```bash
git fetch origin
git checkout codex/project6-plan
git pull --ff-only origin codex/project6-plan
cd project6
```

在 JetBot 終端機盤點版本和鏡頭。

```bash
python3 --version
head -n 1 /etc/nv_tegra_release
/usr/local/cuda-10.2/bin/nvcc --version
dpkg-query -W libnvinfer7
ls /dev/video*
python3 -c 'import cv2, numpy, ipywidgets, jetbot, tensorrt; print(tensorrt.__version__)'
```

教材環境為 JetPack 4.4／4.5、Python 3.6、CUDA 10.2、TensorRT 7.1.3.x。若 Jupyter 的 Python 環境不同，在 Notebook 內用 `import sys; print(sys.executable)` 查看，讓終端機安裝和 Notebook 連到同一套環境。

USB 採集筆記本直接使用 OpenCV。USB **行駛**筆記本需 NVIDIA JetCam，缺少時在 JetBot 執行以下指令。CSI 可略過 JetCam 安裝，並在兩本 JetBot Notebook 中各把 `CAMERA_TYPE` 改成 `'csi'`。

```bash
git clone https://github.com/NVIDIA-AI-IOT/jetcam.git ~/jetcam
python3 -m pip install --user ~/jetcam
python3 -c 'from jetcam.usb_camera import USBCamera'
```

## 2. 在 JetBot 拍攝，在電腦標註

1. 依附件《路標》準備樣張，依模型名稱辨別為 `stop`、`pedestrian`、`rail`、`blocked`。另準備無路牌的背景。
2. 在 JetBot Jupyter 開啟 `project6/JetBot_Data_Collection.ipynb`，由上往下執行三節。USB 裝置預設 `USB_DEVICE=0`，其他鏡頭按實際裝置調整。
3. 預覽出現後，以不同距離、方向、光線和背景按「蒐集一張」。可用不同的 `SAVE_DIR` 分批存檔。拍完按「停止攝影機」，從 Jupyter 下載照片到電腦。
4. 在電腦開啟 LabelImg，選 **YOLO** 格式，用本目錄 `classes.txt` 的順序建立四類。使用可讀入預定義類別檔的 LabelImg 版本時，也可將它指定為類別檔。依模型 ID 0 到 3 依序為 `stop`、`pedestrian`、`rail`、`blocked`。
5. 以拍攝批次分到 `labeled/train/` 和 `labeled/val/`，兩邊都要有四類。每張圖片和同名 `.txt` 放在相同資料夾。無路牌圖需建立同名空 `.txt`。保留另一批場景給實車測試。

在電腦的 `project6/` 目錄執行打包。腳本只需要 Python 3 標準函式庫。

```bash
mkdir -p labeled/train labeled/val
# 將影像及同名標註放到上述資料夾後執行
python3 prepare_dataset.py --train labeled/train --val labeled/val --output road_signs.zip
python3 -m zipfile -l road_signs.zip
```

腳本會列出各切分的圖數和每類框數，並檢查缺少配對、同檔影像跨切分、類別順序及標註格式。重打包請改用不同的 `--output` 路徑，確認後再把要上傳的檔案命名為 `road_signs.zip`。相同拍攝批次中的相似畫面由你手動分組。

## 3. 在 Colab 訓練與匯出

1. 上傳 `road_signs.zip` 到 Google Drive 的 **我的雲端硬碟／project6**。開啟 Colab，選「檔案 → 上傳筆記本」，上傳 `YOLO11n_Colab_Training_project6.ipynb`。
2. 選「執行階段 → 變更執行階段類型 → GPU」。逐節執行，授權掛載自己的 Drive。若安裝套件後 Colab 要求重啟，重啟後從 GPU 檢查繼續。
3. 確認主控台列出 GPU 與 train／val 圖數，第 4 節預設每張訓練圖建立一張旋轉＋隨機方向動態模糊的副本，驗證集維持原始影像。可在第 2 節調整 `AUGMENT_ROTATION_DEGREES`、`AUGMENT_BLUR_LENGTHS` 和 `AUGMENT_SEED`，或設 `AUGMENT_TRAIN=False`。訓練預設 320、100 epochs、batch 8。記憶體不足時改 batch 4，使用新的 `RUN_NAME`。意外中斷時先用原 run 完成資料準備，再將 `RESUME=True` 從 `last.pt` 接續。延續既有 run 時使用原資料 ZIP，並沿用 `augmentation.json` 記錄的設定；若接續更新前的 run，將 `AUGMENT_TRAIN` 關閉。
4. 模型訓練後檢查驗證預覽，完成 ONNX 檢查。看到輸入 `(1, 3, 320, 320)`、輸出 `(1, 8, 2100)` 及 opset 12 後，再下載 `best.onnx`。
5. 保留同一 run 下的 `augmentation.json`、`weights/best.pt`、`weights/last.pt`、`weights/best.onnx`、`args.yaml`、`results.csv`、套件版本及專案根目錄的 `data.yaml`。記錄驗證指標、各類正確及誤判的影像供報告使用。

## 4. 把模型放到 Nano，建立並測試引擎

先從電腦下載 `best.onnx`。可透過 JetBot Jupyter 檔案瀏覽器上傳到 `project6/yolo11n/yolo/`。若改用 SSH，請從**放有 best.onnx 的電腦資料夾**執行，依實際登入資訊與 clone 位置修改前三行。

```bash
JETBOT_USER=jetbot
JETBOT_HOST=192.168.1.50
JETBOT_REPO=Notebooks/EIIARI
scp best.onnx "$JETBOT_USER@$JETBOT_HOST:$JETBOT_REPO/project6/yolo11n/yolo/"
```

在 **Nano 終端機**檢查 PyCUDA。如果 import 失敗且 CUDA 10.2 已安裝，執行教材的相容版本安裝指令。

```bash
export CUDA_ROOT=/usr/local/cuda-10.2
export PATH="$CUDA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 -c 'import pycuda.driver as c; c.init(); print(c.Device(0).name(), c.get_version())'
```

缺少 PyCUDA 時，在同一終端機安裝後，重跑上面的檢查。

```bash
python3 -m pip install --user 'setuptools==59.6.0' 'wheel==0.37.1'
python3 -m pip install --user --no-build-isolation 'pycuda==2021.1'
```

在 Nano 的 `project6/yolo11n/` 目錄執行建置。建置成功時 `trtexec` 會回傳成功、產生非空 `best_nano.engine`。請保留 `trtexec.log`。若出現 ONNX parser 錯誤，用相同環境核對第一個錯誤及匯出設定，再建置。

```bash
cd yolo
set -o pipefail
/usr/src/tensorrt/bin/trtexec --onnx=best.onnx --explicitBatch \
  --saveEngine=best_nano.engine --fp16 --workspace=256 --verbose 2>&1 | tee trtexec.log
test -s best_nano.engine && ls -lh best_nano.engine
cd ..
```

可先在靜態照片測試。把含路牌的照片放到 `test/sample.jpg`，在 `yolo11n/` 執行以下命令。成功時列出類別、信心、框座標，並寫出預覽圖。

```bash
mkdir -p test
# 把測試照存成 test/sample.jpg 再執行
python3 trt_yolo11.py --model yolo/best_nano.engine \
  --image test/sample.jpg --no-display --output test/preview.jpg
```

## 5. 從預覽到實車 DEMO

1. 關閉採集 Notebook 的相機，開啟 `project6/yolo11n/project6.ipynb`。執行第 1–6 節，依硬體調整第 3 節 `CAMERA_TYPE` 與 `CAPTURE_DEVICE`。第 2 節的程式格也要執行，沒有測試照時會略過照片推論並載入後續會用到的工具。
2. 先抬輪並保持周圍淨空，確認預覽有路牌框、雙線及中心點。車道中心偏左時右輪相對較快，偏右時左輪相對較快。雙線失效應回報零輪速；可調整 ROI、Canny 和第 5 節 `CONTROL_SETTINGS` 中的 `max_speed`、`kp` 等參數，記下實車設定。預覽顯示的輪速是從零緩升的首幀指令，可用轉向角確認方向。
3. 由一位組員操作、一位組員在車旁準備斷電，在封閉賽道執行第 7 節並按「開始行駛」。滑桿放開後在下一幀套用設定；面板速度與輪速上限最高為 0.40。依 [計畫文件的實車驗收表](README.md#實車驗收與-demo) 測試雙線直行、缺線停車、四種路牌、同框優先序和手動停車。錄下輪速、動作與時間碼，尤其是停 2 秒、減速到 70%、停 5 秒、封閉停車退出。
4. 停車時按第 7 節「停止馬達」，可再按「開始行駛」。結束測試時按「結束並釋放資源」，等面板確認鏡頭與引擎已關閉。行駛預覽預設上限 6 FPS、JPEG 品質 60。若連線慢，可在第 6 節調低 `PREVIEW_MAX_FPS` 或設 `PREVIEW_ENABLED=False`。再次使用時依序重跑第 1–7 節。記錄每項通過／失敗、現象、修正與重測結果。

### 重跑車控 Notebook

第 7 節的「循線方式」可切換原版與雙前視點。公式、對照測試與各項調整方法見[車控調參指南](CONTROL_TUNING.md)。

首次使用或確認面板已顯示「鏡頭與引擎已關閉」後，可以 Run All。第 7 節會顯示操作面板，車輛要等按下「開始行駛」才啟動。若上一次只按「停止馬達」，舊鏡頭仍可能占用裝置，請先用舊面板的「結束並釋放資源」。若面板無回應，先確認車輛已停，必要時切斷馬達供電，再重啟 Kernel。

## 6. 組裝並繳交

- [ ] 實車 DEMO 與影片可播放，連結已測過觀看權限。
- [ ] 小組報告 PDF 含實驗內容、預期與實際結果、實驗過程、問題與解法、DEMO、成員分工及合計 100% 的比例。
- [ ] 小組封包命名 `Project6_<組別>.zip`，放入小組 PDF、實作程式和影片連結文字檔。附上實驗用模型與設定的取得方式。
- [ ] 每位組員提交 `Project6_<學號>_<姓名>.pdf`，包括約 150 字心得及組員貢獻與工作內容。
- [ ] 解壓確認檔名與內容，於截止前上傳 I 學園並保留上傳紀錄。

組別＿＿　主責＿＿　資料版本＿＿　模型 run＿＿　Nano 版本＿＿　實測紀錄＿＿　影片網址＿＿　上傳日期時間＿＿
