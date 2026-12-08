# Project 6｜你需要完成的工作與操作指令

繳交資訊與驗收條件見 [Project 6 README](../README.md)。以下終端機指令使用 Bash，各節依序標明執行環境。

## 1. 取得程式並準備 JetBot

電腦與 JetBot 都需要程式。訓練端可用 Notebook 或 CLI，JetBot 開啟推論與車控本，兩者以 `best.onnx` 交接。若兩端都能連 GitHub，在各自終端機執行下列指令。JetBot 端請放到 Jupyter 檔案瀏覽器可見的目錄，例如現有的 `Notebooks/`。

```bash
git clone https://github.com/hyouka0904/EIIARI.git
cd EIIARI/project6
```

如果已經 clone，進入現有儲存庫後更新 main。

```bash
git fetch origin
git checkout main
git pull --ff-only origin main
cd project6
```

在執行 Notebook 的 Jupyter 容器終端機盤點 Python、CUDA 和鏡頭。

```bash
python3 --version
/usr/local/cuda-10.2/bin/nvcc --version
ls /dev/video*
python3 -c 'import cv2, numpy, ipywidgets, jetbot, tensorrt; print(tensorrt.__version__)'
```

JetPack 版本可在主機查看 `/etc/nv_tegra_release`。教材環境為 JetPack 4.4／4.5、Python 3.6、CUDA 10.2、TensorRT 7.1.3.x。若 Jupyter 的 Python 環境不同，在 Notebook 內用 `import sys; print(sys.executable)` 查看，讓終端機安裝和 Notebook 連到同一套環境。

USB 採集筆記本直接使用 OpenCV。USB **行駛**筆記本需 NVIDIA JetCam，缺少時在 JetBot 執行以下指令。CSI 可略過 JetCam 安裝，採集本選 CSI，推論本在鏡頭下拉選單選 `csi`。

```bash
git clone https://github.com/NVIDIA-AI-IOT/jetcam.git ~/jetcam
python3 -m pip install ~/jetcam
python3 -c 'from jetcam.usb_camera import USBCamera'
```

## 2. 在 JetBot 拍攝，在電腦標註

1. 依[路牌對照表](../README.md#1-蒐集標註與切分)準備四類路牌及無路牌背景。
2. 在 JetBot Jupyter 開啟 `project6/JetBot_Data_Collection.ipynb`，確認 CSI 鏡頭的 `SENSOR_ID`（預設 0）後執行 **Run All**。可調整 `SAVE_DIR` 分批採集。
3. 在不同距離、方向、光線和背景按「拍照」。收集路牌照片後按「存為無標點」，到 `photos/without_target/` 取圖。需要記錄車道目標點時，先點照片或用 X/Y 欄位標點，再按「存為有標點」，照片會寫到 `photos/with_target/`。拍完按「停止攝影機」。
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

## 3. 在 Colab 或自有環境訓練與匯出

資料集先在訓練環境解壓縮，選到直接包含 `images/train`、`images/val`、`labels/train`、`labels/val` 的目錄。

**Notebook** 開啟 `YOLO11n_Colab_Training_project6.ipynb`。第一格選 Colab 或自有環境，填寫 Repo 路徑。使用 Colab 時先啟用 GPU，資料或輸出在 Drive 時按「掛載 Colab Drive」。第二格用「瀏覽」選資料集，按「驗證資料集」，確認裝置、輸出與實驗名稱後按「開始訓練」。希望 Colab 結束後仍保留權重時，將輸出目錄填成已掛載的 Drive 目錄，比如 `/content/drive/MyDrive/project6/runs`。

**CLI** 在 Repo 根目錄執行。若已有環境，先啟用自己的環境。

```bash
python -m pip install ultralytics onnx ipywidgets
python project6/train.py --dataset /path/to/extracted/road_signs --check-only
python project6/train.py --dataset /path/to/extracted/road_signs \
  --output runs/project6 --name road11_aug --device 0 --epochs 100 --batch 8 --export
```

CPU 使用 `--device cpu`，其他選項見 `--help`。預設每張訓練圖增加一張旋轉加隨機方向動態模糊的副本，驗證集維持原圖。另開訓練時請換實驗名稱。中斷時以相同輸出、名稱和增強設定加 `--resume`（Notebook 勾選「接續同名實驗」）。僅重做匯出時執行 `python project6/yolo11n/yolo/yolo_to_onnx.py --weights runs/project6/road11_aug/weights/best.pt`。

保留同一 run 的 `weights/best.pt`、`weights/last.pt`、`weights/best.onnx`、`augmentation.json`、`data.yaml`、`args.yaml`、`results.csv` 與套件版本。`best.onnx` 應為 opset 12，輸入 `(1,3,320,320)`、輸出 `(1,8,2100)`。另存驗證指標及誤判影像。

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

可先在靜態照片測試。把含路牌的照片存為 `test/sample.jpg`，在 `yolo11n/` 執行以下命令。程式會列出類別與信心並儲存覆疊圖。

```bash
python3 inference.py --environment nano --model yolo/best_nano.engine \
  --image test/sample.jpg --output test/preview.jpg
```

電腦上也能用 `python3 inference.py --environment local --model /path/to/best.pt --image test/sample.jpg --output test/preview.jpg --device cpu` 測試。

## 5. 從預覽到實車 DEMO

1. 關閉其他程式的鏡頭。開啟 `project6/yolo11n/project6.ipynb`，第一格選 Jetson Nano，第二格選模型和鏡頭類型。可先按「測試單張」，再按「開啟鏡頭」確認預覽。
2. 先抬輪測試。在面板選擇單或雙前視點，按「開始行駛」。滑桿會從下一個影格起套用。雙線失效應使兩輪停止。在膠帶場景可切換車道輸入為 `project4_tape`。公式與調整步驟見[車控調參指南](CONTROL_TUNING.md)。
3. 按「停止馬達」後可再次開始。測完按「結束並釋放資源」，等面板顯示資源已釋放，再重跑 notebook 或改用其他程式。

在 Nano 的 `yolo11n/` 也可用 CLI。下列第一行只辨識與預覽。第二行會啟動馬達，在封閉賽道確認車輛與周圍狀況後才執行。可按 Ctrl+C 停止。

```bash
python3 inference.py --camera csi --duration 5 --output preview.jpg
python3 inference.py --camera csi --duration 5 --drive --mode dual --max-speed 0.15
```

依[實車驗收表](../README.md#實車驗收與-demo)記錄現象、參數和影片時間碼。

## 6. 組裝並繳交

- [ ] 實車 DEMO 與影片可播放，連結已測過觀看權限。
- [ ] 小組報告 PDF 含實驗內容、預期與實際結果、實驗過程、問題與解法、DEMO、成員分工及合計 100% 的比例。
- [ ] 小組封包命名 `Project6_<組別>.zip`，放入小組 PDF、實作程式和影片連結文字檔。附上實驗用模型與設定的取得方式。
- [ ] 每位組員提交 `Project6_<學號>_<姓名>.pdf`，包括約 150 字心得及組員貢獻與工作內容。
- [ ] 解壓確認檔名與內容，於截止前上傳 I 學園並保留上傳紀錄。

組別＿＿　主責＿＿　資料版本＿＿　模型 run＿＿　Nano 版本＿＿　實測紀錄＿＿　影片網址＿＿　上傳日期時間＿＿
