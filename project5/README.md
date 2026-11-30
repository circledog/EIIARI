# Project 5｜YOLO 車輛偵測

三條訓練路徑共用同一份 YOLO 資料集與離線增強。附件第 69–73 頁要求自製標註資料集和雲端連結、兩段行車影片的辨識結果與 YouTube 連結，以及小組／個人報告。500 張以上標註對應資料收集滿分。報告截止為 **2026/12/04 23:59（台灣時間）**。標註步驟見[附截圖圖解](LABELING.md)。

## 建議資料來源

| 資料集 | 適用情境 |
| --- | --- |
| [課堂車輛圖片](https://drive.google.com/drive/folders/1r5o7hdpCIHFFF6lOMKehQl-XpeFpiOLu?usp=sharing) 或自錄道路影片 | **作業首選**。使用能取得的課堂素材或自錄影片，自己畫框，並另保留兩段未參與訓練的影片做展示。 |
| [BDD100K 官方下載](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) | 行車視角，包含晝夜、天氣及道路變化。需要補場景時取其偵測影像與標註，不必下載全量影片。外部標註為補充資料，報告分開記錄。 |
| [KITTI 2D Object Detection](https://www.cvlibs.net/datasets/kitti/eval_object.php) | 7,481 張官方訓練影像可作白天前視比較。官方測試標註不公開，本地驗證應從有標註的資料另分。 |

公開資料的使用與重發依各資料集條款。這個管線接收 **YOLO TXT**，如果要混用外部來源，先轉換格式並確認類別映射一致。

## 1. 準備資料與增強

從 repo 根目錄進入 `project5`。環境使用 Python 3.9+，訓練建議 Linux GPU 或 Colab GPU。類別 ID 由 [classes.txt](classes.txt) 的行序決定。先按影片切分，再抽影格。將有 EXIF 旋轉的照片在標註前轉正並清除方向標記。

```text
dataset/
  images/{train,val,test}/
  labels/{train,val,test}/
```

也支援 Roboflow 解壓後的 `{train,valid,test}/{images,labels}/`。每張圖需要同名 TXT，背景圖使用空檔。三個切分都要有圖片，驗證與測試應包含要評分的類別。

```bash
cd project5
python -m pip install -r requirements.txt
python prepare.py --source dataset --output prepared --copies 1 --seed 42
```

預設只為每張訓練原圖增加一張副本。增強包含旋轉、縮放、平移、水平翻轉、亮度與對比、隨機方向線性動態模糊（3、5、7 或 9 像素）。幾何變換同步重算方框，若會裁掉任一框，該副本略過仿射部分。驗證與測試沿用原始影像。腳本會檢查配對、座標、類別及跨切分完全相同影像。輸出路徑須全新。使用 `--copies 0` 可做無離線增強基準。

## 2. 訓練 YOLOv8n 與 YOLO11n

```bash
python -m pip install 'ultralytics>=8.3,<9'
python train.py --model v8  --dataset prepared --run runs/v8  --device 0
python train.py --model v11 --dataset prepared --run runs/v11 --device 0
```

預設 416 像素、100 epochs、batch 8。GPU 記憶體不足可加 `--batch 4`。模型各自在 `runs/<版本>/weights/` 儲存權重。每次訓練指定新的 `--run`。可用 `--device cpu` 做小資料集的流程檢查。

## 3. 訓練 YOLOv4／YOLOv4-tiny

在有 CUDA、cuDNN 和 OpenCV 開發套件的 Linux GPU 環境，建置與 GPU 工具鏈相容的 [AlexeyAB Darknet](https://github.com/AlexeyAB/darknet#how-to-compile-on-linux-using-make)。從 `project5` 執行：

```bash
git clone https://github.com/AlexeyAB/darknet.git ../darknet
sed -i -e 's/^GPU=0/GPU=1/' -e 's/^CUDNN=0/CUDNN=1/' \
  -e 's/^OPENCV=0/OPENCV=1/' ../darknet/Makefile
make -C ../darknet -j2
mkdir -p runs
curl -fL https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4.conv.137 \
  -o runs/yolov4.conv.137
python train.py --model v4 --dataset prepared --run runs/v4 \
  --darknet ../darknet/darknet --weights runs/yolov4.conv.137
```

資源有限時改用 Tiny：

```bash
curl -fL https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4-tiny.conv.29 \
  -o runs/yolov4-tiny.conv.29
python train.py --model v4-tiny --dataset prepared --run runs/v4-tiny \
  --darknet ../darknet/darknet --weights runs/yolov4-tiny.conv.29
```

腳本會產生 `obj.names`、`obj.data`、`test.data`、三份影像清單與客製 cfg，自動按類別數修正每個 head 的 filters。驗證使用 val。記憶體不足可加 `--subdivisions 32`，權重寫到 `runs/<版本>/weights/`。若使用 Colab，準備資料及訓練前請把永久輸出位置指定到已掛載的 Drive，或在關閉前下載 run。

## 4. 測試與兩段影片

以下以 YOLO11 示範。比較模型時，共用同一份保留集、相同影像尺寸與評分指標。記錄遠車、遮擋與錯框。

```bash
yolo detect val model=runs/v11/weights/best.pt data=prepared/data.yaml split=test imgsz=416
for clip in drive_a.mp4 drive_b.mp4; do
  yolo detect predict model=runs/v11/weights/best.pt source="$clip" imgsz=416 \
    save=True project=runs/videos name=v11
done
```

Darknet 採用訓練產生的 `test.data` 評估保留集。從 `project5` 執行下列指令，並以實際生成的權重名稱替換 `yolov4_best.weights`（若無 best，可使用 final）。

```bash
../darknet/darknet detector map runs/v4/test.data runs/v4/yolov4.cfg \
  runs/v4/weights/yolov4_best.weights
for clip in drive_a.mp4 drive_b.mp4; do
  ../darknet/darknet detector demo runs/v4/obj.data runs/v4/yolov4.cfg \
    runs/v4/weights/yolov4_best.weights "$clip" -dont_show \
    -out_filename "runs/v4/${clip%.mp4}_detected.avi"
done
```

繳交 `Project5_組別.zip`（小組 PDF、程式與影片連結）與 `Project5_學號_姓名.pdf`（約 150 字心得及分工）。報告附自製資料集連結、兩段展示連結、模型設定與結果。 [Ultralytics 訓練文件](https://docs.ultralytics.com/modes/train/) · [Darknet 專案文件](https://github.com/AlexeyAB/darknet)
