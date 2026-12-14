# Project 7｜JetBot 自主避障

預設在 **JetBot 的 Jupyter 容器**完成採集、訓練、轉 TensorRT 和推論。電腦或 Colab 可接手訓練。三份 Notebook 各執行一個儲存格開啟面板。

## 1. 採集

在和 Notebook 相同的 Python 環境確認能匯入 OpenCV、NumPy、JetBot、ipywidgets 與 ipyevents。若只有 ipyevents 缺少，在 Nano 的 **Jupyter 終端機**安裝後重新整理頁面並重啟 Kernel：

```bash
python3 -m pip install 'ipyevents==2.0.2'
```

開啟 [Capture.ipynb](Capture.ipynb)，先架高車輪，選 CSI 並開啟相機。USB 相機可改選 USB。電腦上選「測試畫面」可先檢查按鍵、拍照與標點。

1. 把游標移入八個方向鍵的區域，按 **WASD 或方向鍵**。對應的按鍵會亮起。也可用滑鼠點方向鍵小幅移動。失去按鍵更新時，手動出力最多維持約 0.65 秒。
2. 車子直行偏一側時調整「左右輪配平」。往左增加右輪相對出力，往右增加左輪相對出力。中間為零補償。
3. 按「定格拍照」會停止馬達並保留一張照片。可點定格圖標目標點，或直接按「存可通行 free／存有障礙 blocked」。兩類各至少拍 **100 張**，包含不同距離、位置和光線。
4. 在車上訓練可直接選 `capture`。要改用 PC／Colab，按「打包下載」。最後按「結束並釋放」，再開其他 Notebook。

## 2. 訓練與轉換

開啟 [Train_Convert.ipynb](Train_Convert.ipynb)。可直接選 `capture`，也可選資料包 ZIP 並按「匯入資料包」。ZIP 內須包含 `free/` 和 `blocked/`，可多一層外包目錄。兩類都接受有標點和無標點的照片，包括教材常見的平放資料夾。

- Nano 先選 **MobileNetV2**、裝置「自動選擇」、批次 4。GPU 記憶體不足時下調批次。訓練環境需要與 JetPack 相容的 PyTorch／torchvision，以及其 ONNX 匯出所需套件。
- 「隨機旋轉」、「隨機動態模糊」預設都關閉。目標點可選填。所有照片參與分類，有標點的照片才計算目標點誤差。
- 按「開始訓練」後可在面板查看每輪結果。完成會提供 `best.pth`、`best.onnx` 和 `metrics.json`。先看 **blocked recall**，它是有障礙的驗證照片中被正確判成有障礙的比例。
- 在 **JetBot** 選擇產出的 ONNX，再按「在 JetBot 轉 TRT」。若在外部訓練，先用「匯入外部 ONNX」上傳。JetBot 必須已有 TensorRT、PyCUDA 和 `trtexec`。建置成功且通過一次引擎推論檢查後，才會存為 `.engine`。

### 外部訓練 CLI

在 PC 或 Colab 解壓資料，在 repo 根目錄執行。先確認該環境安裝了 PyTorch、torchvision、OpenCV、NumPy 和 ONNX。

```bash
python -m project7.train --dataset /path/to/dataset \
  --output project7/runs/pc-resnet18 --arch resnet18 --device auto
```

加 `--rotate` 和／或 `--motion-blur` 才會啟用增強。把產出的 `best.onnx` 上傳回 JetBot。若要在 Colab 保留成果，可把 `--output` 指到已掛載的 Drive。

## 3. 推論與展示

開啟 [Inference.ipynb](Inference.ipynb)，選引擎、開相機，先架高車輪按「啟動自主避障」。用手上的障礙物確認 **障礙分數、直行／轉向、停止馬達**都符合預期，再到封閉場地測試。

- 自主模式低於門檻就直行，達門檻就依選定的避障方向低速轉向。可即時調整障礙門檻、轉向方向、前進／轉向出力。二分類分數用於車控，選填的目標點目前用於訓練的輔助損失。
- 頁面心跳、相機影格或推論逾時會停止自主出力。測完按「結束並釋放」。

教材 DEMO 為 **2026/12/14 12:00**，小組與個人報告截止為 **2026/12/18 23:59**（台灣時間）。報告請留訓練輪數、圖片張數、辨識結果、調參過程與實車展示紀錄。

[架構與程式入口](doc/DESIGN.md)

### 疑似卡困時

前方連續受阻約 1.5 秒時，車會先停 0.2 秒，再改往另一側低速轉向，每次最多約 0.7 秒。脫困中連續 3 張新影格低於障礙門檻才會恢復直行。兩次轉向仍受阻時會停車並顯示「脫困失敗，請接手」。確認周圍空間並將車移到可通行處後，再重新啟動自主避障。

## 選用隊友版推論

`Inference.ipynb` 與 Studio 的 Project 7 自主避障任務可選二分類避障、錐筒＋路牌或循線＋錐筒＋路牌。先停車再切換模式。二分類使用原本的 TensorRT 引擎，五類偵測使用隊友 ONNX，循線另需隊友的 CoordConv 權重與 sanity 圖片。

把隊友 ZIP 內的 `models/` 放到 JetBot，並在儲存庫根目錄執行。Notebook 的部署目錄用 `project7/runs/team_models`，Studio 用 `$STUDIO_HOME/models/p7_drive/team_models`。保留 `objects/` 和 `lane/` 子目錄。

```bash
TEAM_MODELS=project7/runs/team_models
python -m project7.team.runtime.build_engine --fp16 --onnx "$TEAM_MODELS/objects/best.onnx" --engine "$TEAM_MODELS/objects/best_nano.engine"
```

需要循線時，在 JetBot 的 torch2trt 環境執行下列指令，將路徑換成對應部署目錄。

```bash
python -c 'from project7.team.road_following.deploy import build_trt; print(build_trt("project7/runs/team_models/lane"))'
```

循線啟動會重新比對 sanity 圖片的座標。先架高車輪確認障礙、停車牌和道路封閉的反應，再進入封閉場地試跑。
