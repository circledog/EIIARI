# Project 6 程式地圖

依工作選下表的入口。若已知道函式名稱，直接查 [FUNCTION_MAP.md](FUNCTION_MAP.md)。Notebook 以節次和 cell ID 定位，公式與實車驗收見 [README.md](README.md)。

| 工作 | 先讀 | 接著查 |
| --- | --- | --- |
| 採集影像 | [JetBot_Data_Collection.ipynb](JetBot_Data_Collection.ipynb) 第 1–3 節 | USB 用 OpenCV、CSI 用 JetBot Camera。採集器寫入 `dataset/`，在電腦手動標註與切分 |
| 檢查標註與打包 | [prepare_dataset.py](prepare_dataset.py) | [classes.txt](classes.txt) 定義模型 ID，輸出 `road_signs.zip` |
| 讀取 ZIP 或改資料增強 | [Colab Notebook](YOLO11n_Colab_Training_project6.ipynb) 第 2–4 節 | 工作區解壓、驗證、生成 train 副本與 `data.yaml` |
| 調整訓練、接續或更改 Drive 輸出 | [Colab Notebook](YOLO11n_Colab_Training_project6.ipynb) 第 2、6–9 節 | `RUN_NAME`、`RESUME`、`augmentation.json`、`best.pt`／`best.onnx` |
| 建立 TensorRT 引擎或單張推論 | [USER_CHECKLIST.md](USER_CHECKLIST.md) 第 4 節、[trt_yolo11.py](yolo11n/trt_yolo11.py) | [utils/yolo.py](yolo11n/utils/yolo.py) 處理 TensorRT 綁定、前處理和解碼。 [yolo/](yolo11n/yolo/) 有選用的轉換 CLI |
| 更改車道線、目標點或路牌動作 | [車控 Notebook](yolo11n/project6.ipynb) 第 4–7 節 | [control.py](yolo11n/control.py) 負責原版轉向與共用輪速，[control_dual.py](yolo11n/control_dual.py) 實作雙前視點與時間濾波，[lane_mask.py](yolo11n/utils/lane_mask.py) 提供選用的亮膠帶遮罩，[yolo_classes.py](yolo11n/utils/yolo_classes.py) 定義 ID 映射 |
| 處理鏡頭、預覽與清理 | [車控 Notebook](yolo11n/project6.ipynb) 第 2–3、6–7 節 | [preview.py](yolo11n/utils/preview.py) 在背景限速更新預覽，[latest_slot.py](yolo11n/utils/latest_slot.py) 只保存最新結果，[visualization.py](yolo11n/utils/visualization.py) 畫框。 [camera.py](yolo11n/utils/camera.py) 與 [display.py](yolo11n/utils/display.py) 供推論 CLI 使用 |

## Notebook 交接

Colab 訓練本匯出 `best.onnx` 到 Drive；從 Nano 的 `project6/yolo11n/yolo/` 建立 `best_nano.engine`，由車控本第 1 節載入。車控本第 7 節是最後一節，包含開始行駛、停止馬達及結束並釋放資源。

## 資料流

```text
JetBot 拍照 → LabelImg → prepare_dataset.py → road_signs.zip
  → Colab 驗證與訓練增強 → best.pt → best.onnx → Nano TensorRT engine

Nano 相機 BGR → TensorRT 路牌框／車控類別 ID ───────┐
             → 雙線 → 近點／遠點 → 控制器 ├→ apply_signs → robot.set_motors
                                                   ┘
```

模型 ID 順序是 stop、pedestrian、rail、blocked。車控 ID 對調 pedestrian 與 rail，由 `CONTROL_CLASS_MAP` 在解碼時處理。相機原圖、640×480 循線座標和 320×320 TensorRT 輸入是三種不同座標空間。輪速計算接收的是正規化目標點。

## 從 Project 4 附件沿用的程式

- 第 7 節沿用 `live_demo.ipynb` 的參數滑桿及 `observe()` 方式。[drive_session.py](yolo11n/utils/drive_session.py) 負責背景行駛、停止訊號和馬達寫入保護。

- `control.py` 源自 `project4.zip`，後續加入可覆寫的濾波係數方法，原版計算不變。附件的 `live_demo.ipynb` 建立控制器，`drive.py` 呼叫 `update()`。Project 6 改由雙線提供目標並在自己的行駛迴圈套用路牌規則。
- Colab 第 4 節的 `project4_motion_kernel` 改寫自附件 `augmentation.py` 的 `motion_kernel`，以 OpenCV 陣列直接處理影像。旋轉仍用同一仿射矩陣投影 YOLO 框的四個角；附件的旋轉只處理單一回歸點。舊 run 的設定缺少 `motion_kernel` 欄位時，接續使用原本的旋轉線核。
- 附件 `preprocessing.py` 的 `lane_mask()` 已接入車控 Notebook 第 4 節的 `project4_tape` 模式。Project 4 用遮罩標出膠帶後交給模型預測目標點，Project 6 對遮罩取邊緣，再以 Hough 分出左右線並求中點。預設 `gray` 模式保留原灰階流程。

- 預覽沿用附件的 `LatestSlot`，並把 `DisplayWorker` 的背景繪製與限速模式接到車控 Notebook。相機初始化只顯示一張快照，行駛時由背景執行緒更新畫框、JPEG 與 Widget。

改動入口、資料路徑或函式名稱時，同步更新兩份地圖的對應列。
