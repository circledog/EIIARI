# Project 6 程式地圖

依工作選下表的入口。若已知道函式名稱，直接查 [FUNCTION_MAP.md](FUNCTION_MAP.md)。公式見[調參指南](CONTROL_TUNING.md)，驗收見[實作計畫](README.md#實車驗收與-demo)。

| 工作 | 先讀 | 接著查 |
| --- | --- | --- |
| 採集影像 | [JetBot_Data_Collection.ipynb](JetBot_Data_Collection.ipynb) 第 1–3 節 | USB 用 OpenCV、CSI 用 JetBot Camera。採集器寫入 `dataset/`，在電腦手動標註與切分 |
| CSI 獨立拍照 | [JetBot_Photo_UI.ipynb](JetBot_Photo_UI.ipynb) | 定格／選用標點，輸出 `photos/{with_target,without_target}/` |
| 檢查標註與打包 | [prepare_dataset.py](prepare_dataset.py) | [classes.txt](classes.txt) 定義模型 ID，輸出 `road_signs.zip` |
| 驗證、增強、訓練與接續 | [train.py](train.py) | [訓練 Notebook](YOLO11n_Colab_Training_project6.ipynb) 提供環境及已解壓目錄選擇 |
| ONNX 與 TensorRT | [yolo_to_onnx.py](yolo11n/yolo/yolo_to_onnx.py) | [工作清單第 4 節](USER_CHECKLIST.md#4-把模型放到-nano建立並測試引擎) |
| 推論、鏡頭與車控 CLI | [inference.py](yolo11n/inference.py) | [推論 Notebook](yolo11n/project6.ipynb) 呼叫相同程式並提供即時滑桿 |
| 車道線、目標點與路牌動作 | [road.py](yolo11n/road.py) | [control.py](yolo11n/control.py) 與 [control_dual.py](yolo11n/control_dual.py) 計算輪速 |


## 資料流

```text
JetBot 拍照 → LabelImg → prepare_dataset.py → road_signs.zip
  → 解壓後驗證與訓練增強 → best.pt → best.onnx → Nano TensorRT engine

Nano 相機 BGR → TensorRT 路牌框／車控類別 ID ───────┐
             → 雙線 → 近點／遠點 → 控制器 ├→ apply_signs → robot.set_motors
                                                   ┘
```

模型 ID 順序是 stop、pedestrian、rail、blocked。車控 ID 對調 pedestrian 與 rail，由 `CONTROL_CLASS_MAP` 在解碼時處理。相機原圖、640×480 循線座標和 320×320 TensorRT 輸入是三種不同座標空間。輪速計算接收的是正規化目標點。

## Project 4 沿用來源

| 來源 | Project 6 |
| --- | --- |
| `control.py`、`live_demo.ipynb` | 原版轉向與推論面板滑桿。行駛由 [drive_session.py](yolo11n/utils/drive_session.py) 管理 |
| `augmentation.py` | `train.py` 的 `project4_motion_kernel`。舊設定缺少 `motion_kernel` 時使用旋轉線核 |
| `preprocessing.py` | 推論面板可選 `project4_tape` 遮罩 |
| `LatestSlot`、`DisplayWorker` | 背景限速預覽與最新影格交接 |

- `train.py` 訓練 YOLOv4、YOLOv8、YOLO11。YOLOv4 共用 `project5/train.py` 的 Darknet 訓練入口。
- `evaluate.py` 載入獨立 test split、推論並計算 COCO 指標。`YOLO_Evaluation.ipynb` 透過 `evaluation_ui.py` 呼叫同一評分入口。

- `YOLO_Label_Preview.ipynb` 呼叫 `label_preview.py` 瀏覽資料夾及預覽 YOLO 框。
