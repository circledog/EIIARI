# Project 6 程式地圖

依工作選下表的入口。若已知道函式名稱，直接查 [FUNCTION_MAP.md](FUNCTION_MAP.md)。公式見[調參指南](CONTROL_TUNING.md)，驗收見[實作計畫](README.md#實車驗收與-demo)。

| 工作 | 先讀 | 接著查 |
| --- | --- | --- |
| 採集影像 | [JetBot_Data_Collection.ipynb](JetBot_Data_Collection.ipynb) 第 1–3 節 | USB 用 OpenCV、CSI 用 JetBot Camera。採集器寫入 `dataset/`，在電腦手動標註與切分 |
| CSI 獨立拍照 | [JetBot_Photo_UI.ipynb](JetBot_Photo_UI.ipynb) | 定格／選用標點，輸出 `photos/{with_target,without_target}/` |
| 檢查標註與打包 | [prepare_dataset.py](prepare_dataset.py) | [classes.txt](classes.txt) 定義模型 ID，輸出 `road_signs.zip` |
| 讀取 ZIP 或改資料增強 | [Colab Notebook](YOLO11n_Colab_Training_project6.ipynb) 第 2–4 節 | 工作區解壓、驗證、生成 train 副本與 `data.yaml` |
| 調整訓練、接續或更改 Drive 輸出 | [Colab Notebook](YOLO11n_Colab_Training_project6.ipynb) 第 2、6–9 節 | `RUN_NAME`、`RESUME`、`augmentation.json`、`best.pt`／`best.onnx` |
| 建立 TensorRT 引擎或單張推論 | [USER_CHECKLIST.md](USER_CHECKLIST.md) 第 4 節、[trt_yolo11.py](yolo11n/trt_yolo11.py) | [utils/yolo.py](yolo11n/utils/yolo.py) 處理 TensorRT 綁定、前處理和解碼。 [yolo/](yolo11n/yolo/) 有選用的轉換 CLI |
| 更改車道線、目標點或路牌動作 | [車控 Notebook](yolo11n/project6.ipynb) 第 4–7 節 | [control.py](yolo11n/control.py) 負責原版轉向與共用輪速，[control_dual.py](yolo11n/control_dual.py) 實作雙前視點與時間濾波，[lane_mask.py](yolo11n/utils/lane_mask.py) 提供選用的亮膠帶遮罩，[yolo_classes.py](yolo11n/utils/yolo_classes.py) 定義 ID 映射 |
| 處理鏡頭、預覽與清理 | [車控 Notebook](yolo11n/project6.ipynb) 第 2–3、6–7 節 | [preview.py](yolo11n/utils/preview.py) 在背景限速更新預覽，[latest_slot.py](yolo11n/utils/latest_slot.py) 只保存最新結果，[visualization.py](yolo11n/utils/visualization.py) 畫框。 [camera.py](yolo11n/utils/camera.py) 與 [display.py](yolo11n/utils/display.py) 供推論 CLI 使用 |

## 資料流

```text
JetBot 拍照 → LabelImg → prepare_dataset.py → road_signs.zip
  → Colab 驗證與訓練增強 → best.pt → best.onnx → Nano TensorRT engine

Nano 相機 BGR → TensorRT 路牌框／車控類別 ID ───────┐
             → 雙線 → 近點／遠點 → 控制器 ├→ apply_signs → robot.set_motors
                                                   ┘
```

模型 ID 順序是 stop、pedestrian、rail、blocked。車控 ID 對調 pedestrian 與 rail，由 `CONTROL_CLASS_MAP` 在解碼時處理。相機原圖、640×480 循線座標和 320×320 TensorRT 輸入是三種不同座標空間。輪速計算接收的是正規化目標點。

## Project 4 沿用來源

| 來源 | Project 6 |
| --- | --- |
| `control.py`、`live_demo.ipynb` | 原版轉向與第 7 節滑桿。行駛由 [drive_session.py](yolo11n/utils/drive_session.py) 管理 |
| `augmentation.py` | Colab 第 4 節 `project4_motion_kernel`。舊設定缺少 `motion_kernel` 時使用旋轉線核 |
| `preprocessing.py` | 車控第 4 節可選 `project4_tape` 遮罩 |
| `LatestSlot`、`DisplayWorker` | 背景限速預覽與最新影格交接 |
