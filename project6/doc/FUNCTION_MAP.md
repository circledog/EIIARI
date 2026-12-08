# Project 6 函式地圖

程式入口、資料流與來源見 [CODE_MAP.md](CODE_MAP.md)。

| 要找的行為 | 位置與函式 |
| --- | --- |
| 標註檢查與 ZIP | [prepare_dataset.py](../prepare_dataset.py) 的 `read_labels`、`collect`、`main` |
| 訓練資料、旋轉與動態模糊 | [train.py](../train.py) 的 `validate_dataset`、`augment`、`rotate_labels`、`project4_motion_kernel` |
| 訓練與接續 | [train.py](../train.py) 的 `build_parser`、`train` |
| 匯出檢查 | [yolo_to_onnx.py](../yolo11n/yolo/yolo_to_onnx.py) 的 `export_onnx`、`check_onnx` |
| 推論和取像 | [inference.py](../yolo11n/inference.py) 的 `load_detector`、`open_camera`、`close_camera`，TensorRT 解碼見 [utils/yolo.py](../yolo11n/utils/yolo.py) |
| 取像迴圈、逾時與顯示 | [inference.py](../yolo11n/inference.py) 的 `process_camera`、`FrameProcessor.inspect/render`。馬達寫入鎖見 [DriveSession](../yolo11n/utils/drive_session.py)，最新幀佇列見 [PreviewWorker](../yolo11n/utils/preview.py) |
| 雙線、前視點與路牌動作 | [road.py](../yolo11n/road.py) 的 `get_average_lines`、`lane_center`、`lane_motor_values`、`apply_signs` |
| 轉向與輪差 | [SteeringController](../yolo11n/control.py) 的 `raw_angle/update`、[DualLookaheadController](../yolo11n/control_dual.py) 的 `update_lane/filter_alpha` |
| 拍照、目標點與分流 | [photo_storage.py](../photo_storage.py) 的 `filename/save` |

- `train.train_v4` 準備 Darknet 資料路徑並呼叫 Project 5 的訓練函式。
- `evaluate.read_test` 驗證測試資料並讀取 COCO 格式的標註。`load_detector` 載入 Darknet 或 Ultralytics 權重。`score_predictions` 計算 AP 及 precision、recall。`evaluate` 串接上述流程並輸出報告。
