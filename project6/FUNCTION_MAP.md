# Project 6 函式地圖

「車控 Notebook」指 [yolo11n/project6.ipynb](yolo11n/project6.ipynb)。入口與資料流見[程式地圖](CODE_MAP.md)。用 cell ID 搜尋 Notebook 原始檔。

| 要找的行為 | 位置 | 函式及輸入／輸出 |
| --- | --- | --- |
| 圖片續號、同名檔處理 | [採集 Notebook](JetBot_Data_Collection.ipynb) `jetbot-collect-04` | `next_image_number(folder)` 找下一個編號；`save_numbered_image(frame, folder, number, quality)` 寫 JPEG 並回傳路徑與下一號 |
| 按鈕、相機預覽與關閉 | 採集 Notebook `jetbot-collect-04`／`-06` | `JetBotCollector.capture_one()` 將最新有效影格存檔；`_preview_loop()` 更新預覽；`close()` 停止並釋放相機 |
| 無標註、類別錯誤、跨切分重複 | [prepare_dataset.py](prepare_dataset.py) | `main()` 解析參數並打包；`collect(folder, split, seen)` 回傳圖片／標註配對與類別計數；`read_labels(path)` 驗證 YOLO 五欄 |
| 解壓、配對、產生 YAML | [Colab Notebook](YOLO11n_Colab_Training_project6.ipynb) `project6-06`／`-08` | 頂層程式由 Drive ZIP 建立 train／val，檢查配對，輸出 `data.yaml` 與訓練副本 |
| 旋轉後標註框位置 | Colab Notebook `project6-08` | `rotate_labels(label_path, matrix, width, height)` 將原始框四角仿射變換，重算外接框並輸出 YOLO 文字 |
| 動態模糊方向及舊 run | Colab Notebook `project6-08` | `project4_motion_kernel(length, direction)` 生成正規化線核；`rotated_line_kernel(length, direction)` 用於接續較早的 run；`cv2.filter2D` 套用核 |
| 訓練、驗證或 ONNX 匯出 | Colab Notebook `project6-12`／`-14`／`-16` | 頂層程式依序呼叫 `YOLO.train()`、`predict()`、`export()`，並檢查 ONNX opset 與張量形狀 |
| 訓練檔與部署檔的交接 | Colab Notebook `project6-16`、車控 Notebook `project6-02` | Colab 匯出 `best.onnx`；Nano 建立 `yolo/best_nano.engine` 後，車控本呼叫 `TRT_YOLO(...)` 載入 |
| 手動匯出或建引擎 | [yolo/](yolo11n/yolo/) | `yolo_to_onnx.check_onnx(path)` 驗證匯出；`onnx_to_tensorrt.build_engine(...)` 解析 ONNX 並序列化引擎 |
| TensorRT 輸入、輸出與資源 | [utils/yolo.py](yolo11n/utils/yolo.py) | `TRT_YOLO` 載入引擎；`TrtYOLO11.detect(img, conf_th)` 接受 BGR 並回傳原圖座標框、分數、類別；`decode_yolo11(...)` 解析張量、NMS、反算座標及類別；`close()` 釋放資源 |
| 類別名稱、推論畫框與 CLI | [yolo_classes.py](yolo11n/utils/yolo_classes.py)、[visualization.py](yolo11n/utils/visualization.py)、[trt_yolo11.py](yolo11n/trt_yolo11.py) | `get_cls_dict(...)` 依映射找類名；`BBoxVisualization.draw_bboxes(...)` 畫框；`main(argv)` 執行單張、影片或相機推論 |
| 白膠帶遮罩、亮色背景干擾 | [lane_mask.py](yolo11n/utils/lane_mask.py)、車控 Notebook `project6-08` | `lane_mask(bgr, ...)` 輸出 0／255 膠帶遮罩。`LANE_INPUT='project4_tape'` 將遮罩送入原有 Canny／Hough 流程 |
| ROI、循線與藍色目標點 | 車控 Notebook `project6-08`／`-12` | `getROI(img, vertices)` 遮罩；`getAverageLines(origin_road)` 擬合左右線；`lane_center(lines, fraction)` 取指定高度中點；`draw_lane(frame, lines)` 畫回原圖 |
| 轉向角、PID、輪速緩升 | 車控 Notebook `project6-10`、[control.py](yolo11n/control.py) | `lane_motor_values(lines, controller, now, far_fraction)` 轉換車道中點；`SteeringController.raw_angle(x,y)` 求角度；`update(xy, now)` 回傳左右輪指令及狀態；`reset()` 清除過去狀態 |
| 雙前視點轉向、時間濾波與退回單點 | [control_dual.py](yolo11n/control_dual.py)、車控 Notebook `project6-14` | `update_lane(near_x, far_x, now)` 接收兩個點，`raw_angle()` 算方向修正，`filter_alpha(dt)` 算每幀濾波係數。第 7 節下拉選單切換 |
| 路牌優先序、冷卻和停車 | 車控 Notebook `project6-10`／`-14` | `reset_actions()` 初始化狀態；`getNearest(...)` 依門檻、冷卻、封閉優先與框寬選類；`apply_signs(...)` 套用減速／停車。行駛格檢查影格時效後寫馬達 |
| 車控相機與收尾 | 車控 Notebook `project6-06`／`-14` | 第 3 節開相機；`stop_driving()` 只停車；`close_resources()` 停車並由 `finish_cleanup()` 等背景工作結束後釋放資源 |
| 行駛預覽卡頓、跳幀與停止 | [preview.py](yolo11n/utils/preview.py)、[latest_slot.py](yolo11n/utils/latest_slot.py)、車控 Notebook `project6-12`／`-14` | `PreviewWorker.publish(item)` 覆寫等待顯示的快照；`_run()` 限速取最新幀並呼叫 `render_driving_preview(item)`，在背景畫框、編碼及更新 Widget；`stop(timeout)` 有界等待 |
| 行駛中調參、開始與停止 | 車控 Notebook `project6-14`、[drive_session.py](yolo11n/utils/drive_session.py) | `apply_controls()` 更新參數快照；`drive_frames(session)` 每幀套用；`DriveSession.start()` 啟動背景執行緒，`set_motors()` 與 `stop()` 共用鎖以阻擋停止後的輪速寫入 |

- `photo_storage.filename/save` 將正規化目標點換算成原始照片像素並分流儲存。
- `yolo11n/road.py` 的 `get_average_lines/lane_center/apply_signs/draw_lane` 由推論 Notebook 和 Studio 共用。
