# Code Map

| 要改什麼 | 入口與關鍵函式 | 驗證 |
|---|---|---|
| 任務註冊、角色與資源獨占 | [任務發現](../studio/tasks/__init__.py) `discover` → [server](../studio/server.py) `make_app` → [jobs](../studio/jobs.py) `Manager.start_task` | `test_runner.py` |
| 預覽背壓與連線安全 | [runner](../studio/runner.py) `Runner._frame_worker` → [stream](../studio/stream.py) → [task.js](../studio/static/task.js)；[camloop](../studio/camloop.py) `CameraLoopRuntime._watchdog` | `test_runner.py`、`test_camloop.py` |
| Project 6 定格、標點、存檔 | [捕捉 UI](../studio/static/p6_capture.js) → [採集 Runtime](../studio/tasks/p6_capture/runtime.py) `command` → [照片儲存](../project6/photo_storage.py) `save` | `test_p6.py` |
| Project 6 資料集 ZIP | [採集 API](../studio/tasks/p6_capture/web.py) `PackApi`、`pack`、`DownloadApi` | `test_p6.py` |
| Project 6 推論、路牌與雙前視點 | [行駛 Runtime](../studio/tasks/p6_drive/runtime.py) `step`、`_drive`、`render` → [共用循線與路牌](../project6/yolo11n/road.py)；[控制參數](../studio/tasks/p6_drive/__init__.py) | `test_p6.py`、[車端測試](../studio/README.md) |
| Project 6 ONNX → TRT | [模型 API](../studio/tasks/p6_drive/web.py) `ConvertApi` → [轉換工作](../studio/tasks/p6_drive/convert.py) `main` → [TRT 載入](../project6/yolo11n/utils/yolo.py) `TrtYOLO11` | `test_p6.py`、[車端測試](../studio/README.md) |
| Project 4 車道跟隨、模型庫、PC 訓練 | [lane_follow](../studio/tasks/lane_follow/) → [Project 4](../project4/README.md) | `test_lane.py` |
| 避障、點選目標前進 | [navigate](../studio/tasks/navigate/) → `Runtime.step`、`Planner`、`LabelStore` | `test_navigate.py` |
| 目標搜尋、地圖 | [search](../studio/tasks/search/) → `Runtime.step`、`grid_map.py`、`reconstruct.py` | `test_search.py` |
