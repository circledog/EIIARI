# EIIARI

## 共用 Python 環境

在電腦或訓練伺服器使用 Python 3.11 或 3.12，從儲存庫根目錄執行。

```bash
python -m pip install -r requirements.txt
```

需要特定 CUDA 版本時，先依 PyTorch 官方指示安裝配對的 `torch` 和 `torchvision`。根目錄依賴已包含 `opencv-python`，使用同一環境時請避免再裝另一種 OpenCV wheel。Final 桌面地圖編輯器另需要作業系統的 Tk 套件，例如 Ubuntu 的 `python3-tk`。AprilTag 需確認目前 OpenCV 有 ArUco 模組。Project 5/6 的 YOLOv4 訓練仍須依各自文件準備 Darknet 執行檔。

JetBot Nano 的 Python 3.6 依賴由同一份檔案的版本條件選取。請使用原 JetPack/Jupyter 環境內與 CUDA 相容的 OpenCV、PyTorch、TensorRT、PyCUDA 和 torch2trt，並依車端文件準備 JetBot 與相機模組。YOLO 訓練及 CPU ONNX 驗證使用電腦環境。

| 專案 | 文件 |
|---|---|
| Project 4 車道跟隨 | [訓練與車端部署](project4/README.md) |
| Project 5 車輛偵測 | [資料、標註與訓練](project5/README.md) |
| Project 6 路牌辨識與循線 | [操作與驗收](project6/README.md) |
| Project 7 自主避障 | [採集、訓練與車端推論](project7/README.md) |
| Final 智慧貨車 | [地圖與取送貨模擬](final/README.md) |
| JetBot Studio | [安裝與測試](studio/README.md) · [網頁教學](studio/tutorial.md) |


開發與程式索引見 [HANDOFF](HANDOFF.md)。
