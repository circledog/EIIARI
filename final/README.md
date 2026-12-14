# Final 智慧貨車模擬

在儲存庫根目錄執行 `python -m final.editor` 開啟地圖編輯器。Linux 若缺少 Tk 可安裝發行版的 Python Tk 套件。讀取站點照片另需 OpenCV，AprilTag 需要含 ArUco 的 OpenCV 版本。

1. 點空白處新增站點。可填 QR 文字、`apriltag:ID` 或地圖資料夾下的參考照片。
2. 依序點兩個站點，建立有方向的路段，並可標記藍、綠或紅區。存成 JSON 後可再次載入。
3. 按「設定取送貨」，依序選起點、取貨點和送貨點。可點地圖，也可用站點照片選取。
4. 點路線上的下一站模擬到站。使用「發現角錐」或「道路封閉」模擬事件。綠區在角錐前找合法左轉路段，紅區封閉則維持停車。分別到站後按「已取貨」和「已卸貨」。

無桌面環境時可用 `python -m final MAP.json ORDER.json`。訂單 JSON 包含 `start`、`pickup`、`dropoff` 三個站點 ID。也可在 Python 中使用 `RoadMap` 和 `Delivery`。

模擬器保留作為測試地圖、改道與取送貨狀態的工具。實車流程見下方。[開發與驗收計畫](doc/PLAN.md)

## 採集 Final 資料

在 JetBot 的 Jupyter 開啟 [Capture.ipynb](Capture.ipynb)。沿用 Project 7 的 WASD／方向鍵、相機與配平。定格會停止出力，可點照片標目標點。填採集場次，選路況與路牌，再按「儲存照片」。站點 ID 選填。路牌真偽不清楚時選「待確認」。角錐按實體路障記錄，另選固定或起跑後放置。可額外記錄藍、綠或紅區。打包 ZIP 同時保留影像與逐張 JSON，場次可用於隔離訓練與驗證資料。此介面記錄影像級路況與路牌，YOLO 框仍需另行標註。

## 訓練與匯出

用 [Capture.ipynb](Capture.ipynb) 採集路況，再用 YOLO 標註工具逐框標記。以 [classes.txt](classes.txt) 的順序配置 ID。四種有效牌是停車、行人、平交道、道路封閉。《路標.docx》中的動物、玩偶與花卉圖卡歸為 `decoy_sign`。難以確認的牌用 `unknown_sign`。角錐與車輛各自標框。無物件的照片使用空白標註檔。把不同採集場次分到訓練與驗證資料夾。

```text
dataset/
  classes.txt
  images/train/
  images/val/
  labels/train/
  labels/val/
```

在電腦開 [Training.ipynb](Training.ipynb)，或從儲存庫根目錄執行：

```bash
python -m final.train --dataset /path/to/dataset --check-only
python -m final.train --dataset /path/to/dataset --device 0 --epochs 30 --augment --export
```

`--augment` 會加上旋轉與隨機方向動態模糊。先前 Project 6 的資料集與指令可照原方式使用。Final 的 `--model v4` 可用 Darknet 做比較，需提供 `--darknet` 與 `--weights`。下方車控入口使用 Final 的 YOLO11 原始輸出 TensorRT 引擎。

## JetBot 推論與車控

1. 把訓練產出的 `best.onnx` 複製到 JetBot，在目標車上建置引擎。

   ```bash
   python -m final.deploy --onnx /path/to/best.onnx --engine final/runs/final.engine
   ```

2. 用地圖編輯器建立單向路段並存到 `final/data/`。每個路口與站點設置對應的 QR 或 AprilTag。把分岔設成地圖節點，將綠區角錐前的合法分支設成左轉。紅區標為 `red`。實車要求連續辨識到足夠大的站點標記。場景照比對可在地圖編輯時使用。
3. 開啟 [Inference.ipynb](Inference.ipynb)，選地圖、引擎與取送貨站點。先架高車輪，確認畫面與起點標記，再勾選跑道淨空並啟動。起點標記未確認時車保持停止。
4. 先低速校正轉向秒數。正常巡航依兩條車道線估算中點。固定角錐使用有逾時的避障，綠區需確認仍在地圖標定的轉向點才執行左轉。車輛占道或車道辨識失敗時保持停止。有效停車牌停 2 秒、平交道停 5 秒，行人減速，道路封閉鎖定停車。干擾圖卡略過，達門檻的未知路牌保持停車。
5. 到取貨點和送貨點後分別按「已取貨」及「已卸貨」。影像、推論或瀏覽器心跳逾時會切掉馬達出力。
