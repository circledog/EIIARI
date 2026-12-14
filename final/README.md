# Final 智慧貨車

## 建立地圖與模擬任務

在儲存庫根目錄執行 `python -m final.editor` 開啟地圖編輯器。Linux 若缺少 Tk 可安裝發行版的 Python Tk 套件。讀取站點照片另需 OpenCV，AprilTag 需要含 ArUco 的 OpenCV 版本。

1. 點空白處新增站點。可填 QR 文字、`apriltag:ID` 或地圖資料夾下的參考照片。
2. 依序點兩個站點，建立有方向的路段，並可標記藍、綠或紅區。存成 JSON 後可再次載入。
3. 按「設定取送貨」，依序選起點、取貨點和送貨點。可點地圖，也可用站點照片選取。
4. 點路線上的下一站模擬到站。使用「發現角錐」或「道路封閉」模擬事件。綠區在角錐前找合法左轉路段，紅區封閉則維持停車。分別到站後按「已取貨」和「已卸貨」。

無桌面環境時可用 `python -m final MAP.json ORDER.json`。訂單 JSON 包含 `start`、`pickup`、`dropoff` 三個站點 ID。也可在 Python 中使用 `RoadMap` 和 `Delivery`。

模擬器保留作為測試地圖、改道與取送貨狀態的工具。實車流程見下方。[開發與驗收計畫](doc/PLAN.md)

## 採集 Final 資料

在 JetBot 的 Jupyter 開啟 [Capture.ipynb](Capture.ipynb)，執行程式碼儲存格。

![資料採集介面，畫面由上到下是相機、方向鍵、拍照與下載按鈕，以及採集欄位](doc/images/capture.png)

1. 選相機並按「開啟相機」。聚焦方向鍵區後，用 WASD／方向鍵移車，也可用滑鼠按按鈕。車子直行偏斜時再微調左右輪配平。
2. 按「定格拍照」後，車子會停止出力，照片顯示在拍照按鈕下方。可點照片標目標點，也可直接存檔。
3. 填「採集場次」，選路況與路牌，再按「儲存照片」。站點 ID 和賽道區選填。採集到角錐時，把路況設為「實體路障」，再選「固定」或「起跑後放置」。一般路牌真偽不清楚時可選「待確認」，干擾圖卡選「假」。

### 打包下載

1. 先按「儲存照片」。只有已儲存的照片會進 ZIP。
2. 按拍照區的「打包下載」。Notebook 會將目前採集目錄內各場次的照片與逐張 JSON 紀錄打成一個 ZIP，再於畫面底部顯示下載連結。
3. 點「下載」連結，把 ZIP 存到操作 Jupyter 的電腦。JetBot 上的原始照片會保留，打好的 ZIP 也會留在 `final/data/`。
4. 在電腦解壓縮後，依下節畫 YOLO 方框並整理資料夾。採集 JSON 記錄路況、路牌、場次、站點和選填目標點。目標點只是一個座標，路牌和障礙物仍需標註方框。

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

在電腦或 Colab 開 [Training.ipynb](Training.ipynb)。選擇已解壓的 YOLO 資料集根目錄，選裝置和輪數。先按「檢查資料」，確認通過後按「訓練並匯出 ONNX」。訓練結果位於 `final/runs/<訓練名稱>/`。

![訓練介面，包含資料集、裝置、輪數、資料增強與匯出按鈕](doc/images/training.png)

也可以從儲存庫根目錄執行：

```bash
python -m final.train --dataset /path/to/dataset --check-only
python -m final.train --dataset /path/to/dataset --device 0 --epochs 30 --augment --export
```

`--augment` 會加上旋轉與隨機方向動態模糊。先前 Project 6 的資料集與指令可照原方式使用。Final 的 `--model v4` 可用 Darknet 做比較，需提供 `--darknet` 與 `--weights`。下方車控入口使用 Final 的 YOLO11 原始輸出 TensorRT 引擎。

## JetBot 推論與車控

![取送貨介面，包含相機、地圖、引擎、站點、轉向參數與取卸貨確認按鈕](doc/images/inference.png)


1. 把訓練產出的 `best.onnx` 複製到 JetBot，在目標車上建置引擎。

   ```bash
   python -m final.deploy --onnx /path/to/best.onnx --engine final/runs/final.engine
   ```

2. 用地圖編輯器建立單向路段並存到 `final/data/`。每個路口與站點設置對應的 QR 或 AprilTag。把分岔設成地圖節點，將綠區角錐前的合法分支設成左轉。紅區標為 `red`。實車要求連續辨識到足夠大的站點標記。場景照比對可在地圖編輯時使用。
3. 開啟 [Inference.ipynb](Inference.ipynb)，選地圖、引擎與取送貨站點。先架高車輪，確認畫面與起點標記，再勾選跑道淨空並啟動。起點標記未確認時車保持停止。
4. 先低速校正轉向秒數。正常巡航依兩條車道線估算中點。固定角錐使用有逾時的避障，綠區需確認仍在地圖標定的轉向點才執行左轉。車輛占道或車道辨識失敗時保持停止。有效停車牌停 2 秒、平交道停 5 秒，行人減速，道路封閉鎖定停車。干擾圖卡略過，達門檻的未知路牌保持停車。
5. 到取貨點和送貨點後分別按「已取貨」及「已卸貨」。影像、推論或瀏覽器心跳逾時會切掉馬達出力。
