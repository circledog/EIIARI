# Final 智慧貨車模擬

在儲存庫根目錄執行 `python -m final.editor` 開啟地圖編輯器。Linux 若缺少 Tk 可安裝發行版的 Python Tk 套件。讀取站點照片另需 OpenCV，AprilTag 需要含 ArUco 的 OpenCV 版本。

1. 點空白處新增站點。可填 QR 文字、`apriltag:ID` 或地圖資料夾下的參考照片。
2. 依序點兩個站點，建立有方向的路段，並可標記藍、綠或紅區。存成 JSON 後可再次載入。
3. 按「設定取送貨」，依序選起點、取貨點和送貨點。可點地圖，也可用站點照片選取。
4. 點路線上的下一站模擬到站。使用「發現角錐」或「道路封閉」模擬事件。綠區在角錐前找合法左轉路段，紅區封閉則維持停車。分別到站後按「已取貨」和「已卸貨」。

無桌面環境時可用 `python -m final MAP.json ORDER.json`。訂單 JSON 包含 `start`、`pickup`、`dropoff` 三個站點 ID。也可在 Python 中使用 `RoadMap` 和 `Delivery`。

這一版在模擬器中驗證地圖、改道與取送貨狀態。感知、行車與馬達仍由 Project 7 的選用模式單獨驗證。真假路牌先採集標籤，待判定標準確認後接入實車辨識。[開發與驗收計畫](doc/PLAN.md)

## 採集 Final 資料

在 JetBot 的 Jupyter 開啟 [Capture.ipynb](Capture.ipynb)。沿用 Project 7 的 WASD／方向鍵、相機與配平。定格會停止出力，可點照片標目標點。填採集場次，選路況與路牌，再按「儲存照片」。站點 ID 選填。路牌真偽不清楚時選「待確認」。角錐按實體路障記錄，另選固定或起跑後放置。可額外記錄藍、綠或紅區。打包 ZIP 同時保留影像與逐張 JSON，場次可用於隔離訓練與驗證資料。此介面記錄影像級路況與路牌，YOLO 框仍需另行標註。
