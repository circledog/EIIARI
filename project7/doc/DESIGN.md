# Project 7｜架構與驗證

## 模型

| 架構 | 使用理由 |
|---|---|
| ResNet‑18 | 教材比較基準。殘差捷徑有利於學習較深的表示。以單一雙類場景分類任務比較結果。[He et al., CVPR 2016](https://arxiv.org/abs/1512.03385) |
| MobileNetV2 | 倒殘差與線性瓶頸，設計目標是降低行動裝置推論成本。預設給 Nano 使用，實際速度仍以同一台車和同一輸入尺寸實測。[Sandler et al., CVPR 2018](https://arxiv.org/abs/1801.04381) |

兩種模型用同一份資料切分、224×224 RGB 正規化輸入、兩類 logits 和兩個可選目標點輸出。所有影像計算交叉熵，點標註有效時才加入 Smooth L1。旋轉同時轉換標點，超出畫面的點只略過點損失，照片仍參與分類。沒有任何標點的批次可正常訓練。驗證使用原圖，按 balanced accuracy 選最佳權重。完全相同的檔案在同一切分，近似連拍仍應盡量按場景分批採集。報告另外用未參與訓練選模的新場景驗證路況。[NVIDIA JetBot 避障範例](https://github.com/NVIDIA-AI-IOT/jetbot/tree/master/notebooks/collision_avoidance)

## 程式入口

| 工作 | 入口 |
|---|---|
| 採集和標點 | [Capture.ipynb](../Capture.ipynb) 的 `CapturePanel`，沿用 [Project 6 儲存格式](../../project6/photo_storage.py) |
| 資料包、分類與可選標點 | [data.py](../data.py)，`free/blocked` 各自可放 `with_target/without_target` 或平放 |
| 訓練與匯出 | [train.py](../train.py) 和 [model.py](../model.py)，ONNX 固定 batch 1、opset 11 |
| 車上轉換、載入與推論 | [tensorrt.py](../tensorrt.py)，先驗證候選 engine 再更新輸出 |
| 馬達、相機與逾時 | [vehicle.py](../vehicle.py)，重用 Project 4 相機與 Project 6 `DriveSession`，預覽不在控制迴圈編碼 |
| 回歸測試 | 從 repo 根目錄執行 `python -m unittest discover -s project7/tests` |

驗收時分別量 blocked recall、每帧處理時間和實際避障結果。左右輪配平使用相對增益並限制最高出力。有界的手動指令由鍵盤重複事件更新。自主行駛租期由瀏覽器的 widget 心跳續期，在推論執行緒外有獨立逾時停車。
