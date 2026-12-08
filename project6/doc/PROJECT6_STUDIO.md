# Project 6 Studio

網頁按鈕與畫面範例見 [Studio 操作教學](../../studio/tutorial.md)。

## 採集及下載

1. 開啟「Project 6 拍照採集」並啟動任務。左欄是即時預覽。右欄一開始顯示「空」。
2. 按「拍照」。右欄顯示定格照片。點選照片標記目標點，按「存為有標點」，或直接按「存為無標點」。有待存照片時，先儲存或捨棄才可再拍。
3. 查看兩類張數。按「檢查並下載 ZIP」。伺服器檢查空資料集、壞圖、標點檔名格式、座標範圍和磁碟空間。

Studio 資料位於 `$STUDIO_HOME/recordings/p6_capture/`。ZIP 根目錄是 `project6_photos/`。相片保留原始尺寸，標點只畫在預覽上。

| 資料夾 | 格式 |
|---|---|
| `with_target/` | `xy_<x>_<y>_<id>.jpg`，原圖像素座標，左上為原點。沿用 Project 4 的檔名規則 |
| `without_target/` | `<id>.jpg`，未標目標點的照片 |

YOLO 路牌訓練需要另外標註路牌的類別和 bounding box。兩類照片都可帶回電腦做路牌標註。目標點是循線標註。已知相機被占用時，先停止其他 Studio 任務或在 Jupyter 釋放相機。

## 上傳 ONNX 與轉換

1. 在電腦訓練與匯出固定尺寸的 Project 6 YOLO11n ONNX。依 [Project 6 清單](USER_CHECKLIST.md) 設定 320×320、四類、無內建 NMS。
2. 在車上打開「Project 6 路牌辨識與循線」，上傳 ONNX，按「轉換 TensorRT」。工作等待相機任務釋放資源後執行，頁面顯示工作狀態和日誌。
3. 轉換成功後，啟動任務。車端沿用 TensorRT 7.x／8.x、PyCUDA 與 `trtexec`。引擎經載入檢查後才取代 `$STUDIO_HOME/models/p6_drive/active.engine`。若轉換失敗，已有引擎仍可用。

## 推論與行駛

啟動任務先進入推論預覽，畫面顯示路牌框、車道線、近點及雙前視模式下的遠點。確認畫面和跑道後，勾選確認框，再按「開始行駛」。執行中可切換單／雙前視點及調整控制參數與路牌尺寸門檻。可即時切換「框最長邊／純框寬」，也可調整追蹤 IoU 和保留時間。預覽區會區分未偵測、未過尺寸門檻、已觸發和當前動作。尺寸公式與預設值見 [Project 6 README](../README.md#路牌尺寸算法與實拍模型)。控制參數調整方法見 [CONTROL_TUNING](CONTROL_TUNING.md)。

「停止馬達」保留預覽。「停止任務」釋放相機與引擎。道路封閉會鎖住行駛，確認跑道後需重啟任務。相機或推論逾時由車端看門狗停車，頁面心跳失效也會觸發停車。

## 開發入口

- 定格 JPEG 留在採集 runner，工作區持有該張的隨機 ID。儲存時使用同一份 JPEG，標點先換算為原圖座標。已完成的存檔可用同一 ID 重試。
- 控制 loop 只送最新一份推論結果。繪圖、JPEG 編碼與網路傳輸由 Studio 既有的預覽路徑處理。
- 路線和路牌邏輯共用 `project6/yolo11n/road.py`。起停與資源管理交由 Studio。詳細檔案入口見 [Code Map](../../studio/doc/CODE_MAP.md)。
