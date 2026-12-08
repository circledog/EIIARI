# Project 6｜JetBot 路牌辨識與走直線實作計畫

在 Jetson Nano／JetBot 上以 YOLO11n 辨識四類路牌，沿雙線車道行駛並依路牌控制馬達。

| 要找的內容 | 入口 |
| --- | --- |
| 蒐集、訓練、部署與繳交指令 | [工作清單](USER_CHECKLIST.md) |
| 程式入口、檔案與資料流 | [程式地圖](CODE_MAP.md) |
| 函式與 Notebook 儲存格 | [函式地圖](FUNCTION_MAP.md) |
| 模式切換、車控公式與調參 | [車控調參指南](CONTROL_TUNING.md) |
| 選資料夾並檢查 YOLO 標註框 | [標註預覽 Notebook](YOLO_Label_Preview.ipynb) |

## 截止時間與評分

| 項目 | 截止時間（台灣時間） | 配分 |
| --- | --- | --- |
| 實車 DEMO | 2026/12/07（一）12:00 | 實作共 70%，其中資料蒐集 10%、模型訓練 20%、JetBot 路牌偵測與走直線 40% |
| 小組與個人報告 | 2026/12/11（五）23:59，以 I 學園上傳時間為準 | 報告與提交成果 30%（小組 PDF、實作程式、個人 PDF、影片連結） |

課程補交規則為逾期一週打九折，每再遲交一週再打九折，最多遲交兩週。依據為教材簡報第 51–55 頁。

## 建議時程與分工

| 日期 | 工作與依賴 | 建議主責 | 完成證據 |
| --- | --- | --- | --- |
| 11/30–12/01 | 確認 Nano、鏡頭與馬達可用。準備雙線直線賽道與四類路牌，拍攝、標註及切分 | 資料與標註 | 各類與各切分數量、標註樣例、`road_signs.zip` |
| 12/02–12/03 | 用 Colab GPU 訓練、檢查驗證集、匯出 ONNX。Nano 環境盤點可並行 | 訓練與匯出 | `best.pt`、`last.pt`、`best.onnx`、訓練紀錄與版本 |
| 12/04 | 在目標 Nano 建立 TensorRT engine，完成單張圖與不動車的鏡頭預覽 | 部署與車控 | 建置記錄、路牌框與車道線預覽 |
| 12/05–12/06 | 調整循線，跑完驗收表，保留補測與 DEMO 彩排時間 | 部署與驗收 | 實測表、實車影片與問題修正紀錄 |
| 12/07 12:00 前 | 以 JetBot 展示走直線與四類路牌動作 | 全組 | DEMO 紀錄與影片連結 |
| 12/08–12/11 | 彙整圖表、問題與分工，檢查壓縮檔和 PDF，於截止前上傳 | 報告彙整與全組 | 小組封包、個人 PDF、上傳紀錄 |

小組啟動時將主責改成實際姓名，確認可借用車輛的時段。結案時以實際工作內容填寫貢獻比例，合計 100%。

## 實作流程

### 1. 蒐集、標註與切分

依[工作清單第 2 節](USER_CHECKLIST.md#2-在-jetbot-拍攝在電腦標註)操作。ZIP 根目錄為 `road_signs/`，含 `images/{train,val}/` 與 `labels/{train,val}/`。YOLO 標註每框一列 `class x_center y_center width height`，座標與尺寸須正規化。

| 模型 ID | 類別 | 路牌圖樣（附件《路標》） | 車控 ID | 預期動作 |
| --- | --- | --- | --- | --- |
| 0 | `stop` | 紅色八角形「停」 | 0 | 停 2 秒，雙線有效時恢復循線 |
| 1 | `pedestrian` | 紅邊三角行人圖案 | 2 | 左右輪各乘當下循線輪速的 0.70 |
| 2 | `rail` | 交叉標誌與「停看聽」 | 1 | 停 5 秒，雙線有效時恢復循線 |
| 3 | `blocked` | 紅圓白橫槓 | 3 | 停車並結束本輪行駛 |

部署使用 `class_map=(0, 2, 1, 3)` 對應車控 ID，訓練標註沿用表中的模型 ID。

### 2. 訓練與匯出

[工作清單第 3 節](USER_CHECKLIST.md#3-在-colab-或自有環境訓練與匯出)涵蓋資料集 UI、CLI、Drive 與接續。預設訓練由官方 `yolo11n.pt` 開始，增強副本採 ±12° 旋轉並同步更新標註，再加 3、5、7 或 9 像素的隨機方向動態模糊。ONNX 固定 batch 1，關閉內嵌 NMS 與 simplify。報告記錄 precision、recall、mAP50、mAP50–95 及各類誤判。

### 3. 在目標 Nano 部署與預覽

依[工作清單第 4–5 節](USER_CHECKLIST.md#4-把模型放到-nano建立並測試引擎)建置 FP16 引擎並確認預覽。路牌信心門檻預設 0.30。循線採灰階／模糊、Canny、ROI、Hough 與左右線平均。亮膠帶場景可從車道輸入切換為 `project4_tape`，再核對預覽。

#### 車控公式

循線選單可切換單、雙前視點。完整公式與症狀對照見[車控調參指南](CONTROL_TUNING.md)。

## 實車驗收與 DEMO

建議每個主要場景至少重複三次。紀錄日期、模型版本、光線、起點、各次實際動作與影片時間碼。停車時間從輪速歸零起算，預覽值與實車結果皆可保留。以下預期為驗收依據，結果待實測。

| 情境 | 通過條件 | 實測／證據 |
| --- | --- | --- |
| 雙線直線與無路牌 | 車從起點走到終點，維持在車道內；起始有偏移時修正方向正確 | 待測 |
| 只有單線或無線 | 兩輪歸零；恢復有效雙線後才可循線 | 待測 |
| `stop` | 停約 2 秒後恢復循線；同類觸發後 10 秒內不再觸發 | 待測 |
| `pedestrian` | 觸發時，輪速記錄約為同畫面循線計算值的 70% | 待測 |
| `rail` | 停約 5 秒後恢復循線；同類觸發後 10 秒內不再觸發 | 待測 |
| `blocked` 與多牌同框 | 達門檻的 `blocked` 優先，即使正處於停車計時也停車並退出；其他可觸發路牌取目前尺寸算法的最高分 | 待測 |
| 小框與門檻 | 框最長邊預設共用門檻 50 px。純框寬模式的平交道預設 30 px，其他 50 px | 待測 |
| 手動停止與鏡頭逾時 | 按「停止馬達」後馬達停止；影格超過 2 秒未更新時停止行駛 | 待測 |

DEMO 依序展示直線循線、行人減速、停車 2 秒、平交道停車 5 秒，以及道路封閉後結束。另存全景影片和車控畫面，確保路牌與車輛動作能在證據中對應。若一次連跑受場地限制，分段錄製並記下各段測試條件與時間碼。

## 問題處理與交付

| 問題 | 處理與驗證 |
| --- | --- |
| 標註缺檔、類別顛倒或驗證資料過於相似 | 重新核對同名檔、類別對照及拍攝批次，重跑配對與驗證 |
| Colab 中斷或顯示記憶體不足 | 將權重與日誌保存在 Drive，依 notebook 支援的方式接續；需改 batch 時使用新 run 並記錄設定 |
| TensorRT 無法解析 ONNX | 保存第一個解析錯誤與套件版本，檢查 opset、輸入輸出、靜態尺寸及匯出選項；修正後在目標 Nano 重建及重新預覽 |
| 路牌誤判、車偏移或頻繁失線 | 分開看辨識框與循線覆疊；增加對應樣本或調整照明、ROI、Canny、基速。每次更動後重跑關聯場景 |
| 鏡頭讀取或馬達反應異常 | 停車後檢查裝置索引、取像程序與馬達接線，重新完成預覽與抬輪測試 |

繳交格式與上傳檢查見[工作清單第 6 節](USER_CHECKLIST.md#6-組裝並繳交)。報告要求依簡報第 53 頁。

## 附件索引

| 附件 | 用途 |
| --- | --- |
| `Project6_路牌辨識與走直線_YOLO11n.pptx` | 課程流程、部署建議、評分、截止時間與報告格式 |
| `路標.docx` | 四種路牌圖樣。圖樣排列依序是 stop、rail、pedestrian、blocked |
| `JetBot_Data_Collection.ipynb` | CSI 鏡頭預覽、拍照定格及選用目標點，依有無標點分流存檔 |
| `YOLO11n_Colab_Training_project6.ipynb` | 資料檢查、訓練、權重保存與 ONNX 匯出 |
| `yolo11n.zip` | 教材原始部署範例。實作入口為 `project6/yolo11n/` |

交付時可用下列欄位追蹤成果：**組別**＿＿、**成員與分工**＿＿、**資料版本**＿＿、**模型 run**＿＿、**Nano 環境與 engine 版本**＿＿、**實測紀錄位置**＿＿、**DEMO／成果影片**＿＿、**上傳日期時間**＿＿。

## Studio 車端介面

Studio 提供定格拍照、選用目標點、分流儲存、資料集 ZIP、路牌辨識與單／雙前視點控制，以及車端 TensorRT 轉換。見 [操作步驟](../doc/PROJECT6_STUDIO.md)。

## 選模型訓練與實拍測試

車外訓練可用 `--model v4|v8|v11`，原來省略 `--model` 的指令仍預設 YOLO11n。YOLOv8 預設使用 `yolov8n.pt`。YOLOv4 使用 AlexeyAB Darknet，需要 `--darknet /path/to/darknet` 和起始 `--weights /path/to/yolov4.conv.137`，以 `--max-batches` 設訓練步數。YOLOv4 產出配對的 `yolov4.cfg` 與 `weights/yolov4_best.weights`（若沒有最佳權重則使用 final）。訓練 Notebook 內可選模型。評分請開啟 [YOLO_Evaluation.ipynb](YOLO_Evaluation.ipynb)，依序選擇訓練紀錄與其 `weights/` 內的權重檔。Notebook 掃描專案根目錄及 `project6/` 下的 `runs/project6/`。

實拍集解壓成與訓練資料集並列的 `project6/project6_車道標示/`。目錄內需要 `classes.txt`（依序 `stop`、`pedestrian`、`rail`、`blocked`）、`images/test/`，以及同檔名的 YOLO `labels/test/*.txt`。無路牌照片也要有空的標註檔，用以區分無目標與尚未標註。

在電腦的訓練環境與 `project6/` 下執行：

```bash
python -m pip install pycocotools
python evaluate.py --dataset 'project6_車道標示' --check-only
python evaluate.py --dataset 'project6_車道標示' --model v11 --weights runs/project6/road11_aug/weights/best.pt --device 0
```

YOLOv8 改成 `--model v8` 並指定其四類 `.pt` 權重。YOLOv4 用 `--model v4 --weights /path/to/yolov4_best.weights --cfg /path/to/yolov4.cfg`，在 CPU 用 OpenCV 4.x 評分。如果目前的 OpenCV 已升到 5.x，請在此環境安裝 `opencv-python<5`。Darknet 權重缺少類別名稱，訓練時的 ID 順序須與 Project 6 一致。

評分只載入現有模型，在 `images/test` 上推論。報告包含整體與各類的 COCO AP50、AP50–95，及 IoU 0.50、預設信心值 0.25 下的 precision、recall。各類沒有正樣本時 AP 和 recall 為空值。可用 `--output runs/evaluation.json` 存報告。這個評分入口在車外執行，車端控制與 TensorRT 部署目前沿用 YOLO11n 介面。

評分另列逐張車控選牌結果。標註和預測都套用所選尺寸算法、對應門檻及封閉牌優先規則，預測另外套用信心門檻。推論與評分 Notebook 都可調「路牌尺寸門檻」，CLI 對應 `--sign-size-threshold`。推論行駛時滑桿放開後於下一個處理影格生效。降低門檻會讓較小的框也能觸發。每張照片獨立評分。停車計時與跨影格追蹤須用連續影像或實車驗證。

行駛時，停車牌和平交道先做同類別的框重疊配對（IoU ≥ 0.30），再套用尺寸門檻。每個追蹤 ID 各可觸發一次，觸發後分別停 2 秒、5 秒。預設漏檢保留 1 秒，重新配對成功會沿用原 ID。推論 Notebook 與 Studio 可即時調整追蹤 IoU（0.05–1.00）及保留時間（0.1–5.0 秒），用途顯示在滑塊右側。CLI 可用 `--track-iou` 與 `--track-max-gap`。若超過保留時間或畫面變化大到配對失敗，原牌也可能取得新 ID。預覽會顯示「此路牌已觸發」。行人按當前畫面減速，道路封閉仍優先並鎖定停車。


### 路牌尺寸算法與實拍模型

推論 Notebook 與 Studio 可即時切換「框最長邊」和「純框寬」。兩種算法都將尺寸換算為 `416 × 採用的邊長 ÷ 畫面寬度`，分數須嚴格大於門檻才有資格觸發。框最長邊預設四類共用 50。純框寬預設平交道 30，其餘 50。切換時沿用原本的追蹤 ID、停車倒數和道路封閉狀態。推論與評分的 CLI 都接受 `--sign-size-mode longest|width` 和 `--rail-size-threshold`。

Notebook 可關閉預覽或選 1／3／5 FPS，畫面只保留最新一張待送 JPEG。辨識 FPS 和 YOLO＋車道耗時另行顯示。

`Project6_JetBot_real_v2.zip` 的 `yolo/best.pt` 和 `yolo/best.onnx` 是訓練後產物。將它們放在 Git 外，推論時選擇對應檔案或在 Nano 上轉出 engine。ONNX 是 opset 12、輸入 `1×3×320×320`、輸出 `1×8×2100`。Nano 可用 Studio 上傳轉換，或由 repo 根目錄執行：

```bash
python3 -m project6.yolo11n.yolo.onnx_to_tensorrt --onnx "$ONNX_PATH" --engine "$ENGINE_PATH" --fp16
```

在目標 Nano 上建置後，先用真實路牌和架高車輪驗證。Python 建置器支援 TensorRT 7.x 與 8.x 的建置 API，實際支援的 ONNX 算子取決於板子上的 TensorRT 版本。
