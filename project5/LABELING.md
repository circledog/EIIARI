# Project 5｜車輛標註圖解

先依來源影片分組到 train、val、test，再抽影格。相鄰影格留在同一組。方框貼緊每輛目標車的可見範圍，遮擋時仍按同一規則畫框。先統一類別定義。本範例只使用 `car`（ID 0），若要涵蓋公車、卡車，可在標註前增加類別或訂定統一合併規則。

以下是附件《Project5_YOLOv4.pptx》的原始介面截圖。Roboflow 畫面使用課堂的路標示例，專案實作請選自己的車輛照片及類別。

## LabelImg

1. 將 `data/predefined_classes.txt` 改成與本專案 [classes.txt](classes.txt) 相同，再啟動 LabelImg。下圖是修改前的類別清單。Windows 版無法啟動時，可先把程式與影像移到純英文路徑。 [LabelImg 官方 repository](https://github.com/tzutalin/labelImg)

   ![預設類別文字檔，第 17 頁](screenshots/labelimg-classes.png)

2. 選 **Open Dir** 打開一組圖，選 **Change Save Dir** 對應到該組的標註目錄。

   ![開啟影像資料夾，第 19 頁](screenshots/labelimg-open-dir.png)

3. 點左側格式按鈕，將 PascalVOC 切換為 **YOLO**。

   ![切換 YOLO 格式，第 20 頁](screenshots/labelimg-yolo.png)

4. 按 **W** 或右鍵 **Create RectBox**，拖框並選 `car`。同一張圖的所有目標都框完再按 **Ctrl+S**。

   ![繪製車輛框與選標籤，第 21 頁](screenshots/labelimg-box.png)

5. 確認產生同名 `.txt`，再用 **D** 到下一張。無目標圖建立同名空白 `.txt`。

   ![標註畫面與文字檔，第 22 頁](screenshots/labelimg-save.png)

## Roboflow

1. 建專案，類型選 **Object Detection (Bounding Box)**。在 **Upload** 選資料夾，確認後 **Save and Continue**。 [Roboflow 標註文件](https://docs.roboflow.com/annotate)

   ![建立方框偵測專案，第 27 頁](screenshots/roboflow-project.png)
   ![上傳影像，第 28 頁](screenshots/roboflow-upload.png)

2. 進 **Annotate** 並開始手動標註。打開一張圖，選右側 **Bounding Box Tool**，逐車拖框並指定類別。使用自動標註時逐張複核。

   ![Roboflow 方框工具，第 31 頁](screenshots/roboflow-box.png)

3. 複核後加入資料集，依原始影片分組設定切分。建立版本時關閉額外資料增強，讓三種模型共用本專案的增強輸出。

   ![已標註影像與加入資料集，第 33 頁](screenshots/roboflow-review.png)

4. 在生成的版本選 **Export Dataset → YOLO 格式 → Download ZIP**。解壓後可直接使用 `train / valid / test` 各自含 `images / labels` 的結構。核對 `data.yaml` 的類別順序與 `classes.txt`，補齊負樣本的空白標註檔。 [Roboflow 匯出文件](https://docs.roboflow.com/datasets/exporting-data)

## 檢查標註格式

640×400 的圖片中，框從 (160,100) 到 (480,300)。YOLO 每行為類別 ID、中心 x、中心 y、框寬、框高，後四欄依影像寬高正規化：

```text
0 0.5 0.5 0.5 0.5
```

例如 `images/train/clip1_001.jpg` 對應 `labels/train/clip1_001.txt`。完成後回到 [README](README.md) 執行 `prepare.py` 驗證。
