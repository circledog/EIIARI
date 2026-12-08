# JetBot Studio 安裝與測試

## 安裝與啟動

### PC（訓練用、或沒有車時看介面）

```bash
cd EIIARI                      # repo 根目錄（有 studio/ 的那層）
python3 -m pip install tornado -r project4/requirements-pc.txt
python3 -m studio set-password # 第一次：設定登入密碼（至少 6 個字）
python3 -m studio --camera dummy   # 沒有相機時用假畫面；有 webcam 可用 --camera opencv
```

瀏覽器開 `http://<電腦 IP>:8890`。只想試 Project 6 採集時，依賴可縮為 `python3 -m pip install tornado numpy opencv-python-headless`。

### 車上（Jetson Nano，在 jetbot 的 Jupyter 容器裡跑）

車上的推論、jetbot、相機函式庫都在 Jupyter 的 docker 容器裡，所以 studio 也要在容器裡跑。Jupyter 已使用 Tornado。Project 6 的模型轉換與推論另外依賴容器內的 TensorRT 7.x／8.x、PyCUDA 與 `trtexec`。

```bash
# 在板子上（host）：第一次設定密碼（存在容器的 /workspace/.studio，重開機不會消失）
docker exec -it -e STUDIO_HOME=/workspace/.studio -w /workspace/EIIARI jetbot_jupyter python3 -m studio set-password

# 手動啟動（測試用）
docker exec -it -e STUDIO_HOME=/workspace/.studio -w /workspace/EIIARI jetbot_jupyter python3 -m studio --role car --camera csi

# 開機自動啟動（systemd）
sudo bash studio/deploy/install.sh
```

- 容器名稱、repo 路徑不同的話，改 `studio/deploy/studio.service` 開頭的 `CONTAINER`、`REPO`。
- jetbot 的容器通常用 `--network host`，所以 8890 可以直接從區網連。連不到的話，看容器啟動時有沒有對應的 port。
- **相機同時只能被一個程式使用**：開著 `live_demo.ipynb` 時，studio 的任務會打不開相機（任務頁會顯示原因）。反過來也一樣。

選項：`--port`、`--address`、`--role car|pc`（預設自動判斷：有 `/etc/nv_tegra_release` 就是車）、`--camera jetbot|csi|opencv|folder|dummy`、`--camera-folder`、`--debug`。

若容器看不到 `/etc/nv_tegra_release`，啟動時指定 `--role car`，才會開放車端轉換與行駛。

## 測試

在伺服器上可用 `curl --fail http://127.0.0.1:8890/healthz` 檢查 Studio 是否回應。此路徑免登入，僅回報 Web 行程狀態。相機、模型與車控請用下方冒煙測試確認。

在 `studio/tests/` 裡（PC，不需要硬體；任務行程用假畫面和假馬達，約 2 分鐘）：

```bash
cd studio/tests && python3 -m unittest discover -s .
```

CI 也會用 Node.js 22 與 jsdom 測試 10 個頁面，並驗證假相機任務可啟動和停止。從 repo 根目錄單獨執行這項測試：

```bash
npm ci --prefix studio/tests/browser
python3 -m unittest discover -s studio/tests -p test_pages_browser.py -v
```

### Project 6 冒煙測試

假相機測試涵蓋頁面和任務流程。CSI、TensorRT 引擎與馬達動作需在目標 Nano 驗證。

- 在 PC 用 `--role pc --camera dummy` 啟動。打開「Project 6 拍照採集」，確認右欄先顯示「空」。拍兩張，分別標點和直接儲存。下載 ZIP 並確認兩個資料夾各有一張。
- 在 Nano 的容器用 `--role car --camera csi` 啟動，確認 TensorRT、PyCUDA 和 `trtexec` 可用。上傳 Project 6 ONNX 並等待轉換，在架高車輪時測試推論、單／雙前視點切換、停止馬達與停止任務。

網頁使用步驟與截圖見 [操作教學](tutorial.md)。開發入口見 [HANDOFF](../HANDOFF.md)。
