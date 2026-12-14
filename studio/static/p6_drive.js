(function () {
  const p7 = window.STUDIO_TASK.id === "p7_drive";
  const endpoint = p7 ? "/api/p7/model" : "/api/p6/model";
  const get = id => document.getElementById("p6-" + id);
  const confirm = get("drive-confirm"), status = get("drive-status");
  let state = {}, runner = null, other = null, model = {}, busy = false, issuing = false;
  let logId = null, logOffset = 0, logTail = "";
  const labels = {preview: "預覽", driving: "自主避障中", follow: "循線", stop: "停止標誌：暫停",
    rail: "平交道：暫停", pedestrian: "行人：減速", blocked: "道路封閉：已停車",
    "no lane": "缺少車道線：馬達已停", button: "馬達已停", watchdog: "推論逾時：已停車",
    camera_stalled: "相機沒有更新：已停車", loop_error: "推論失敗：已停車"};
  const anyEngine = value => value.engine || (p7 && value.team_objects);
  function update() {
    const running = runner && runner.status === "running";
    get("drive-go").disabled = issuing || !running || !state.preview_ready || !state.motors_ready ||
      state.driving || state.blocked || !confirm.checked;
    get("drive-stop").disabled = !running;
    get("drive-sign").textContent = running && state.preview_ready && state.sign ? "路牌：" + state.sign :
      p7 && typeof state.score === "number" ? "障礙分數：" + state.score.toFixed(2) : "";
    get("upload").disabled = busy || model.busy || !get("onnx").files.length;
    get("convert").disabled = busy || model.busy || !model.converter ||
      !model.source || !!(model.missing_modules && model.missing_modules.length);
    const start = document.getElementById("start");
    const converting = model.job && model.job.status === "running";
    if (start && (!anyEngine(model) || converting || (runner && !["stopped", "failed"].includes(runner.status)))) {
      start.disabled = true;
    }
  }
  async function modelStatus(showError) {
    try {
      const res = await api("GET", endpoint);
      if (res.status !== 200) throw Error(res.data.error);
      const wasReady = anyEngine(model);
      model = res.data;
      const start = document.getElementById("start");
      if (anyEngine(model) && !wasReady && !other && start && (!runner || ["stopped", "failed"].includes(runner.status))) {
        start.disabled = false;
      }
      const job = model.job;
      const states = {queued: "等待任務釋放裝置", running: "轉換中", done: "轉換完成",
        failed: "轉換失敗", cancelled: "轉換已取消", interrupted: "轉換中斷"};
      const details = [model.engine ? "已有引擎" : "尚無引擎"];
      if (p7) details.push(model.team_lane ? "五類與循線引擎已就緒" :
        model.team_objects ? "五類引擎已就緒" : "五類引擎尚未部署");
      if (!model.converter) details.push("容器內找不到 trtexec");
      if (model.missing_modules.length) details.push("容器內缺少 " + model.missing_modules.join("、"));
      if (job) details.push(states[job.status] || job.status);
      details.push(model.source ? "ONNX 已上傳" : "請先上傳 ONNX");
      get("model-status").textContent = details.join(" · ");
      if (job) {
        if (logId !== job.id) { logId = job.id; logOffset = 0; logTail = ""; }
        const log = await api("GET", "/api/jobs/" + job.id + "/log?offset=" + logOffset);
        if (log.status === 200) {
          logOffset = log.data.offset;
          logTail = (logTail + log.data.text).split("\n").slice(-8).join("\n");
          get("convert-log").textContent = logTail;
        }
      }
    } catch (err) {
      if (showError) get("model-status").textContent = err.message;
    }
    update();
  }
  window.onTaskState = (value, otherTask) => {
    other = otherTask;
    if (!value || !runner || value.started !== runner.started || value.status !== "running") {
      state = {};
      confirm.checked = false;
    }
    runner = value;
    update();
  };
  window.onTaskConnectionLost = () => { runner = null; state = {}; confirm.checked = false; update(); };
  window.onTelemetry = value => {
    if (state.driving && !value.driving) confirm.checked = false;
    state = value;
    status.textContent = value.blocked ? "道路封閉，確認跑道後再重新啟動任務。" :
      !value.motors_ready ? "實體馬達無法使用，目前只能預覽。" :
      !value.preview_ready ? "等待即時推論畫面…" :
      (labels[value.status] || value.status) + (p7 ? "" : " · " + (value.mode === "dual" ? "雙前視點" : "單前視點"));
    update();
  };
  async function drive(name) {
    issuing = true;
    update();
    const res = await studio.control.command(name, { confirmed: confirm.checked });
    if (!res.ok) status.textContent = res.error;
    else if (name === "drive") confirm.checked = false;
    issuing = false;
    update();
  }
  confirm.onchange = update;
  get("drive-go").onclick = () => drive("drive");
  get("drive-stop").onclick = () => drive("stop");
  get("onnx").onchange = update;
  async function modelAction(action) {
    busy = true;
    update();
    try {
      const res = await action();
      if (res.status !== 200) throw Error(res.data.error || "操作失敗");
      await modelStatus(true);
    } catch (err) {
      get("model-status").textContent = err.message;
    } finally {
      busy = false;
      update();
    }
  }
  get("upload").onclick = () => modelAction(async function () {
    const file = get("onnx").files[0];
    if (!file.name.toLowerCase().endsWith(".onnx") || !file.size || file.size > 32 * 1024 * 1024) {
      throw Error("選擇 32 MiB 以內的 ONNX 檔。");
    }
    const body = new FormData();
    body.append("model", file);
    const response = await fetch(endpoint, {method: "POST", body: body,
      headers: {"X-XSRFToken": cookie("_xsrf")}});
    const data = await response.json();
    if (response.ok) get("onnx").value = "";
    return {status: response.status, data: data};
  });
  get("convert").onclick = () => modelAction(() => api("POST", endpoint + "/convert", {}));
  update();
  modelStatus(true);
  setInterval(() => { if (!busy && model.busy) modelStatus(false); }, 1500);
})();
