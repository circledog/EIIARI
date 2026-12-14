(function () {
  const p7 = window.STUDIO_TASK.id === "p7_capture";
  const photos = p7 ? "/api/p7/photos" : "/api/p6/photos";
  const get = id => document.getElementById("p6-" + id);
  const photo = get("photo"), marker = get("point"), status = get("status");
  let draft = null, point = null, busy = false, ready = false, connected = false;
  let runnerId = null, total = 0, packing = false;

  function update() {
    get("empty").classList.toggle("hidden", !!draft);
    get("photo-box").classList.toggle("hidden", !draft);
    marker.classList.toggle("hidden", !point);
    get("capture").disabled = busy || !ready || !connected || !!draft;
    get("save-point").disabled = busy || !connected || !draft || (!p7 && !point);
    get("save-plain").disabled = busy || !connected || !draft;
    get("clear").disabled = busy || !point;
    get("discard").disabled = busy || !draft;
    get("pack").disabled = packing || !total || !!draft || busy;
  }

  function clearDraft() {
    draft = point = null;
    photo.removeAttribute("src");
    update();
  }

  async function counts() {
    try {
      const reply = await api("GET", photos);
      if (reply.status !== 200) throw Error("無法讀取資料集");
      const c = reply.data.counts;
      total = p7 ? (c.free && c.blocked) : c.with_target + c.without_target;
      get("counts").textContent = p7 ? "可通行 " + c.free + " 張 · 有障礙 " + c.blocked + " 張" : "有標點 " + c.with_target + " 張 · 無標點 " + c.without_target + " 張";
    } catch (err) {
      total = 0;
      get("counts").textContent = err.message;
    }
    update();
  }

  async function command(name, args, handle) {
    busy = true;
    update();
    try {
      const reply = await studio.control.command(name, args);
      if (!reply.ok) throw Error(reply.error);
      handle(reply.result);
    } catch (err) {
      status.textContent = t(err.message);
    } finally {
      busy = false;
      update();
    }
  }

  window.onTaskState = function (runner) {
    connected = !!runner && runner.status === "running";
    if (runner && runner.started !== runnerId) {
      if (draft) status.textContent = "任務已重新啟動，請重新拍照。";
      clearDraft();
      runnerId = runner.started;
      ready = false;
    }
    if (!connected) ready = window.p7ManualReady = false;
    update();
  };
  window.onTaskConnectionLost = function () { connected = ready = window.p7ManualReady = false; update(); };
  window.onTelemetry = function (data) {
    if (!draft && data.camera_ready !== ready) {
      status.textContent = data.camera_ready ? "相機已就緒，可拍照。" : "相機沒有更新，請確認連線。";
    }
    ready = data.camera_ready;
    if (p7) window.p7ManualReady = ready && data.motors_ready && connected && !draft && !busy;
    if (!ready && data.camera_error && !draft) status.textContent = data.camera_error;
    update();
  };

  get("capture").onclick = () => command("capture", {}, result => {
    draft = result.id;
    photo.src = "data:image/jpeg;base64," + result.jpeg;
    status.textContent = p7 ? "可選填目標點，再選擇可通行或有障礙儲存。" : "點右側照片標註目標點，或直接存為無標點。";
  });
  photo.onclick = event => {
    if (busy || !draft) return;
    const rect = photo.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    point = [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height]
      .map(value => Math.max(0, Math.min(1, value)));
    marker.style.left = point[0] * 100 + "%";
    marker.style.top = point[1] * 100 + "%";
    update();
  };
  get("clear").onclick = () => { point = null; update(); };
  get("discard").onclick = () => {
    if (connected) studio.control.command("discard", { id: draft });
    clearDraft();
    status.textContent = "已捨棄照片。";
  };
  function save(target, label) {
    command("save", { id: draft, point: target, label }, result => {
      clearDraft();
      status.textContent = "已儲存 " + result.file;
      counts();
    });
  }
  get("save-point").onclick = () => save(point, "free");
  get("save-plain").onclick = () => save(p7 ? point : null, "blocked");
  get("pack").onclick = async function () {
    packing = true;
    update();
    try {
      const reply = await api("POST", photos + "/pack", {});
      if (reply.status !== 200) throw Error(reply.data.error || "打包失敗");
      const link = document.createElement("a");
      link.href = photos + "/pack/" + reply.data.id;
      link.click();
      status.textContent = "資料集已打包，開始下載。";
    } catch (err) {
      status.textContent = t(err.message);
    } finally {
      packing = false;
      update();
    }
  };
  counts();
})();
