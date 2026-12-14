(function () {
  const pad = document.getElementById("p7-pad");
  const keys = Array.from(pad.querySelectorAll("button"));
  let current = null, pending = false;
  const value = id => Number(document.getElementById(id).value);
  async function send() {
    if (pending || !current || !window.p7ManualReady || document.getElementById("p6-capture").disabled) return;
    pending = true;
    try {
      const reply = await studio.control.command("move", {key: current, power: value("p7-power"), trim: value("p7-trim")});
      if (!reply.ok) stop();
    } catch (error) {
      stop();
    } finally {
      pending = false;
    }
  }
  function start(key) {
    if (!window.p7ManualReady || document.getElementById("p6-capture").disabled) return;
    current = key;
    keys.forEach(button => button.classList.toggle("primary", button.dataset.key === key));
    send();
  }
  function stop() {
    if (!current) return;
    current = null;
    keys.forEach(button => button.classList.remove("primary"));
    studio.control.command("stop", {});
  }
  keys.forEach(button => {
    button.onpointerdown = event => {
      if (event.button !== 0) return;
      button.setPointerCapture(event.pointerId);
      start(button.dataset.key);
    };
    button.onpointerup = button.onpointercancel = button.onlostpointercapture = stop;
  });
  window.addEventListener("keydown", event => {
    if (/^(INPUT|SELECT|TEXTAREA|BUTTON)$/.test(event.target.tagName) || event.target.isContentEditable ||
        event.altKey || event.ctrlKey || event.metaKey) return;
    const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    if (window.p7ManualReady && keys.some(button => button.dataset.key === key)) {
      event.preventDefault();
      if (!event.repeat) start(key);
    }
  });
  window.addEventListener("keyup", event => {
    if (current && event.key.toLowerCase() === current.toLowerCase()) stop();
  });
  window.addEventListener("blur", stop);
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  document.getElementById("p6-capture").addEventListener("click", stop, true);
  setInterval(() => { if (current && !window.p7ManualReady) stop(); else send(); }, 150);
})();
