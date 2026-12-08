"""Notebook UI adapters. The training, dataset and vehicle code live in modules."""
import os
from pathlib import Path
import threading
import time
import uuid

import cv2
import ipywidgets as w
from IPython.display import FileLink, display
from tornado.ioloop import PeriodicCallback

from . import data, train
from .tensorrt import Classifier, convert
from .vehicle import KEYS, LEASE, open_vehicle

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
CAPTURE = DATA / "capture"


def upload_bytes(widget):
    value = widget.value
    if not value:
        raise ValueError("請先選檔案")
    if isinstance(value, dict):  # ipywidgets 7 on Nano
        return next(iter(value.values()))["content"]
    return value[0]["content"]  # ipywidgets 8


def preview(frame):
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("JPEG 編碼失敗")
    return jpg.tobytes()


def slider(label, value, low, high, step):
    return w.FloatSlider(description=label, value=value, min=low, max=high, step=step,
                         style={"description_width": "initial"}, continuous_update=False)


def button(label, callback, **kwargs):
    control = w.Button(description=label, **kwargs)
    control.on_click(callback)
    return control


def refresh_choices(dropdown, options):
    previous = dropdown.value
    dropdown.options = options
    if previous in [value for _, value in options]:
        dropdown.value = previous


def install_panel(previous, panel):
    if previous is not None and not previous.close():
        raise RuntimeError("上次工作仍在執行。請停止後再重跑。")
    display(panel.view)
    return panel


class DrivePanel:
    def __init__(self):
        from ipyevents import Event

        self.car, self.detector = None, None
        self.active_key = None
        self.key_until = 0
        self.last_frame = None
        self.status = w.Label(value="先開啟相機")
        self.image = w.Image(format="jpeg", width=320, height=240)
        self.camera = w.Dropdown(options=[("CSI", "csi"), ("USB", "opencv"), ("測試畫面", "dummy")],
                                 description="相機")
        self.power = slider("前進出力", .15, .03, .30, .01)
        self.trim = slider("左右輪配平", 0, -.5, .5, .01)
        self.threshold = slider("障礙門檻", .50, .05, .95, .01)
        self.turn = slider("轉向出力", .17, .03, .30, .01)
        self.direction = w.Dropdown(options=[("左轉", "left"), ("右轉", "right")], description="避障方向")
        self.open_button = button("開啟相機", self.open)
        self.stop_button = button("停止馬達", self.stop, button_style="danger")
        self.close_button = button("結束並釋放", self.close)
        self.keys, self.events = {}, []
        groups = []
        for keys in (("w", "a", "s", "d"), ("ArrowUp", "ArrowLeft", "ArrowDown", "ArrowRight")):
            group = []
            for key in keys:
                name = {"ArrowUp": "↑", "ArrowLeft": "←", "ArrowDown": "↓", "ArrowRight": "→"}.get(key, key.upper())
                control = w.Button(description=name, layout=w.Layout(width="58px"))
                event = Event(source=control, watched_events=["mousedown", "mouseup", "mouseleave"],
                              prevent_default_action=True)
                event.on_dom_event(lambda payload, k=key: self.mouse(k, payload))
                self.events.append(event)
                self.keys[key] = control
                group.append(control)
            groups.append(w.HBox(group))
        key_area = w.VBox([w.Label("游標放在方向鍵區操作鍵盤，或用滑鼠點一下短距離移動"), *groups])
        event = Event(source=key_area, watched_events=["keydown", "keyup", "mouseleave"],
                      prevent_default_action=True, ignore_modifier_key_events=True)
        event.on_dom_event(self.keyboard)
        self.events.append(event)
        for widget in (self.power, self.trim, self.threshold, self.turn, self.direction):
            widget.observe(self.update, names="value")
        self.timer = PeriodicCallback(self.refresh, 200)
        self.view = w.VBox([w.HBox([self.camera, self.open_button, self.stop_button, self.close_button]),
                            self.image, key_area, self.help_row(self.trim, "往左增大右輪相對出力，往右增大左輪相對出力"),
                            self.help_row(self.power, "手動和自主直行使用的馬達出力"), self.status])

    @staticmethod
    def help_row(control, text):
        return w.HBox([control, w.Label(text)])

    def open(self, _=None):
        if self.car is not None:
            return
        try:
            self.car = open_vehicle(self.camera.value)
            self.camera.disabled = self.open_button.disabled = True
            self.update()
            self.status.value = "已開啟相機"
            self.timer.start()
        except Exception as error:
            self.status.value = str(error)

    def update(self, _=None):
        if self.car is not None:
            self.car.update_controls(self.power.value, self.threshold.value, self.turn.value,
                                     self.trim.value, self.direction.value)

    def key(self, key):
        if self.car is not None:
            try:
                self.car.move(key)
            except Exception as error:
                self.status.value = str(error)
                self.car.stop()
                key = None
            if self.car.active:
                key = None
        else:
            key = None
        if self.active_key != key:
            if self.active_key:
                self.keys[self.active_key].button_style = ""
            if key:
                self.keys[key].button_style = "primary"
            self.active_key = key
        self.key_until = time.monotonic() + LEASE

    def keyboard(self, event):
        key = event.get("key", "")
        key = key.lower() if len(key) == 1 else key
        kind = event["type"]
        if kind == "keydown" and key in KEYS:
            self.key(key)
        elif kind == "mouseleave" or (kind == "keyup" and key == self.active_key):
            self.key(None)

    def mouse(self, key, event):
        if event["type"] == "mousedown" and event.get("button", 0) == 0:
            self.key(key)
        elif self.active_key == key:
            self.key(None)

    def refresh(self):
        if self.active_key and time.monotonic() > self.key_until:
            self.key(None)
        if self.car is None:
            return
        frame = self.car.preview
        if frame is not None and frame is not self.last_frame:
            self.last_frame = frame
            self.image.value = preview(frame)
        if self.car.error:
            self.status.value = self.car.error

    def stop(self, _=None):
        if self.car is not None:
            self.car.stop()
        self.key(None)
        self.status.value = "馬達已停止"

    def close(self, _=None):
        self.stop()
        if self.car is not None and not self.car.close():
            self.status.value = "等待推論結束，再按一次釋放"
            return False
        self.timer.stop()
        self.car = self.last_frame = None
        if self.detector is not None:
            self.detector.close()
            self.detector = None
        self.camera.disabled = self.open_button.disabled = False
        self.status.value = "資源已釋放"
        return True


class CapturePanel(DrivePanel):
    def __init__(self):
        from ipyevents import Event
        super().__init__()
        self.frozen = w.Image(format="jpeg", width=320, height=240)
        self.draft = self.point = None
        self.count = w.Label()
        self.capture_status = w.Label(value="先定格，再選填目標點與類別")
        self.download = w.Output()
        self.save_buttons = [button(label, lambda _, key=key: self.save(key), disabled=True)
                             for label, key in [("存可通行 free", "free"), ("存有障礙 blocked", "blocked")]]
        event = Event(source=self.frozen, watched_events=["click"])
        event.on_dom_event(self.mark)
        self.events.append(event)
        self.view.children += (w.HBox([button("定格拍照", self.snap), button("清除標點", self.clear),
                                       button("打包下載", self.download_zip)]),
                               self.frozen, w.HBox(self.save_buttons), self.count,
                               self.capture_status, self.download)
        self.update_count()

    def update_count(self):
        labels = [label for _, label in data.samples(CAPTURE)]
        self.count.value = "free {} 張｜blocked {} 張".format(labels.count(0), labels.count(1))

    def snap(self, _):
        self.stop()
        if self.car is None or self.car.preview is None or time.monotonic() - self.car.frame_at > .75:
            self.capture_status.value = "沒有最新的相機影像"
            return
        self.draft = self.car.preview.copy()
        self.clear()
        for control in self.save_buttons:
            control.disabled = False

    def clear(self, _=None):
        self.point = None
        if self.draft is not None:
            self.frozen.value = preview(self.draft)
            self.capture_status.value = "可點照片標目標，也可直接存類別"

    def mark(self, event):
        width, height = event.get("boundingRectWidth"), event.get("boundingRectHeight")
        if self.draft is None or not width or not height:
            return
        self.point = tuple(min(1, max(0, value)) for value in
                           (event["relativeX"] / width, event["relativeY"] / height))
        frame = self.draft.copy()
        y, x = frame.shape[:2]
        center = (round(self.point[0] * (x-1)), round(self.point[1] * (y-1)))
        cv2.circle(frame, center, 6, (0, 255, 0), -1)
        self.frozen.value = preview(frame)

    def save(self, label):
        if self.draft is None:
            return
        try:
            path = data.save_sample(CAPTURE, label, self.draft.shape, preview(self.draft), self.point)
            self.draft = self.point = None
            for control in self.save_buttons:
                control.disabled = True
            self.update_count()
            self.capture_status.value = "已儲存 " + path
        except Exception as error:
            self.capture_status.value = str(error)

    def download_zip(self, _):
        try:
            name = "project7-" + uuid.uuid4().hex[:8] + ".zip"
            path = data.pack(CAPTURE, DATA / name)
            with self.download:
                self.download.clear_output(wait=True)
                display(FileLink(os.path.relpath(str(path), str(Path.cwd())), result_html_prefix="下載："))
        except Exception as error:
            self.capture_status.value = str(error)


class InferencePanel(DrivePanel):
    def __init__(self):
        super().__init__()
        self.engine = w.Dropdown(description="引擎")
        self.update_engines()
        self.score = w.FloatProgress(description="障礙分數", min=0, max=1)
        # Play advances in the browser. The kernel never renews the lease by itself.
        self.heartbeat = w.Play(min=0, max=1000, interval=200, layout=w.Layout(display="none"))
        self.playing_trait = "playing" if self.heartbeat.has_trait("playing") else "_playing"
        repeat = "repeat" if self.heartbeat.has_trait("repeat") else "_repeat"
        self.heartbeat.set_trait(repeat, True)
        self.heartbeat.observe(self.renew, names="value")
        self.start_button = button("啟動自主避障", self.start, button_style="success")
        self.view.children += (w.HBox([self.engine, button("重掃引擎", self.update_engines),
                                       self.start_button]),
                               self.help_row(self.threshold, "達門檻時停止直行並依選定方向轉向"),
                               self.help_row(self.turn, "避障轉向的馬達出力"),
                               self.direction, self.score, self.heartbeat)

    def update_engines(self, _=None):
        refresh_choices(self.engine, [(str(p.relative_to(RUNS)), str(p))
                                      for p in sorted(RUNS.rglob("*.engine"))])

    def start(self, _):
        if self.car is None or self.car.active or not self.engine.value:
            self.status.value = "先開啟相機並選擇引擎"
            return
        try:
            if self.detector is not None:
                self.detector.close()
                self.detector = None
            self.detector = Classifier(self.engine.value)
            self.update()
            if self.car.start_auto(self.detector):
                self.heartbeat.set_trait(self.playing_trait, True)
                self.status.value = "自主避障中"
        except Exception as error:
            self.status.value = str(error)

    def renew(self, _):
        if self.car is not None:
            self.car.heartbeat()

    def refresh(self):
        super().refresh()
        if self.car is not None and self.car.score is not None:
            self.score.value = self.car.score
        if self.car is not None and self.car.active and not self.car.error:
            self.status.value = self.car.recovery_status or "自主避障中"
        if getattr(self.heartbeat, self.playing_trait) and (self.car is None or not self.car.active):
            self.heartbeat.set_trait(self.playing_trait, False)
            if self.car is not None and not self.car.error:
                self.status.value = "自主避障已停止"

    def stop(self, _=None):
        self.heartbeat.set_trait(self.playing_trait, False)
        super().stop()


class TrainingPanel:
    def __init__(self):
        from tornado.ioloop import IOLoop

        self.loop = IOLoop.current()
        self.running = False
        self.dataset = w.Dropdown(description="資料集")
        self.source = w.FileUpload(accept=".zip", multiple=False, description="選資料包")
        self.onnx_upload = w.FileUpload(accept=".onnx", multiple=False, description="選 ONNX")
        self.onnx = w.Dropdown(description="ONNX")
        self.arch = w.Dropdown(options=[
            ("MobileNetV2（輕量）", "mobilenet_v2"), ("ResNet-18（教材）", "resnet18")],
            description="模型")
        self.device = w.Dropdown(options=[("自動選擇", "auto"), ("CPU", "cpu"), ("CUDA", "cuda")],
                                 description="裝置")
        self.epochs = w.BoundedIntText(value=30, min=1, max=200, description="訓練輪數")
        self.batch = w.BoundedIntText(value=4, min=1, max=128, description="批次")
        self.rotate = w.Checkbox(description="隨機旋轉")
        self.blur = w.Checkbox(description="隨機動態模糊")
        self.pretrained = w.Checkbox(description="使用預訓練權重（首次需網路）")
        self.status = w.Label(value="選擇車上採集或匯入資料包")
        self.log = w.Output(layout=w.Layout(max_height="220px", overflow="auto"))
        self.links = w.Output()
        self.actions = [button("匯入資料包", self.import_zip), button("開始訓練", self.train_model,
                        button_style="success"), button("匯入外部 ONNX", self.import_onnx),
                        button("在 JetBot 轉 TRT", self.build_engine)]
        self.view = w.VBox([w.HBox([self.source, self.actions[0]]), self.dataset,
                            w.HBox([self.arch, self.device]),
                            w.HBox([self.epochs, self.batch]),
                            w.HBox([self.rotate, self.blur]), self.pretrained, self.actions[1],
                            w.HBox([self.onnx_upload, self.actions[2]]),
                            w.HBox([self.onnx, button("重新掃描", self.refresh), self.actions[3]]),
                            self.status, self.log, self.links])
        self.refresh()

    def refresh(self, _=None):
        candidates = [CAPTURE] + sorted(DATA.glob("dataset-*"))
        refresh_choices(self.dataset, [(p.name, str(p)) for p in candidates if data.samples(p)])
        refresh_choices(self.onnx, [(str(p.relative_to(RUNS)), str(p)) for p in sorted(RUNS.rglob("*.onnx"))])

    def import_zip(self, _):
        if not self.running:
            try:
                path = data.unpack(upload_bytes(self.source), DATA)
                self.refresh()
                self.dataset.value = str(path)
                self.status.value = "資料集已匯入"
            except Exception as error:
                self.status.value = str(error)

    def import_onnx(self, _):
        if not self.running:
            try:
                content = upload_bytes(self.onnx_upload)
                if len(content) > data.MAX_UPLOAD:
                    raise ValueError("ONNX 超過 256 MiB")
                folder = RUNS / ("uploaded-" + uuid.uuid4().hex[:8])
                folder.mkdir(parents=True)
                path = folder / "model.onnx"
                path.write_bytes(content)
                self.refresh()
                self.onnx.value = str(path)
                self.status.value = "ONNX 已匯入"
            except Exception as error:
                self.status.value = str(error)

    def run(self, fn, message):
        if self.running:
            return
        self.running = True
        for control in self.actions:
            control.disabled = True
        self.log.clear_output()
        self.links.clear_output()
        self.status.value = message

        def work():
            try:
                files = fn()
            except Exception as error:
                self.loop.add_callback(self.finish, str(error), ())
            else:
                self.loop.add_callback(self.finish, "完成", files)
        threading.Thread(target=work, daemon=True).start()

    def finish(self, message, files):
        self.running = False
        for control in self.actions:
            control.disabled = False
        self.status.value = message
        self.refresh()
        onnx_file = next((str(path) for path in files if path.suffix == ".onnx"), None)
        if onnx_file:
            self.onnx.value = onnx_file
        with self.links:
            for path in files:
                display(FileLink(os.path.relpath(str(path), str(Path.cwd()))))

    def train_model(self, _):
        if not self.dataset.value:
            self.status.value = "請採集或匯入資料"
            return
        output = RUNS / ("train-" + uuid.uuid4().hex[:8])
        argv = ["--dataset", self.dataset.value, "--output", str(output), "--arch", self.arch.value,
                "--device", self.device.value, "--epochs", str(self.epochs.value),
                "--batch", str(self.batch.value)]
        for widget, arg in ((self.rotate, "--rotate"), (self.blur, "--motion-blur"),
                            (self.pretrained, "--pretrained")):
            if widget.value:
                argv.append(arg)
        args = train.parser().parse_args(argv)

        def work():
            train.fit(args, lambda line: self.loop.add_callback(self.log.append_stdout, line + "\n"))
            return [output / name for name in ("best.pth", "best.onnx", "metrics.json")]
        self.run(work, "訓練中。請保留 Kernel")

    def build_engine(self, _):
        if not self.onnx.value:
            self.status.value = "選擇本機訓練或匯入的 ONNX"
            return
        source = Path(self.onnx.value)
        self.run(lambda: [convert(source, source.with_suffix(".engine"))], "JetBot 正在建置 TensorRT")

    def close(self):
        return not self.running
