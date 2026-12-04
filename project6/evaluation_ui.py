"""Notebook widgets for the same evaluation workflow as evaluate.py."""

import json
from pathlib import Path

if __package__:
    from .evaluate import build_parser, evaluate
else:
    from evaluate import build_parser, evaluate


def file_picker(w, initial_directory, description):
    directory = initial_directory.resolve()
    location = w.Label()
    folders = w.Dropdown(description='資料夾')
    enter = w.Button(description='進入')
    refresh = w.Button(description='重新整理')
    files = w.Dropdown(description=description, layout=w.Layout(width='100%'))
    suffix = ''

    def open_directory(path):
        nonlocal directory
        try:
            entries = sorted(path.iterdir(), key=lambda entry: entry.name.lower())
            folders.options = [('..（上一層）', path.parent)] + [
                (entry.name, entry) for entry in entries
                if entry.is_dir() and not entry.name.startswith('.')
            ]
            previous = files.value
            files.options = [('請選檔案', None)] + [
                (entry.name, str(entry)) for entry in entries
                if entry.is_file() and entry.suffix.lower() == suffix
            ]
            if previous in [value for _, value in files.options]:
                files.value = previous
            directory = path
            location.value = str(directory)
        except OSError as exc:
            location.value = str(exc)

    def filter_files(extension, path=None):
        nonlocal suffix
        suffix = extension
        open_directory(path if path is not None else directory)

    enter.on_click(lambda _: open_directory(folders.value))
    refresh.on_click(lambda _: open_directory(directory))
    widget = w.VBox([location, w.HBox([folders, enter, refresh]), files])
    return widget, files, filter_files


def available_devices():
    devices = [('CPU', 'cpu')]
    try:
        import torch

        if torch.cuda.is_available():
            devices.extend(('GPU {} · {}'.format(i, torch.cuda.get_device_name(i)), str(i))
                           for i in range(torch.cuda.device_count()))
    except (ImportError, OSError, RuntimeError):
        pass
    return devices


def show_evaluation(default_dataset):
    import ipywidgets as w
    from IPython.display import display

    candidates = sorted(p for p in default_dataset.parent.iterdir()
                        if (p / 'images/test').is_dir() and (p / 'labels/test').is_dir())
    dataset = w.Combobox(value=str(default_dataset), options=[str(p) for p in candidates],
                         description='測試集', ensure_option=False)
    project = default_dataset.parent
    runs = project / 'runs/project6'
    initial_directory = runs if runs.is_dir() else project
    weights_panel, weights, filter_weights = file_picker(w, initial_directory, '權重檔')
    cfg_panel, cfg, filter_cfg = file_picker(w, initial_directory, 'Darknet cfg')
    cfg_help = w.Label('YOLOv4 的 .cfg 定義網路結構，請選與 .weights 同次訓練產出的檔案。')
    darknet_fields = w.VBox([cfg_help, cfg_panel])
    model = w.Dropdown(options=[('YOLO11', 'v11'), ('YOLOv8', 'v8'), ('YOLOv4', 'v4')],
                       description='模型')
    devices = available_devices()
    preferred_device = devices[1][1] if len(devices) > 1 else 'cpu'
    device = w.Dropdown(description='裝置')
    confidence = w.FloatSlider(value=.25, min=.01, max=1, step=.01, description='P/R 信心值')
    report = w.Text(description='JSON 路徑', placeholder='選填')
    check = w.Button(description='檢查標註')
    start = w.Button(description='開始評分', button_style='success')
    log = w.Output()

    def update_model(change):
        darknet = change['new'] == 'v4'
        filter_weights('.weights' if darknet else '.pt')
        darknet_fields.layout.display = '' if darknet else 'none'
        device.options = [('CPU（YOLOv4 評分）', 'cpu')] if darknet else devices
        device.value = 'cpu' if darknet else preferred_device
        device.disabled = darknet

    def update_weights(change):
        if model.value != 'v4' or not change['new']:
            return
        directory = Path(change['new']).parent
        if directory.name == 'weights':
            directory = directory.parent
        filter_cfg('.cfg', directory)
        if (directory / 'yolov4.cfg').is_file():
            cfg.value = str(directory / 'yolov4.cfg')

    def run(button):
        command = ['--dataset', dataset.value, '--model', model.value,
                   '--device', 'cpu' if model.value == 'v4' else device.value,
                   '--conf', str(confidence.value)]
        if button is check:
            command.append('--check-only')
        else:
            if not weights.value or (model.value == 'v4' and not cfg.value):
                with log:
                    log.clear_output()
                    print('請選擇權重檔與模型所需的設定檔。')
                return
            command += ['--weights', weights.value]
            if model.value == 'v4' and cfg.value:
                command += ['--cfg', cfg.value]
            if report.value:
                command += ['--output', str(Path(report.value).expanduser())]
        start.disabled = check.disabled = True
        try:
            with log:
                log.clear_output()
                try:
                    result = evaluate(build_parser().parse_args(command))
                    print(json.dumps(result, indent=2, ensure_ascii=False))
                except Exception as exc:
                    print(type(exc).__name__ + ':', exc)
        finally:
            start.disabled = check.disabled = False

    filter_cfg('.cfg')
    update_model({'new': model.value})
    model.observe(update_model, names='value')
    weights.observe(update_weights, names='value')
    check.on_click(run)
    start.on_click(run)
    display(w.VBox([dataset, model, device, weights_panel, darknet_fields, confidence, report,
                    w.HBox([check, start]), log]))
