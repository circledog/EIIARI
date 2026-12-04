"""Notebook widgets for the same evaluation workflow as evaluate.py."""

import json
from pathlib import Path

if __package__:
    from .evaluate import build_parser, evaluate
else:
    from evaluate import build_parser, evaluate


def show_evaluation(default_dataset):
    import ipywidgets as w
    from IPython.display import display

    candidates = sorted(p for p in default_dataset.parent.iterdir()
                        if (p / 'images/test').is_dir() and (p / 'labels/test').is_dir())
    dataset = w.Combobox(value=str(default_dataset), options=[str(p) for p in candidates],
                         description='測試集', ensure_option=False)
    weights = w.Text(description='權重路徑')
    cfg = w.Text(description='Darknet cfg', disabled=True)
    model = w.Dropdown(options=[('YOLO11', 'v11'), ('YOLOv8', 'v8'), ('YOLOv4', 'v4')],
                       description='模型')
    device = w.Text(value='cpu', description='裝置')
    confidence = w.FloatSlider(value=.25, min=.01, max=1, step=.01, description='P/R 信心值')
    report = w.Text(description='JSON 路徑', placeholder='選填')
    check = w.Button(description='檢查標註')
    start = w.Button(description='開始評分', button_style='success')
    log = w.Output()

    def update_model(change):
        darknet = change['new'] == 'v4'
        cfg.disabled = not darknet
        device.disabled = darknet

    def run(button):
        command = ['--dataset', dataset.value, '--model', model.value,
                   '--device', 'cpu' if model.value == 'v4' else device.value,
                   '--conf', str(confidence.value)]
        if button is check:
            command.append('--check-only')
        else:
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

    model.observe(update_model, names='value')
    check.on_click(run)
    start.on_click(run)
    display(w.VBox([dataset, model, weights, cfg, device, confidence, report,
                    w.HBox([check, start]), log]))
