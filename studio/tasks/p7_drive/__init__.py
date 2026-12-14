"""Project 7 autonomous obstacle avoidance."""

TASK = {
    "id": "p7_drive", "title": "Project 7 自主避障",
    "description": "上傳 ONNX 轉換 TensorRT，預覽障礙分數並進行自主避障。",
    "status": "ready", "order": 18, "roles": ["car"], "devices": ["camera", "motors"],
    "params": [{"name": "mode", "type": "choice", "default": "binary", "label": "推論模式",
                "choices": [["binary", "二分類避障"], ["objects", "錐筒＋路牌"],
                            ["lane_objects", "循線＋錐筒＋路牌"]]}] + [
        {"name": name, "type": "float", "default": default, "min": low, "max": high,
         "step": .01, "label": label, "help": help_text, "inline_help": True, "live": True}
        for name, default, low, high, label, help_text in (
            ("power", .15, .03, .30, "前進出力", "自主直行時的馬達出力"),
            ("turn", .17, .03, .30, "轉向出力", "一般避障時的馬達出力"),
            ("threshold", .50, .05, .95, "障礙門檻", "障礙分數達門檻就轉向"),
        )
    ] + [{"name": "direction", "type": "choice", "default": "left", "label": "避障方向",
          "choices": [["left", "左轉"], ["right", "右轉"]], "live": True}],
    "runtime": "studio.tasks.p7_drive.runtime:Runtime",
}
