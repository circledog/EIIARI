"""Project 6 road-sign detection and lane following."""

from project6.yolo11n.control import CONTROL_HELP, DEFAULTS
from project6.yolo11n.utils.yolo_classes import RAIL_SIZE_THRESHOLD, SIGN_SIZE_MODES, SIGN_SIZE_THRESHOLD, TRACK_SETTINGS
from project6.yolo11n.control_dual import DUAL_DEFAULTS

RANGES = {
    "max_speed": (0, .4, .01), "min_speed": (0, .4, .01),
    "kp": (0, 1, .01), "ki": (0, .5, .005), "kd": (0, .1, .001),
    "bias": (-.3, .3, .01), "turn_slowdown": (0, 1, .05),
    "angle_alpha": (.05, 1, .05), "slew_per_second": (0, 3, .1),
    "max_output": (0, .4, .01), "far_fraction": (.5, .75, .01),
    "heading_weight": (0, 2, .05), "filter_tau": (0, .5, .01),
}
DEFAULTS = dict(DEFAULTS, **DUAL_DEFAULTS)

TASK = {
    "id": "p6_drive", "title": "Project 6 road signs and lane following",
    "description": "Preview road signs and tune lane following with one or two lookahead points.",
    "status": "ready", "order": 16, "roles": ["car"], "devices": ["camera", "motors"],
    "params": [
        {"name": "mode", "type": "choice", "default": "single", "label": "Lookahead mode",
         "choices": [["single", "Single lookahead"], ["dual", "Dual lookahead"]], "live": True},
        {"name": "lane_input", "type": "choice", "default": "gray", "label": "Lane input",
         "choices": [["gray", "Grayscale"], ["project4_tape", "Bright tape"]], "live": True},
        {"name": "confidence", "type": "float", "default": .3, "min": .05, "max": 1,
         "step": .01, "label": "Sign confidence threshold", "live": True,
         "help": CONTROL_HELP["confidence"], "inline_help": True},
        {"name": "sign_size_threshold", "type": "float", "default": SIGN_SIZE_THRESHOLD,
         "min": 1, "max": 416, "step": 1, "label": "路牌尺寸門檻", "live": True,
         "help": CONTROL_HELP["sign_size_threshold"], "inline_help": True},
        {"name": "sign_size_mode", "type": "choice", "default": "longest", "label": "路牌尺寸算法",
         "choices": [[value, label] for label, value in SIGN_SIZE_MODES], "live": True},
        {"name": "rail_size_threshold", "type": "float", "default": RAIL_SIZE_THRESHOLD,
         "min": 1, "max": 416, "step": 1, "label": "平交道框寬門檻", "live": True,
         "help": CONTROL_HELP["rail_size_threshold"], "inline_help": True},
    ] + [
        {"name": name, "type": "float", "default": default, "min": low, "max": high,
         "step": step, "label": label, "help": help_text, "inline_help": True,
         "group": "路牌追蹤", "live": True}
        for name, (default, low, high, step, label, help_text) in TRACK_SETTINGS.items()
    ] + [
        {"name": name, "type": "float", "default": DEFAULTS[name], "min": lo, "max": hi,
         "step": step, "label": name, "group": "Control", "live": True,
         "help": CONTROL_HELP[name], "inline_help": True}
        for name, (lo, hi, step) in RANGES.items()
    ],
    "runtime": "studio.tasks.p6_drive.runtime:Runtime",
}
