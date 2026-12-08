"""Road-sign classes and defaults shared by detection and control."""

CLASSES_LIST = ['stop', 'pedestrian', 'rail', 'blocked']
CONTROL_CLASS_MAP = (0, 2, 1, 3)
SIGN_SIZE_MODES = (("框最長邊", "longest"), ("純框寬", "width"))
RAIL_SIZE_THRESHOLD = 30.0
SIGN_SIZE_THRESHOLD = 50.0  # At a reference width of 416 px.

# Default, bounds, step, label, and description used by all live controls.
TRACK_SETTINGS = {
    "track_iou": (0.30, 0.05, 1.0, 0.01, "追蹤 IoU",
                  "同類框的最低重疊比例。調低較容易接回原路牌。"),
    "track_max_gap": (1.0, 0.1, 5.0, 0.1, "追蹤保留時間（秒）",
                      "漏檢後保留原 ID 的秒數。調高可容許較久的漏檢。"),
}


def get_cls_dict(category_num=4, class_map=None):
    """Match displayed labels to the IDs returned by the detector."""
    if category_num < 1:
        raise ValueError('category_num must be positive')
    names = CLASSES_LIST if category_num == 4 else [
        'CLS%d' % i for i in range(category_num)]
    mapping = list(range(category_num)) if class_map is None else list(class_map)
    if sorted(mapping) != list(range(category_num)):
        raise ValueError('class_map must be a permutation of class IDs')
    return {int(mapping[i]): name for i, name in enumerate(names)}
