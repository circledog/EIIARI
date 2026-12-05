"""Road geometry and sign actions shared by Studio and the notebook."""

import cv2
import numpy as np

if __package__:
    from .utils.lane_mask import DEFAULT_PARAMS as TAPE_DEFAULTS, lane_mask
    from .utils.yolo_classes import SIGN_SIZE_THRESHOLD as SIGN_SIZE_THRESHOLD
else:
    from utils.lane_mask import DEFAULT_PARAMS as TAPE_DEFAULTS, lane_mask
    from utils.yolo_classes import SIGN_SIZE_THRESHOLD as SIGN_SIZE_THRESHOLD

WORK_WIDTH, WORK_HEIGHT = 640, 480
LOOKAHEAD_FRACTION = 0.8
CANNY_LOW, CANNY_HIGH = 30, 80
LANE_INPUT = 'gray'  # 'project4_tape' for bright tape on a darker floor
TAPE_PARAMS = dict(TAPE_DEFAULTS)
ROI_VERTICES = np.array([[(0, 479), (0, 150), (250, 80),
                          (390, 80), (639, 150), (639, 479)]], dtype=np.int32)

def apply_roi(img, vertices):
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(img, mask)

def get_average_lines(origin_road, lane_input=LANE_INPUT, tape_params=None,
                      canny_low=CANNY_LOW, canny_high=CANNY_HIGH):
    road = cv2.resize(origin_road, (WORK_WIDTH, WORK_HEIGHT))
    if lane_input == 'project4_tape':
        lane_image = lane_mask(road, **(TAPE_PARAMS if tape_params is None else tape_params))
    else:
        gray = cv2.cvtColor(road, cv2.COLOR_BGR2GRAY)
        lane_image = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(lane_image, canny_low, canny_high)
    edges = apply_roi(edges, ROI_VERTICES)
    segments = cv2.HoughLinesP(edges, 2, np.pi / 180, threshold=50,
                              minLineLength=40, maxLineGap=10)
    left, right = [], []
    if segments is not None:
        for x1, y1, x2, y2 in segments.reshape(-1, 4):
            dx, dy = float(x2 - x1), float(y2 - y1)
            if abs(dy) < 1 or abs(dy) < 0.5 * abs(dx):
                continue
            # Fit x as a function of y, including vertical lines.
            a, b = dx / dy, x1 - dx / dy * y1
            bottom_x = a * (WORK_HEIGHT - 1) + b
            length = np.hypot(dx, dy)
            if bottom_x < WORK_WIDTH / 2 and a <= 0:
                left.append((a, b, length))
            elif bottom_x >= WORK_WIDTH / 2 and a >= 0:
                right.append((a, b, length))
    averaged = []
    for group in (left, right):
        if not group:
            continue
        values = np.asarray(group)
        a, b = np.average(values[:, :2], axis=0, weights=values[:, 2])
        y1, y2 = WORK_HEIGHT - 1, int(WORK_HEIGHT * 0.5)
        averaged.append([a * y1 + b, y1, a * y2 + b, y2])
    return np.asarray(averaged, dtype=np.float32).reshape(-1, 4)

def lane_center(lines, fraction=LOOKAHEAD_FRACTION):
    if len(lines) != 2:
        return None
    target_y = WORK_HEIGHT * fraction
    positions = [x1 + (target_y - y1) * (x2 - x1) / (y2 - y1)
                 for x1, y1, x2, y2 in lines]
    if not 0 <= positions[0] < positions[1] < WORK_WIDTH:
        return None
    return float(np.mean(positions))

CONTROL_SETTINGS = {"formula": "teammate"}
SLOW_FACTOR = 0.70
STOP_SECONDS, RAIL_SECONDS = 2.0, 5.0
SIGN_COOLDOWN = 10.0

def lane_motor_values(lines, controller, now, far_fraction=None):
    center = lane_center(lines)
    if far_fraction is not None:
        far = lane_center(lines, far_fraction) if center is not None else None
        near_x = None if center is None else 2.0 * center / WORK_WIDTH - 1.0
        far_x = None if far is None else 2.0 * far / WORK_WIDTH - 1.0
        return controller.update_lane(near_x, far_x, now)
    if center is None:
        controller.reset()
        return 0.0, 0.0, 'no lane'
    x = 2.0 * center / WORK_WIDTH - 1.0
    y = 2.0 * LOOKAHEAD_FRACTION - 1.0
    return controller.update((x, y), now)

def reset_actions():
    return {'pause_until': 0.0, 'pause_label': '',
            'stop_ignore': 0.0, 'rail_ignore': 0.0, 'blocked': False}

def sign_size(box, frame_width):
    return float(max(box[2] - box[0], box[3] - box[1])) * 416.0 / frame_width


def nearest_sign(boxes, clss, frame_width, now, state, threshold=SIGN_SIZE_THRESHOLD):
    signs = []
    for box, cls in zip(boxes, clss):
        cls = int(cls)
        size = sign_size(box, frame_width)
        if size <= threshold:
            continue
        if cls == 0 and now < state['stop_ignore']:
            continue
        if cls == 1 and now < state['rail_ignore']:
            continue
        signs.append((size, cls))
    # A road closure takes priority over every other sign.
    if any(cls == 3 for _, cls in signs):
        return 3
    return max(signs)[1] if signs else None

def sign_status(boxes, classes, width, threshold, status):
    names = {0: '停車', 1: '平交道', 2: '行人', 3: '道路封閉'}
    actions = {'stop': 0, 'rail': 1, 'pedestrian': 2, 'blocked': 3}
    if status in actions:
        return names[actions[status]]
    if not len(classes):
        return '未偵測'
    eligible = {int(cls) for box, cls in zip(boxes, classes)
                if sign_size(box, width) > threshold}
    if eligible:
        return '、'.join(names[cls] for cls in sorted(eligible)) + '（冷卻中）'
    return '、'.join(names[cls] for cls in sorted(set(classes))) + '（未過尺寸門檻）'


def apply_signs(left, right, boxes, clss, frame_width, now, state, threshold=SIGN_SIZE_THRESHOLD):
    sign = nearest_sign(boxes, clss, frame_width, now, state, threshold)
    if state['blocked'] or sign == 3:
        state['blocked'] = True
        return 0.0, 0.0, 'blocked'
    if now < state['pause_until']:
        return 0.0, 0.0, state['pause_label']
    if sign in (0, 1):
        duration = STOP_SECONDS if sign == 0 else RAIL_SECONDS
        label = 'stop' if sign == 0 else 'rail'
        state['pause_until'] = now + duration
        state['pause_label'] = label
        state['stop_ignore' if sign == 0 else 'rail_ignore'] = now + SIGN_COOLDOWN
        return 0.0, 0.0, label
    if sign == 2:
        return left * SLOW_FACTOR, right * SLOW_FACTOR, 'pedestrian'
    return left, right, 'follow' if left or right else 'no lane'


def draw_lane(frame, lines, far_fraction=None):
    result = frame.copy()
    sx, sy = frame.shape[1] / float(WORK_WIDTH), frame.shape[0] / float(WORK_HEIGHT)
    for x1, y1, x2, y2 in lines:
        cv2.line(result, (int(x1 * sx), int(y1 * sy)),
                 (int(x2 * sx), int(y2 * sy)), (0, 255, 0), 2)
    mid_x = lane_center(lines)
    if mid_x is not None:
        point = (int(mid_x * sx), int(WORK_HEIGHT * LOOKAHEAD_FRACTION * sy))
        cv2.circle(result, point, 5, (255, 0, 0), -1)
    if mid_x is not None and far_fraction is not None:
        far_x = lane_center(lines, far_fraction)
        if far_x is not None:
            far_point = (int(far_x * sx), int(WORK_HEIGHT * far_fraction * sy))
            cv2.circle(result, far_point, 5, (0, 165, 255), -1)
    return result
