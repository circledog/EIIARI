"""JetBot camera and motor control with independent timeouts."""
import threading
import time

from project6.yolo11n.utils.drive_session import DriveSession

from .recovery import Recovery

KEYS = {"w": "forward", "a": "left", "s": "back", "d": "right",
        "ArrowUp": "forward", "ArrowLeft": "left", "ArrowDown": "back", "ArrowRight": "right"}
MOTION = {"forward": (1, 1), "back": (-1, -1), "left": (-1, 1), "right": (1, -1)}
LEASE = .65
MAX_FRAME_AGE = .75


def wheel_values(direction, power, trim):
    left, right = MOTION[direction]
    left *= 1 + max(0, trim)
    right *= 1 + max(0, -trim)
    scale = min(power, .40 / max(abs(left), abs(right)))
    return left * scale, right * scale


class Vehicle:
    def __init__(self, camera, robot, sample_interval=.03):
        self.camera, self.robot = camera, robot
        self.preview = None
        self.frame_at = 0
        self.score = None
        self.error = None
        self.detector = None
        self.recovery_status = ""
        self.turn_deadline = 0
        self.manual = None
        self.manual_until = self.auto_until = self.inference_until = 0
        self.controls = (.15, .50, .17, 0., "left")
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._session = DriveSession(robot, self._infer)
        self._interval = sample_interval
        self._watch = threading.Thread(target=self._watchdog, daemon=True)
        self._watch.start()

    def update_controls(self, power, threshold, turning, trim, direction):
        with self._lock:
            self.controls = power, threshold, turning, trim, direction

    def move(self, key):
        with self._lock:
            if self._closing.is_set() or not self._watch.is_alive() or self._session.active or not key:
                self.manual_until = 0
                self.manual = None
                if not self._session.active:
                    self.robot.stop()
                return
            self.manual = KEYS[key]
            now = time.monotonic()
            self.manual_until = now + LEASE
            if now - self.frame_at <= MAX_FRAME_AGE:
                power, _, _, trim, _ = self.controls
                self.robot.set_motors(*wheel_values(self.manual, power, trim))

    def start_auto(self, detector):
        with self._lock:
            if self._closing.is_set() or not self._watch.is_alive() or self._session.active:
                return False
            self.robot.stop()
            self.manual_until = 0
            self.score = None
            self.detector = detector
            self.recovery_status = ""
            self.turn_deadline = 0
            self.error = None
            now = time.monotonic()
            self.auto_until = now + 1.0
            self.inference_until = now + MAX_FRAME_AGE
            return self._session.start()

    def heartbeat(self):
        with self._lock:
            if self._session.active and not self._session.stopping:
                self.auto_until = time.monotonic() + 1.0

    @property
    def active(self):
        return self._session.active

    def stop(self):
        with self._lock:
            self.manual_until = 0
            self.manual = None
            self.auto_until = 0
            self._session.stop()

    def _watchdog(self):
        try:
            while not self._closing.wait(self._interval):
                with self._lock:
                    frame = self.camera.read()
                    now = time.monotonic()
                    if frame is not None and frame is not self.preview:
                        self.preview, self.frame_at = frame, now
                    if self._session.active:
                        if (not self._session.stopping
                                and (now > self.auto_until or now > self.inference_until
                                     or now - self.frame_at > MAX_FRAME_AGE)):
                            if now > self.auto_until:
                                self.error = "控制頁面連線逾時，馬達已停止"
                            elif now - self.frame_at > MAX_FRAME_AGE:
                                self.error = "相機影像逾時，馬達已停止"
                            else:
                                self.error = "推論逾時，馬達已停止"
                            self._session.stop()
                        elif self.turn_deadline and now >= self.turn_deadline:
                            self._session.set_motors(0, 0)
                            self.turn_deadline = 0
                    elif self.manual_until > now and now - self.frame_at <= MAX_FRAME_AGE:
                        power, _, _, trim, _ = self.controls
                        self.robot.set_motors(*wheel_values(self.manual, power, trim))
                    elif self.manual is not None:
                        self.manual = None
                        self.manual_until = 0
                        self.robot.stop()
        except Exception as error:
            self.error = str(error)
            self.stop()

    def _infer(self, session):
        previous = None
        recovery = Recovery()
        team = getattr(self.detector, "observe", None)
        try:
            while not session.stopping:
                with self._lock:
                    frame, taken = self.preview, self.frame_at
                if frame is None or frame is previous:
                    time.sleep(.01)
                    continue
                previous = frame
                observation = team(frame, taken) if team else self.detector.predict(frame)
                if not team:
                    if not 0 <= observation <= 1:
                        raise ValueError("Invalid blocked score")
                    self.score = observation
                with self._lock:
                    now = time.monotonic()
                    if now > self.inference_until or now - taken > MAX_FRAME_AGE:
                        self.error = self.error or "推論逾時，馬達已停止"
                        session.stop()
                        return
                    power, threshold, turning, trim, direction = self.controls
                    if team:
                        wheels, status, failed = self.detector.command(observation, now, power, threshold, turning)
                        self.turn_deadline = self.detector.turn_deadline
                    else:
                        direction, power = recovery.choose(now, observation >= threshold, direction, power, turning)
                        status, failed = recovery.status, recovery.failed
                        self.turn_deadline = recovery.turn_until if direction in ("left", "right") else 0
                        wheels = wheel_values(direction, power, trim) if direction else (0, 0)
                    self.recovery_status = status
                    if failed:
                        self.error = status
                        session.stop()
                        return
                    if session.set_motors(*wheels):
                        self.inference_until = now + MAX_FRAME_AGE
        except Exception as error:
            self.error = str(error)

    def close(self):
        self._closing.set()
        self.stop()
        self._watch.join(.75)
        if not self._session.wait(.75) or self._watch.is_alive():
            return False
        self.camera.stop()
        return True


def open_vehicle(source):
    # The Studio adapter loads Project 4's nonblocking, latest-frame camera sources.
    from studio.hardware import FakeRobot, open_robot
    from camera import open_camera

    if source == "dummy":
        class TestRobot(FakeRobot):
            def set_motors(self, left, right):
                self.left_motor.value = left
                self.right_motor.value = right
        robot = TestRobot()
    else:
        robot = open_robot(allow_fake=False)[0]
    camera = open_camera(source, width=320, height=240)
    return Vehicle(camera, robot)
