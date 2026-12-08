"""Bounded turn recovery using fresh front-camera classifications."""
BLOCKED_SECONDS = 1.5
PAUSE_SECONDS = .2
TURN_SECONDS = .7
TURN_POWER = .12
MAX_ATTEMPTS = 2
CLEAR_FRAMES = 3

OPPOSITE = {"left": "right", "right": "left"}


class Recovery:
    def __init__(self):
        self.blocked_at = None
        self.attempt = 0
        self.direction = None
        self.pause_until = 0
        self.turn_until = 0
        self.clear_frames = 0
        self.status = ""
        self.failed = False

    def choose(self, now, blocked, preferred, power, turning):
        """Return a direction and power. No direction means hold still."""
        if not self.attempt:
            if not blocked:
                self.blocked_at = None
                return "forward", power
            if self.blocked_at is None:
                self.blocked_at = now
            if now - self.blocked_at < BLOCKED_SECONDS:
                return preferred, turning
            self.direction = preferred
            self._next_attempt(now)
            return None, 0

        if now < self.pause_until:
            return None, 0
        if not blocked:
            self.clear_frames += 1
            if self.clear_frames >= CLEAR_FRAMES:
                self.__init__()
                return "forward", power
            self.status = "確認前方可通行（{}/{}）".format(self.clear_frames, CLEAR_FRAMES)
            return None, 0

        self.clear_frames = 0
        if not self.turn_until:
            self.turn_until = now + TURN_SECONDS
        elif now >= self.turn_until:
            if self.attempt >= MAX_ATTEMPTS:
                self.failed = True
                self.status = "脫困失敗，請接手"
                return None, 0
            self._next_attempt(now)
            return None, 0
        side = "左" if self.direction == "left" else "右"
        self.status = "脫困 {}/{}：向{}轉".format(self.attempt, MAX_ATTEMPTS, side)
        return self.direction, min(turning, TURN_POWER)

    def _next_attempt(self, now):
        self.attempt += 1
        self.direction = OPPOSITE[self.direction]
        self.pause_until = now + PAUSE_SECONDS
        self.turn_until = 0
        self.status = "疑似卡困，先停車（脫困 {}/{}）".format(self.attempt, MAX_ATTEMPTS)
