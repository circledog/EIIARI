"""Image-space cone avoidance; outputs commands, never writes to motors.

All boxes use normalized xyxy coordinates. The future lane model supplies
nominal (left, right) wheel commands through step(), not a second motor writer.
"""
import math

CLASSES = ('stop', 'pedestrian', 'rail', 'blocked', 'cone')


class AvoidancePolicy(object):
    def __init__(self, speed=0.16, turn_speed=0.12, confidence=0.35,
                 corridor_left=0.38, corridor_right=0.62, near_bottom=0.49,
                 release_bottom=0.43, max_turn_seconds=2.0, clear_frames=3,
                 max_age=0.5):
        values = (speed, turn_speed, confidence, corridor_left, corridor_right,
                  near_bottom, release_bottom, max_turn_seconds, max_age)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Settings must be finite')
        if not (0 <= speed <= .4 and 0 <= turn_speed <= .4 and
                0 <= confidence <= 1 and 0 <= corridor_left < corridor_right <= 1 and
                0 <= release_bottom < near_bottom <= 1 and
                max_turn_seconds > 0 and max_age > 0 and clear_frames >= 1):
            raise ValueError('Invalid avoidance settings')
        self.speed, self.turn_speed, self.confidence = speed, turn_speed, confidence
        self.left, self.right = corridor_left, corridor_right
        self.near, self.release = near_bottom, release_bottom
        self.timeout, self.clear_frames, self.max_age = max_turn_seconds, clear_frames, max_age
        self.reset()

    def reset(self):
        self.turn = None
        self.started = None
        self.clear_count = 0
        self.last_frame = None
        self.fault = None

    def step(self, detections, captured_at, now, nominal=None, force_stop=False):
        """One call per fresh frame. Sign rules can later assert force_stop.

        Detection: {'class_id':4, 'confidence':.9, 'box':[x1,y1,x2,y2]}.
        Returns (left, right, state); obstacle observations override nominal.
        """
        if force_stop:
            return 0., 0., 'external_stop'
        if self.fault:
            return 0., 0., self.fault
        if not (math.isfinite(now) and math.isfinite(captured_at)) or not 0 <= now-captured_at <= self.max_age:
            self.fault = 'stale_frame'
            return 0., 0., self.fault
        if self.last_frame is not None and captured_at <= self.last_frame:
            return 0., 0., 'duplicate_frame'
        self.last_frame = captured_at
        cones = []
        try:
            for item in detections:
                x1,y1,x2,y2 = item['box']
                if not all(math.isfinite(v) for v in (x1,y1,x2,y2,item['confidence'])):
                    raise ValueError('nonfinite detection')
                if not 0 <= x1 < x2 <= 1 or not 0 <= y1 < y2 <= 1:
                    raise ValueError('invalid box')
                if item['class_id']==4 and item['confidence']>=self.confidence:
                    cones.append((x1,y1,x2,y2))
        except (ValueError,KeyError,TypeError):
            self.fault='invalid_detection'
            return 0.,0.,self.fault
        threshold=self.release if self.turn else self.near
        hazards=[b for b in cones if b[3]>=threshold and b[2]>self.left and b[0]<self.right]
        if self.turn:
            if now-self.started>=self.timeout:
                self.fault='turn_timeout'
                return 0.,0.,self.fault
            self.clear_count = 0 if hazards else self.clear_count+1
            if self.clear_count>=self.clear_frames:
                self.turn=None
        if hazards and self.turn is None:
            # Approximate occupied image area on each side; hold direction to
            # avoid oscillating when detections jitter between left and right.
            cost_left=sum(max(0,min(b[2],.5)-b[0])*b[3] for b in cones)
            cost_right=sum(max(0,b[2]-max(b[0],.5))*b[3] for b in cones)
            self.turn='left' if cost_left<=cost_right else 'right'
            self.started=now;self.clear_count=0
        if self.turn=='left':return 0.,self.turn_speed,'avoid_left'
        if self.turn=='right':return self.turn_speed,0.,'avoid_right'
        if nominal is None:nominal=(self.speed,self.speed)
        if len(nominal)!=2 or not all(math.isfinite(v) for v in nominal):
            return 0.,0.,'invalid_lane_command'
        return max(0,min(.4,nominal[0])),max(0,min(.4,nominal[1])),'free'
