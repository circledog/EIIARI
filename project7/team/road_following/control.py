"""離線可測的控制器。預設參數未經實車調校，不代表完賽速度。"""
import math

DEFAULT_CONTROL={'kp':.18,'ki':0.0,'kd':.008,'bias':0.0,'min_speed':.10,'max_speed':.20,
                 'turn_slowdown':.65,'angle_alpha':.35,'slew_per_second':.6,'max_dt':.5}

class SteeringController:
    def __init__(self,config=None):
        self.config=dict(DEFAULT_CONTROL)
        if config:self.config.update(config)
        self.reset()
    def reset(self):
        self.last_time=None;self.angle=0.;self.integral=0.;self.left=0.;self.right=0.
    def step(self,xy,now):
        c=self.config
        if len(xy)!=2 or not all(math.isfinite(float(v)) for v in xy):
            self.reset();return 0.,0.,'invalid_prediction'
        x,y=map(float,xy)
        if not (-1.25<=x<=1.25 and -1.25<=y<=1.25):
            self.reset();return 0.,0.,'out_of_range'
        dt=.05 if self.last_time is None else now-self.last_time
        if dt<=0 or dt>c['max_dt']:
            self.reset();return 0.,0.,'stale_frame'
        # 像素目標轉成相對車身方向，避免課堂 (.5-y)/2 在低處目標時變負。
        x=max(-1.,min(1.,x));v=(max(-1.,min(1.,y))+1.)/2.
        if v>=.98:
            self.reset();return 0.,0.,'target_too_close'
        raw_angle=math.atan2(x,max(.08,2*(.95-v)))
        filtered=self.angle+c['angle_alpha']*(raw_angle-self.angle)
        derivative=(filtered-self.angle)/dt
        self.integral=max(-.3,min(.3,self.integral+filtered*dt))
        steering=c['kp']*filtered+c['ki']*self.integral+c['kd']*derivative+c['bias']
        speed=max(c['min_speed'],c['max_speed']*(1-c['turn_slowdown']*min(1.,abs(filtered)/(math.pi/2))))
        target_left=max(0.,min(.4,speed+steering));target_right=max(0.,min(.4,speed-steering))
        limit=c['slew_per_second']*dt
        self.left+=max(-limit,min(limit,target_left-self.left))
        self.right+=max(-limit,min(limit,target_right-self.right))
        self.angle=filtered;self.last_time=now
        return self.left,self.right,'ok'
