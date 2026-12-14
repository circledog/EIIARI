"""Canonical five-class detections for both desktop and Jetson backends."""
from .policy import CLASSES

class Detector(object):
    def __init__(self, path, backend='trt', device=0):
        self.backend=backend
        if backend=='trt':
            from .trt_detector import TrtYOLO11
            self.model=TrtYOLO11(path,num_classes=5,class_map=None,device=device)
        elif backend=='torch':
            from ultralytics import YOLO
            self.model=YOLO(path);self.device=device
            if tuple(self.model.names[i] for i in range(len(self.model.names)))!=CLASSES:
                raise ValueError('Expected five-class model: '+str(CLASSES))
        else:raise ValueError('Unknown backend')

    def detect(self, frame, confidence=.35):
        if self.backend=='trt':
            boxes,scores,classes=self.model.detect(frame,confidence)
        else:
            result=self.model.predict(frame,imgsz=320,rect=False,conf=confidence,device=self.device,verbose=False)[0].boxes
            boxes=result.xyxy.cpu().numpy();scores=result.conf.cpu().numpy();classes=result.cls.cpu().numpy()
        h,w=frame.shape[:2]
        return [{'class_id':int(c),'confidence':float(s),
                 'box':[float(b[0])/w,float(b[1])/h,float(b[2])/w,float(b[3])/h]}
                for b,s,c in zip(boxes,scores,classes)]

    def close(self):
        if self.backend=='trt':self.model.close()
