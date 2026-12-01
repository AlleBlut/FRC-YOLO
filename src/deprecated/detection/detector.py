from ultralytics import YOLO
import numpy as np

class RobotDetection:
    def __init__ (self, model_path: str, conf_thresh: float =0.01, imgsz: int = 1024, IOU: float = 0.2):
        #use self so these parameters can be used later on in other functions as
        self.model = YOLO(model_path) 
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self.iou= IOU
    
    def predict(self, frame: np.ndarray) -> list:
        #make prediction
        results = self.model(
            frame,
            conf= self.conf_thresh,
            imgsz= self.imgsz,
            iou= self.iou,
            verbose= False
        )[0]
        
        #initialize detections
        detections = [] 
        
        #check if there were any bounding boxes returned to avoid errors
        if results.boxes is not None and len(results.boxes)>0:
            #assign variables to bbox, conf and class
            xyxy = results.boxes.xyxy.cpu().numpy()
            conf = results.boxes.conf.cpu().numpy()
            cls = results.boxes.cls.cpu().numpy()
            
            for box, conf, cls in zip(xyxy, conf,cls):
                #append xyxy to seperate variables
                x1,y1,x2,y2 = map(int, box)
                
               
                #append a dictionary containing these info to detections list 
                detections.append({
                    "box": [x1,y1,x2,y2],
                    "confidence": float(conf),
                    "class": int(cls)
                })
                
            
            
        else:
            print("no bboxes found")
        return detections
        
        