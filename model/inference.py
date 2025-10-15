from ultralytics import YOLO
from io import BytesIO
import cv2
import numpy as np

# Load pretrained YOLOv8 model
class CarCounter:
    def __init__(self, model_path: str, polygon: list):
        self.model = YOLO(model_path)
        self.conf = 0.5
        self.polygon = np.array(polygon)

    def predict(self, image: np.ndarray) -> int:

        x = self.preprocess(image)
        results = self.model.predict(image,  conf=self.conf,)

        count = self.postprocess(results)
        return count

    def preprocess(self, image):
        '''
        
        '''
        return image

    def postprocess(self, results) -> int:
        '''
        filter the boxes that are outside of 
        the polygon
        '''
        filtered_boxes = []
        for box in results[0].boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if cv2.pointPolygonTest(self.polygon, (cx, cy), False) >= 0:
                filtered_boxes.append(box)
        return len(filtered_boxes)
