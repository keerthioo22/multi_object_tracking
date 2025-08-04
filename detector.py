import torch

class YOLODetector:
    def __init__(self, model_path='yolov5s.pt'):
        self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

    def detect(self, frame):
        results = self.model(frame)
        return results.xyxy[0]  # returns [x1, y1, x2, y2, conf, class]
