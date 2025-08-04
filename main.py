import cv2
import numpy as np
from detector import YOLODetector
from tracker import ObjectTracker

video = cv2.VideoCapture('test_video.mp4')
detector = YOLODetector()
tracker = ObjectTracker()

while True:
    ret, frame = video.read()
    if not ret:
        break

    detections = detector.detect(frame)
    dets = []

    for *box, conf, cls in detections.cpu().numpy():
        x1, y1, x2, y2 = map(int, box)
        dets.append([x1, y1, x2, y2, conf])

    tracked_objects = tracker.update(np.array(dets))

    for obj in tracked_objects:
        x1, y1, x2, y2, obj_id = map(int, obj)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255,0,0), 2)
        cv2.putText(frame, f'ID: {obj_id}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    cv2.imshow('Multi-Object Tracking', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()