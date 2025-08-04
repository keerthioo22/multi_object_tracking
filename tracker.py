from sort import Sort  # You can use a simple Kalman-based tracker from: https://github.com/abewley/sort

class ObjectTracker:
    def __init__(self):
        self.tracker = Sort()

    def update(self, detections):
        return self.tracker.update(detections)
