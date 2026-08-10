import cv2
import numpy as np

class BlobFallDetector:
    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2()
        self.prev_y = None

    def process(self, frame):
        fg = self.bg.apply(frame)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

        coords = np.column_stack(np.where(fg > 0))
        if len(coords) < 500:
            return None

        y = np.mean(coords[:, 0])

        fall = False
        if self.prev_y is not None:
            if abs(y - self.prev_y) > 20:
                fall = True

        self.prev_y = y

        return "FALL" if fall else "NORMAL"