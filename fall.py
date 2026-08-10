import cv2
import numpy as np
import mediapipe as mp
import logging
from collections import deque

log = logging.getLogger("guardian")

class fallengine:
    def __init__(self):
        self.mp_pose = mp.solutions.pose.Pose(min_detection_confidence=0.7)
        self.shoulder_baseline_hist = deque(maxlen=200)
        self.area_hist = deque(maxlen=20)
        self.fall_hist = deque(maxlen=8)
        self.prev_hpt = None
        self.state = "NORMAL"

    def process(self, frame):
        h, w = frame.shape[:2]
        try:
            res = self.mp_pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if not res.pose_landmarks:
                return "NO_PATIENT", 0.0, []

            lms = res.pose_landmarks.landmark
            skeleton = [(lm.x, lm.y) for lm in lms]

            h_mid = np.array([(lms[23].x + lms[24].x) / 2, (lms[23].y + lms[24].y) / 2])
            shoulder_dist = np.linalg.norm(np.array([lms[11].x, lms[11].y]) - np.array([lms[12].x, lms[12].y]))

            vel = 0.0
            if self.prev_hpt is not None:
                vel = np.linalg.norm(h_mid - self.prev_hpt)
            self.prev_hpt = h_mid

            if vel < 0.005:
                if len(self.shoulder_baseline_hist) == 0 or shoulder_dist > 0.9 * np.median(self.shoulder_baseline_hist):
                    self.shoulder_baseline_hist.append(shoulder_dist)

            if len(self.shoulder_baseline_hist) < 15:
                return "CALIBRATING", 0.0, skeleton

            baseline = np.median(self.shoulder_baseline_hist)
            scale_ratio = shoulder_dist / (baseline + 1e-6)

            pts = np.array([[lm.x * w, lm.y * h] for lm in lms])
            area = cv2.contourArea(cv2.convexHull(pts.astype(np.int32)))
            self.area_hist.append(area)

            avg_area = np.mean(list(self.area_hist)[:-1]) if len(self.area_hist) > 5 else area
            area_drop = area < (0.65 * avg_area)

            depth_score = max(0.0, 1.0 - scale_ratio)
            vel_score = min(1.0, vel / 0.02)
            area_score = 1.0 if area_drop else 0.0

            confidence = 0.5 * depth_score + 0.3 * vel_score + 0.2 * area_score
            confidence = max(0.0, min(1.0, confidence))

            is_fall = (scale_ratio < 0.8) and area_drop and vel > 0.015
            self.fall_hist.append(1 if is_fall else 0)

            self.state = "FALL_DETECTED" if sum(self.fall_hist) > 3 else "NORMAL"

            return self.state, confidence, skeleton
        except Exception as e:
            log.exception("fall processing failed: %s", e)
            return "NO_PATIENT", 0.0, []