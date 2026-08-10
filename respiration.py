import cv2
import numpy as np
import time
import logging
from collections import deque
from scipy.signal import butter, filtfilt, detrend, welch
import mediapipe as mp
import config

log = logging.getLogger("guardian")

def clamp_band(fs, low, high):
    nyq = fs / 2.0
    high = min(high, nyq * 0.9)
    if high <= low:
        high = max(low + 0.05, nyq * 0.3)
    return low, high

def bandpass(signal, fs, low, high):
    low, high = clamp_band(fs, low, high)
    b, a = butter(2, [low / (fs / 2), high / (fs / 2)], btype='band')
    return filtfilt(b, a, signal)

class respirationmonitor:
    def __init__(self, fps=config.fps):
        self.buffer = deque(maxlen=150)
        self.timestamps = deque(maxlen=150)
        self.values = deque(maxlen=300)
        self.prev_gray = None
        self.prev_box = None
        self.prev_centroid = None
        self.fps = fps
        self.mp_pose = mp.solutions.pose.Pose(min_detection_confidence=0.5)
        self.last_valid = None
        self.pending_candidate = None
        self.pending_count = 0
        self.snr = 0.0
        self.motion_hist = deque(maxlen=60)

    def smooth_box(self, new_box):
        if self.prev_box is None:
            self.prev_box = new_box
            return new_box
        alpha = 0.7
        return [int(alpha * self.prev_box[i] + (1 - alpha) * new_box[i]) for i in range(4)]

    def motion_score(self, lms, w, h):
        hx = (lms[23].x + lms[24].x) / 2 * w
        hy = (lms[23].y + lms[24].y) / 2 * h
        centroid = np.array([hx, hy])
        score = 0.0
        if self.prev_centroid is not None:
            score = np.linalg.norm(centroid - self.prev_centroid) / (h + 1e-6)
        self.prev_centroid = centroid
        return score

    def effective_fps(self):
        if len(self.timestamps) >= 30:
            intervals = np.diff(np.array(self.timestamps))
            return 1.0 / (np.median(intervals) + 1e-6)
        return self.fps

    def process(self, frame):
        h, w = frame.shape[:2]
        rpm = 0
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            res = self.mp_pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if res.pose_landmarks:
                lms = res.pose_landmarks.landmark
                motion = self.motion_score(lms, w, h)
                self.motion_hist.append(motion)
                if len(self.motion_hist) >= 20:
                    thresh = min(np.median(self.motion_hist) * config.resp_motion_mult, config.resp_motion_abs_max)
                else:
                    thresh = min(config.resp_motion_thresh, config.resp_motion_abs_max)

                x1, x2 = int(lms[11].x * w), int(lms[12].x * w)
                y1, y2 = int(lms[11].y * h), int(lms[12].y * h)
                bx, by = min(x1, x2), min(y1, y2)
                bw, bh = abs(x2 - x1), int(h * 0.2)

                self.prev_box = self.smooth_box([bx, by, bw, bh])
                bx, by, bw, bh = self.prev_box
                roi = gray[max(0, by):by + bh, max(0, bx):bx + bw]

                if roi.size > 0:
                    roi = cv2.resize(roi, (64, 64))
                    if self.prev_gray is not None and self.prev_gray.shape == roi.shape and motion < thresh:
                        flow = cv2.calcOpticalFlowFarneback(self.prev_gray, roi, None, 0.5, 3, 10, 2, 5, 1.1, 0)
                        self.buffer.append(np.mean(flow[..., 1]))
                        self.timestamps.append(time.time())

                        if len(self.buffer) >= config.resp_buffer_min:
                            fs_est = self.effective_fps()
                            sig = detrend(np.array(self.buffer))
                            filtered = bandpass(sig, fs_est, config.resp_band_low, config.resp_band_high)
                            self.values = deque(filtered, maxlen=300)

                            low_c, high_c = clamp_band(fs_est, config.resp_band_low, config.resp_band_high)
                            freqs, psd = welch(filtered, fs=fs_est, nperseg=len(filtered))
                            idx = np.where((freqs >= low_c) & (freqs <= high_c))

                            if len(idx[0]) > 0:
                                peak_idx = idx[0][np.argmax(psd[idx])]
                                peak_freq = freqs[peak_idx]
                                band_mask = (freqs >= peak_freq - 0.05) & (freqs <= peak_freq + 0.05)
                                signal_power = np.sum(psd[band_mask])
                                total_power = np.sum(psd[idx]) + 1e-9
                                self.snr = float(signal_power / total_power)

                                candidate = int(peak_freq * 60)

                                if candidate < config.resp_physio_min or candidate > config.resp_physio_max:
                                    candidate = None

                                if candidate is not None:
                                    if self.last_valid is None:
                                        self.last_valid = candidate
                                        self.pending_candidate = None
                                        self.pending_count = 0
                                    else:
                                        delta = abs(candidate - self.last_valid)
                                        if delta <= config.resp_max_jump:
                                            if self.snr > config.resp_snr_min:
                                                self.last_valid = int(0.3 * candidate + 0.7 * self.last_valid)
                                            self.pending_candidate = None
                                            self.pending_count = 0
                                        else:
                                            if self.pending_candidate is not None and abs(candidate - self.pending_candidate) <= config.resp_max_jump:
                                                self.pending_count += 1
                                            else:
                                                self.pending_candidate = candidate
                                                self.pending_count = 1

                                            if self.pending_count >= config.resp_persistence_n and self.snr > config.resp_snr_min:
                                                self.last_valid = candidate
                                                self.pending_candidate = None
                                                self.pending_count = 0

                                rpm = self.last_valid
                                log.info("resp rpm=%s candidate=%s pending=%s/%s snr=%.3f fps_est=%.1f",
                                          rpm, candidate, self.pending_count, config.resp_persistence_n, self.snr, fs_est)
                    else:
                        log.info("resp frame dropped, motion=%.3f", motion)
                    self.prev_gray = roi.copy()
        except Exception as e:
            log.exception("respiration processing failed: %s", e)

        return rpm, self.snr, list(self.values)