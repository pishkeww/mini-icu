import cv2
import numpy as np
import time
import logging
from collections import deque
from scipy.signal import butter, filtfilt, welch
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
    b, a = butter(3, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b, a, signal)

def chrom(r, g, b):
    rn = r / (np.mean(r) + 1e-6)
    gn = g / (np.mean(g) + 1e-6)
    bn = b / (np.mean(b) + 1e-6)
    x = 3 * rn - 2 * gn
    y = 1.5 * rn + gn - 1.5 * bn
    alpha = np.std(x) / (np.std(y) + 1e-6)
    return x - alpha * y

class heartratemonitor:
    def __init__(self, fps=config.fps):
        self.mp_face = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
        self.r_buf = deque(maxlen=300)
        self.g_buf = deque(maxlen=300)
        self.b_buf = deque(maxlen=300)
        self.timestamps = deque(maxlen=300)
        self.values = deque(maxlen=300)
        self.fps = fps
        self.idx = [10, 338, 297, 332]
        self.prev_centroid = None
        self.last_valid = None
        self.pending_candidate = None
        self.pending_count = 0
        self.snr = 0.0
        self.motion_hist = deque(maxlen=60)

    def motion_score(self, lms, w, h):
        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        centroid = np.array([np.mean(xs), np.mean(ys)])
        face_size = max(max(xs) - min(xs), max(ys) - min(ys)) + 1e-6
        score = 0.0
        if self.prev_centroid is not None:
            score = np.linalg.norm(centroid - self.prev_centroid) / face_size
        self.prev_centroid = centroid
        return score

    def effective_fps(self):
        if len(self.timestamps) >= 30:
            intervals = np.diff(np.array(self.timestamps))
            return 1.0 / (np.median(intervals) + 1e-6)
        return self.fps

    def process(self, frame):
        h, w = frame.shape[:2]
        bpm = None
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.mp_face.process(rgb)

            if res.multi_face_landmarks:
                lms = res.multi_face_landmarks[0].landmark
                motion = self.motion_score(lms, w, h)
                self.motion_hist.append(motion)
                if len(self.motion_hist) >= 20:
                    thresh = min(np.median(self.motion_hist) * config.hr_motion_mult, config.hr_motion_abs_max)
                else:
                    thresh = min(config.hr_motion_thresh, config.hr_motion_abs_max)

                pts = []
                for i in self.idx:
                    x = int(lms[i].x * w)
                    y = int(lms[i].y * h)
                    pts.append([x, y])
                pts = np.array(pts)
                x, y, w_box, h_box = cv2.boundingRect(pts)
                roi = frame[y:y+h_box, x:x+w_box]

                if roi.size != 0 and motion < thresh:
                    self.r_buf.append(np.mean(roi[:, :, 2]))
                    self.g_buf.append(np.mean(roi[:, :, 1]))
                    self.b_buf.append(np.mean(roi[:, :, 0]))
                    self.timestamps.append(time.time())

                    if len(self.r_buf) >= config.hr_buffer_min:
                        fs_est = self.effective_fps()
                        r = np.array(self.r_buf)
                        g = np.array(self.g_buf)
                        b = np.array(self.b_buf)
                        sig = chrom(r, g, b)
                        filtered = bandpass(sig, fs_est, config.hr_band_low, config.hr_band_high)

                        low_c, high_c = clamp_band(fs_est, config.hr_band_low, config.hr_band_high)
                        freqs, psd = welch(filtered, fs=fs_est, nperseg=len(filtered))
                        idx = np.where((freqs >= low_c) & (freqs <= high_c))

                        if len(idx[0]) > 0:
                            peak_idx = idx[0][np.argmax(psd[idx])]
                            peak_freq = freqs[peak_idx]
                            band_mask = (freqs >= peak_freq - 0.1) & (freqs <= peak_freq + 0.1)
                            signal_power = np.sum(psd[band_mask])
                            total_power = np.sum(psd[idx]) + 1e-9
                            self.snr = float(signal_power / total_power)

                            candidate = int(peak_freq * 60)

                            if candidate < config.hr_physio_min or candidate > config.hr_physio_max:
                                candidate = None

                            if candidate is not None:
                                if self.last_valid is None:
                                    self.last_valid = candidate
                                    self.pending_candidate = None
                                    self.pending_count = 0
                                else:
                                    delta = abs(candidate - self.last_valid)
                                    if delta <= config.hr_max_jump:
                                        if self.snr > config.hr_snr_min:
                                            self.last_valid = int(0.3 * candidate + 0.7 * self.last_valid)
                                        self.pending_candidate = None
                                        self.pending_count = 0
                                    else:
                                        if self.pending_candidate is not None and abs(candidate - self.pending_candidate) <= config.hr_max_jump:
                                            self.pending_count += 1
                                        else:
                                            self.pending_candidate = candidate
                                            self.pending_count = 1

                                        if self.pending_count >= config.hr_persistence_n and self.snr > config.hr_snr_min:
                                            self.last_valid = candidate
                                            self.pending_candidate = None
                                            self.pending_count = 0

                            bpm = self.last_valid
                            self.values.append(filtered[-1])
                            log.info("hr bpm=%s candidate=%s pending=%s/%s snr=%.3f fps_est=%.1f",
                                      bpm, candidate, self.pending_count, config.hr_persistence_n, self.snr, fs_est)
                else:
                    log.info("hr frame dropped, motion=%.3f", motion)
        except Exception as e:
            log.exception("heartrate processing failed: %s", e)

        return bpm, self.snr, list(self.values)