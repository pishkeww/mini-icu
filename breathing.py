import cv2
import numpy as np
from collections import deque
from scipy.signal import butter, filtfilt

def bandpass(signal, fs, low=0.1, high=0.5):
    b, a = butter(3, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b, a, signal)

class RespirationMonitor:
    def __init__(self, fps=30):
        self.buffer = deque(maxlen=300)
        self.values = deque(maxlen=300)
        self.fps = fps

    def process(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        val = np.mean(gray)
        self.buffer.append(val)
        rpm = None

        if len(self.buffer) == self.buffer.maxlen:
            sig = np.array(self.buffer)
            sig = (sig - np.mean(sig)) / np.std(sig)
            filtered = bandpass(sig, self.fps)
            fft = np.fft.rfft(filtered)
            freqs = np.fft.rfftfreq(len(filtered), d=1/self.fps)
            idx = np.where((freqs >= 0.1) & (freqs <= 0.5))
            peak = freqs[idx][np.argmax(np.abs(fft[idx]))]
            rpm = int(peak * 60)
            self.values.append(filtered[-1])

        return rpm, list(self.values)