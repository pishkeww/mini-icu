import cv2
import time
import logging
from PyQt5.QtCore import QThread, pyqtSignal
import config

log = logging.getLogger("guardian")

class videothread(QThread):
    frame_signal = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.running = True
        self.cap = None
        self.open_capture()

    def open_capture(self):
        self.cap = cv2.VideoCapture(config.camera_source)

    def run(self):
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                log.warning("camera not available, retrying")
                time.sleep(2)
                self.open_capture()
                continue

            ret, frame = self.cap.read()
            if not ret:
                log.warning("frame read failed, reopening capture")
                self.cap.release()
                self.cap = None
                continue

            self.frame_signal.emit(frame)
            self.msleep(30)

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.quit()