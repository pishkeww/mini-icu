from PyQt5.QtCore import QThread, pyqtSignal
import cv2
import logging
from fall import fallengine
from fusion import fusionengine
import config

log = logging.getLogger("guardian")

class processingthread(QThread):
    result_signal = pyqtSignal(object, object, object, object, object, object, object, object)

    def __init__(self, hr, resp, quality):
        super().__init__()
        self.hr = hr
        self.resp = resp
        self.quality = quality
        self.fall = fallengine()
        self.fusion = fusionengine()
        self.frame = None
        self.running = True

    def run(self):
        while self.running:
            if self.frame is None:
                self.msleep(10)
                continue

            frame = self.frame
            self.frame = None

            try:
                frame = cv2.resize(frame, (config.frame_width, config.frame_height))

                bpm, hr_snr, hr_vals = self.hr.process(frame)
                rpm, resp_snr, resp_vals = self.resp.process(frame)
                fall_state, fall_conf, skeleton = self.fall.process(frame)

                hr_conf = self.quality.update_hr(hr_snr)
                resp_conf = self.quality.update_resp(resp_snr)

                state = self.fusion.process(fall_state, fall_conf, bpm, rpm, hr_conf, resp_conf)
                log.info("fusion state=%s hr_conf=%.3f resp_conf=%.3f", state, hr_conf, resp_conf)

                self.result_signal.emit(frame, bpm, rpm, hr_vals, resp_vals, state, skeleton, fall_conf)
            except Exception as e:
                log.exception("processing loop failed: %s", e)

            self.msleep(30)

    def update_frame(self, frame):
        if self.frame is None:
            self.frame = frame

    def stop(self):
        self.running = False
        self.quit()