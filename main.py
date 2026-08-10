import sys
import cv2
import numpy as np
import logging
from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QHBoxLayout, QMainWindow
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt
import pyqtgraph as pg

from heartrate import heartratemonitor
from respiration import respirationmonitor
from signalquality import signalquality
from video_thread import videothread
from processing_thread import processingthread
import config


class icuapp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Guardian ICU AI - Clinical Monitor")
        self.setStyleSheet("background-color: #0A0A0A; color: #E0E0E0;")

        self.hr = heartratemonitor()
        self.resp = respirationmonitor()
        self.quality = signalquality()

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(20)

        left_column = QVBoxLayout()
        main_layout.addLayout(left_column, 3)

        self.video = QLabel()
        self.video.setFixedSize(800, 450)
        self.video.setStyleSheet("border: 2px solid #333; background-color: black; border-radius: 5px;")
        left_column.addWidget(self.video)

        self.skeleton_view = QLabel()
        self.skeleton_view.setFixedSize(800, 400)
        self.skeleton_view.setStyleSheet("background-color: #FFFFFF; border: 2px solid #444; border-radius: 5px;")
        left_column.addWidget(self.skeleton_view)

        self.conf_label = QLabel("FALL CONFIDENCE")
        self.conf_label.setStyleSheet("font-size: 12px; font-weight: bold; color: #777; margin-top: 5px;")
        left_column.addWidget(self.conf_label)

        self.conf_bar = QLabel()
        self.conf_bar.setFixedHeight(15)
        self.conf_bar.setFixedWidth(800)
        self.conf_bar.setStyleSheet("background-color: #222; border-radius: 7px;")
        left_column.addWidget(self.conf_bar)

        right_column = QVBoxLayout()
        main_layout.addLayout(right_column, 2)

        self.status_label = QLabel("SYSTEM INITIALIZING")
        self.status_label.setFixedHeight(120)
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("""
            background-color: #1A1A1A;
            padding: 20px;
            font-size: 24px;
            font-weight: bold;
            border-radius: 10px;
            border: 1px solid #333;
        """)
        right_column.addWidget(self.status_label)

        hr_container = QVBoxLayout()
        self.hr_label = QLabel("HEART RATE: -- BPM")
        self.hr_label.setStyleSheet("color: #00FF00; font-size: 22px; font-weight: bold; margin-top: 10px;")
        hr_container.addWidget(self.hr_label)
        self.hr_plot = self.setup_graph()
        hr_container.addWidget(self.hr_plot)
        right_column.addLayout(hr_container, 1)

        resp_container = QVBoxLayout()
        self.resp_label = QLabel("RESPIRATION: -- RPM")
        self.resp_label.setStyleSheet("color: #00BFFF; font-size: 22px; font-weight: bold; margin-top: 10px;")
        resp_container.addWidget(self.resp_label)
        self.resp_plot = self.setup_graph()
        resp_container.addWidget(self.resp_plot)
        right_column.addLayout(resp_container, 1)

        self.thread = videothread()
        self.proc = processingthread(self.hr, self.resp, self.quality)
        self.thread.frame_signal.connect(self.proc.update_frame)
        self.proc.result_signal.connect(self.update_ui)

        self.thread.start()
        self.proc.start()

    def setup_graph(self):
        plot = pg.PlotWidget()
        plot.setBackground('#0A0A0A')
        plot.setMouseEnabled(x=False, y=False)
        plot.hideAxis('bottom')
        plot.hideAxis('left')
        plot.enableAutoRange(axis='y', enable=True)
        return plot

    def update_ui(self, frame, bpm, rpm, hr_vals, resp_vals, state, skeleton, conf):
        if bpm:
            self.hr_label.setText(f"HEART RATE: {bpm} BPM")
            if bpm < config.hr_low_enter or bpm > config.hr_high_enter:
                self.hr_label.setStyleSheet("color: #FF4444; font-size: 22px; font-weight: bold;")
            else:
                self.hr_label.setStyleSheet("color: #00FF00; font-size: 22px; font-weight: bold;")

        if rpm:
            self.resp_label.setText(f"RESPIRATION: {rpm} RPM")
            if rpm < config.resp_low_enter or rpm > config.resp_high_enter:
                self.resp_label.setStyleSheet("color: #FF4444; font-size: 22px; font-weight: bold;")
            else:
                self.resp_label.setStyleSheet("color: #00BFFF; font-size: 22px; font-weight: bold;")

        if len(hr_vals) > 0:
            self.hr_plot.getPlotItem().clear()
            self.hr_plot.plot(hr_vals, pen=pg.mkPen('#00FF00', width=3))
        if len(resp_vals) > 0:
            self.resp_plot.getPlotItem().clear()
            self.resp_plot.plot(resp_vals, pen=pg.mkPen('#00BFFF', width=3))

        if state == "FALL ALERT":
            self.status_label.setText("CRITICAL \nFALL DETECTED")
            self.status_label.setStyleSheet(
                "background-color: #660000; color: #FF0000; padding: 20px; font-size: 26px; border: 4px solid red; border-radius: 10px;")
        elif state == "HR ALERT" or state == "RESP ALERT" or state == "CRITICAL ALERT":
            self.status_label.setText(f" {state} ")
            self.status_label.setStyleSheet(
                "background-color: #442200; color: #FFA500; padding: 20px; font-size: 26px; border: 4px solid #FFA500; border-radius: 10px;")
        elif state == "CALIBRATING":
            self.status_label.setText("STATUS\nCALIBRATING...")
            self.status_label.setStyleSheet(
                "color: #00BFFF; background-color: #1A1A1A; padding: 20px; border-top: 8px solid #00BFFF; border-radius: 10px;")
        elif state == "LOW SIGNAL":
            self.status_label.setText("STATUS\nLOW SIGNAL")
            self.status_label.setStyleSheet(
                "color: orange; background-color: #1A1A1A; padding: 20px; border-top: 8px solid orange; border-radius: 10px;")
        else:
            self.status_label.setText(f"STATUS\n{state}")
            self.status_label.setStyleSheet(
                "color: #00FF00; background-color: #1A1A1A; padding: 20px; border-top: 8px solid #00FF00; border-radius: 10px;")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888)
        self.video.setPixmap(QPixmap.fromImage(img).scaled(800, 450, Qt.KeepAspectRatio))

        canvas = np.ones((400, 800, 3), dtype=np.uint8) * 255
        bone_color = (0, 0, 255) if state == "FALL ALERT" else (50, 50, 50)
        for (nx, ny) in skeleton:
            sx, sy = int(nx * 800), int(ny * 400)
            cv2.circle(canvas, (sx, sy), 6, bone_color, -1)

        img2 = QImage(canvas.data, 800, 400, 2400, QImage.Format_RGB888)
        self.skeleton_view.setPixmap(QPixmap.fromImage(img2))

        bar_color = "red" if conf > 0.7 else "orange" if conf > 0.4 else "green"
        self.conf_bar.setStyleSheet(f"""
            background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                              stop:0 {bar_color}, stop:{conf} {bar_color},
                              stop:{conf + 0.01} #222, stop:1 #222);
            border-radius: 7px;
        """)

    def closeEvent(self, event):
        self.thread.stop()
        self.proc.stop()
        event.accept()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = QApplication(sys.argv)
    win = icuapp()
    win.showMaximized()
    sys.exit(app.exec_())