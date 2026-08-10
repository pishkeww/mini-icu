from collections import deque
import config

class fusionengine:
    def __init__(self):
        self.fall_conf_hist = deque(maxlen=config.fall_hist_len)
        self.hr_issue_hist = deque(maxlen=config.alert_hist_len)
        self.resp_issue_hist = deque(maxlen=config.alert_hist_len)
        self.hr_alert_active = False
        self.resp_alert_active = False
        self.state = "NORMAL"

    def hr_issue(self, bpm):
        if bpm is None or bpm <= 0:
            return False
        if self.hr_alert_active:
            return bpm < config.hr_low_exit or bpm > config.hr_high_exit
        return bpm < config.hr_low_enter or bpm > config.hr_high_enter

    def resp_issue(self, rpm):
        if rpm is None or rpm <= 0:
            return False
        if self.resp_alert_active:
            return rpm < config.resp_low_exit or rpm > config.resp_high_exit
        return rpm < config.resp_low_enter or rpm > config.resp_high_enter

    def process(self, fall_state, fall_conf, bpm, rpm, hr_conf, resp_conf):
        if fall_state == "NO_PATIENT":
            self.fall_conf_hist.clear()
            self.state = "NO PATIENT"
            return self.state

        if fall_state == "CALIBRATING":
            self.state = "CALIBRATING"
            return self.state

        self.fall_conf_hist.append(1 if fall_state == "FALL_DETECTED" else 0)
        fall_confirmed = sum(self.fall_conf_hist) > config.fall_confirm_frames

        if fall_confirmed:
            self.state = "FALL ALERT"
            return self.state

        hr_ok = hr_conf >= config.hr_conf_min
        resp_ok = resp_conf >= config.resp_conf_min

        hr_bad = hr_ok and self.hr_issue(bpm)
        resp_bad = resp_ok and self.resp_issue(rpm)

        self.hr_issue_hist.append(1 if hr_bad else 0)
        self.resp_issue_hist.append(1 if resp_bad else 0)

        self.hr_alert_active = sum(self.hr_issue_hist) > config.alert_persistence_frames
        self.resp_alert_active = sum(self.resp_issue_hist) > config.alert_persistence_frames

        if self.hr_alert_active and self.resp_alert_active:
            self.state = "CRITICAL ALERT"
        elif self.hr_alert_active:
            self.state = "HR ALERT"
        elif self.resp_alert_active:
            self.state = "RESP ALERT"
        elif not hr_ok and not resp_ok:
            self.state = "LOW SIGNAL"
        else:
            self.state = "NORMAL"

        return self.state