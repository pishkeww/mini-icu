class signalquality:
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.hr_conf = 0.0
        self.resp_conf = 0.0

    def update_hr(self, snr):
        self.hr_conf = self.alpha * snr + (1 - self.alpha) * self.hr_conf
        return self.hr_conf

    def update_resp(self, snr):
        self.resp_conf = self.alpha * snr + (1 - self.alpha) * self.resp_conf
        return self.resp_conf