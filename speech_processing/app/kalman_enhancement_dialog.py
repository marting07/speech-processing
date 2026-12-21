"""6.6: single-channel comparison, separate from live energy tracking."""
import numpy as np
from PyQt6.QtCore import QSignalBlocker

from signal_lab import kalman_enhancement as kalman, spectral_subtraction as ss, wiener
from .widgets import QtWidgets as q
from .wiener_dialog import WienerDialog


class KalmanEnhancementDialog(WienerDialog):
    def __init__(self, session, parent):
        super().__init__(session, parent)
        self.setWindowTitle("Kalman enhancement | 6.6")
        self.findChild(q.QLabel, "title").setText("Kalman enhancement")

    def load(self):
        # The base constructor loads the initial example after wiring the controls.
        if self.method.findData("kalman") == -1:
            with QSignalBlocker(self.method):
                self.method.addItem("Wiener", "wiener")
                self.method.addItem("Kalman", "kalman")
                self.method.setCurrentIndex(self.method.findData("kalman"))
        self.stop_audio()
        self.results = {}
        self.x = self.y = self.reference = None
        try:
            x, calibration, reference = self._source()
            results = {name: ss.subtract(x, calibration, name) for name in ss.ORDERS}
            results["wiener"] = wiener.enhance(x, calibration)
            results["kalman"] = kalman.enhance(x, calibration)
        except (ValueError, ArithmeticError) as error:
            self.info.setText(str(error))
            self.figure.clear()
            self.canvas.draw()
            self.metrics.hide()
            for control in (self.original, self.output, self.clean, self.method):
                control.setEnabled(False)
            return
        self.x, self.reference, self.results = x, reference, results
        self.clean.setEnabled(reference is not None)
        for control in (self.original, self.output, self.method):
            control.setEnabled(True)
        waves = [x, *(r.samples for r in results.values())]
        if reference is not None:
            waves.append(reference)
        self.peak = max(.01, *(np.max(abs(w)) for w in waves))
        self.gain = .95/max(.95, self.peak)
        self.draw()

    def draw(self):
        if self.method.currentData() != "kalman":
            return super().draw()
        self.stop_audio()
        if not self.results:
            return
        result = self.results["kalman"]
        self.y = result.samples
        score = "No clean reference: SNR unknown"
        if self.reference is not None:
            s = self.reference
            before, after = np.sum((self.x-s)**2), np.sum((self.y-s)**2)
            voice = kalman.replay(s, result.gain)
            error = np.sqrt(np.sum((voice-s)**2)/np.sum(s**2))
            score = f"SNR change {10*np.log10(before/after):+.2f} dB    |    Voice error {100*error:.2f}%"
        self.metrics.setText(f"{score}    |    {len(self.x)/8:.1f} ms    |    Playback gain {self.gain:.3f}")
        self.metrics.show()
        self.figure.clear()
        top, middle, weights = self.figure.subplots(3, 1, sharex=True)
        for axis, wave, label, color in ((top, self.x, "Mixture", "#354ea4"),
                                         (middle, self.y, "Kalman", "#b7441d")):
            axis.plot(np.arange(len(wave))/8, wave, lw=.75, color=color)
            axis.set_ylim(-self.peak*1.05, self.peak*1.05)
            axis.set_ylabel(label, color=color, fontsize=9)
            axis.grid(color="#e0e3ee", lw=.6)
        half = ss.FS/(2*ss.FRAME)
        weights.imshow(result.gain.T, origin="lower", cmap="magma", aspect="auto",
                       interpolation="nearest", vmin=0, vmax=1,
                       extent=(-5, len(result.gain)*10-5, -half, 4000+half))
        weights.set_ylim(0, 4000)
        weights.set_ylabel("Hz")
        weights.set_xlabel("Time (ms)   |   K: dark = prediction (0), light = observation (1)", fontsize=9)
        weights.set_xlim(0, len(self.x)/8)
        for axis in self.figure.axes:
            axis.spines[:].set_visible(False)
            axis.tick_params(labelsize=8)
        self.canvas.draw_idle()
