"""6.2: keep the 6.1 plots and playback controls, compare on one calibration."""
import numpy as np
from PyQt6.QtCore import QSignalBlocker

from signal_lab import controlled_speech as speech, enhancement_panel, spectral_subtraction as ss, wiener
from .subtraction_dialog import SubtractionDialog
from .widgets import QtWidgets as q


class WienerDialog(SubtractionDialog):
    def __init__(self, session, parent):
        super().__init__(session, parent)
        self.setWindowTitle("Wiener comparison | 6.2")
        self.findChild(q.QLabel, "title").setText("Wiener comparison")

    def _source(self):
        vowel = self.source.currentData()
        for control in self.synthetic_controls:
            control.setVisible(vowel is not None)
        if vowel is None:
            samples, _ = self.session.snapshot()
            if len(samples) < 3520:
                raise ValueError("Need 400 ms of noise only, then at least 40 ms of speech.")
            self.info.setText("First 400 ms must be noise only. Preview: up to 2 s after calibration.")
            return samples[3200:19200].astype(float), samples[:3200], None

        index, condition = next((i, c) for i, c in enumerate(speech.conditions())
                                if c.vowel == vowel and c.length_ratio == 1.)
        pair = enhancement_panel.panel(index, condition)[self.noise.currentData(),
                                                        self.level.currentData()]
        self.info.setText("Independent 400 ms calibration. Lower voice error means less distortion.")
        return pair.mixture, pair.calibration, pair.clean

    def load(self):
        # The frozen base dialog calls load once while constructing the controls.
        if self.method.findData("wiener") == -1:
            with QSignalBlocker(self.method):
                self.method.addItem("Wiener", "wiener")
                self.method.setCurrentIndex(self.method.count()-1)
        self.stop_audio()
        self.results = {}
        self.x = self.y = self.reference = None
        try:
            x, calibration, reference = self._source()
            results = {key: ss.subtract(x, calibration, key) for key in ss.ORDERS}
            results["wiener"] = wiener.enhance(x, calibration)
        except (ValueError, ArithmeticError) as error:
            self.info.setText(str(error))
            self.figure.clear()
            self.canvas.draw()
            self.metrics.hide()
            for button in (self.original, self.output, self.clean, self.method):
                button.setEnabled(False)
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
        super().draw()
        if self.results and self.reference is not None:
            gain = self.results[self.method.currentData()].gain
            voice = ss.apply_gain(self.reference, gain)
            error = np.sqrt(np.sum((voice-self.reference)**2)/np.sum(self.reference**2))
            self.metrics.setText(f"{self.metrics.text()}    |    Voice error {100*error:.2f}%")
