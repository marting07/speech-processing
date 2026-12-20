"""Synthetic two-channel LMS demo. The user's mono session is not a reference."""
import numpy as np
from PyQt6.QtCore import Qt

from signal_lab import adaptive_panel as panel, controlled_speech as speech
from signal_lab.lms import LMS, STEP, TAPS
from ..data import audio
from .widgets import Figure, FigureCanvas, QtWidgets as q


class LMSDialog(q.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("LMS noise cancellation | 6.3")
        area = parent.screen().availableGeometry()
        self.resize(min(920, area.width()-45), min(690, area.height()-60))
        self.setStyleSheet("""
            QDialog {background: #f5f6fc;}
            QLabel {color: #172543;}
            QLabel#title {font-size: 19px; font-weight: bold;}
            QLabel#metrics {background: #16213d; color: white; padding: 9px; border-radius: 5px;}
            QPushButton {background: white; color: #172543; border: 1px solid #bec7df;
                         padding: 6px 10px; border-radius: 5px;}
            QPushButton:hover, QPushButton:focus {border-color: #354ea4;}
            QPushButton#listen {background: #354ea4; color: white;}
            QPushButton:disabled {color: #727991; background: #e5e8f0;}
        """)
        layout = q.QVBoxLayout(self)
        header = q.QHBoxLayout()
        layout.addLayout(header)
        header.addWidget(q.QLabel("LMS noise cancellation", objectName="title"))
        header.addStretch()
        header.addWidget(q.QLabel(f"{TAPS} taps   |   Step {STEP}   |   8 kHz"))
        settings = q.QHBoxLayout()
        layout.addLayout(settings)
        self.vowel, self.noise, self.level, self.arm = (q.QComboBox() for _ in range(4))
        for name, control, choices in (("Vowel", self.vowel, "aeiou"),
                                       ("Noise", self.noise, panel.NOISES),
                                       ("SNR", self.level, panel.LEVELS),
                                       ("Reference", self.arm, panel.ARMS)):
            control.setAccessibleName(name)
            for value in choices:
                label = f"{value} dB" if control is self.level else str(value).capitalize()
                control.addItem(label, value)
            settings.addWidget(q.QLabel(name))
            settings.addWidget(control)
        self.level.setCurrentIndex(1)
        self.info = q.QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(430, 280)
        layout.addWidget(self.canvas, 1)
        self.metrics = q.QLabel(objectName="metrics")
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        controls = q.QHBoxLayout()
        layout.addLayout(controls)
        self.clean = q.QPushButton("Play clean")
        self.mixture = q.QPushButton("Play mixture")
        self.output = q.QPushButton("Play LMS", objectName="listen")
        self.stop = q.QPushButton("Stop")
        self.stop.setEnabled(False)
        self.clean.clicked.connect(lambda: self.play(self.pair.clean))
        self.mixture.clicked.connect(lambda: self.play(self.pair.mixture))
        self.output.clicked.connect(lambda: self.play(self.result.samples))
        self.stop.clicked.connect(self.stop_audio)
        for button in (self.clean, self.mixture, self.output, self.stop):
            controls.addWidget(button)
        controls.addStretch()
        close = q.QPushButton("Close")
        close.clicked.connect(self.accept)
        controls.addWidget(close)
        self.vowel.currentIndexChanged.connect(self.load)
        self.noise.currentIndexChanged.connect(self.compare)
        self.level.currentIndexChanged.connect(self.compare)
        self.arm.currentIndexChanged.connect(self.draw)
        self.load()

    def load(self):
        self.stop_audio()
        index, condition = next((i, c) for i, c in enumerate(speech.conditions())
                                if c.vowel == self.vowel.currentData() and c.length_ratio == 1.)
        self.cases = panel.panel(index, condition)
        self.compare()

    def compare(self):
        self.stop_audio()
        self.pair = self.cases[self.noise.currentData(), self.level.currentData()]
        self.results = {arm: panel.responses(self.pair, arm, LMS) for arm in panel.ARMS}
        waves = [self.pair.clean, self.pair.mixture, *(r.samples for r in self.results.values())]
        self.peak = max(np.max(abs(x)) for x in waves)
        self.gain = .95/max(.95, self.peak)
        self.draw()

    def draw(self):
        self.stop_audio()
        arm = self.arm.currentData()
        self.result = self.results[arm]
        note = ("The reference drives the delayed interference." if arm == "synchronous"
                else "Negative control: the reference is unrelated to the interference.")
        self.info.setText(f"Synthetic channels only. {note}")
        clean, mixture = self.pair.clean, self.pair.mixture
        noise = mixture-clean
        improvement = panel.attenuation(noise, self.result.samples-clean)
        distortion = 100*np.sqrt(np.sum((self.result.voice-clean)**2)/np.sum(clean**2))
        reduction = panel.attenuation(noise, self.result.residual)
        self.metrics.setText(f"SNR change {improvement:+.2f} dB    |    Noise reduction {reduction:+.2f} dB"
                             f"    |    Voice error {distortion:.2f}%")
        self.figure.clear()
        top, middle, bottom = self.figure.subplots(3, 1, sharex=True)
        for ax, wave, name, color in ((top, mixture, "Mixture", "#354ea4"),
                                      (middle, self.result.samples, "LMS", "#b7441d")):
            ax.plot(np.arange(len(wave))/8, wave, lw=.7, color=color)
            ax.set_ylim(-self.peak*1.05, self.peak*1.05)
            ax.set_ylabel(name, color=color, fontsize=9)
        bottom.axhline(0, lw=.8, color="#53607a")
        for key, style, color in (("synchronous", "o-", "#354ea4"), ("independent", "s--", "#b7441d")):
            values = panel.curve(noise, self.results[key].residual)
            bottom.plot(np.arange(20, 320, 40), values, style, color=color, markersize=4,
                        lw=2 if key == arm else 1, label=key.capitalize())
        bottom.legend(loc="upper left", fontsize=8, ncol=2, frameon=False)
        bottom.margins(y=.32)
        bottom.set_ylabel("Reduction (dB)", fontsize=9)
        bottom.set_xlabel("Time (ms)   |   Noise reduction per 40 ms block", fontsize=9)
        bottom.set_xlim(0, 320)
        for ax in self.figure.axes:
            ax.spines[:].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.grid(color="#e0e3ee", lw=.6)
        self.canvas.draw_idle()

    def play(self, samples):
        self.stop_audio()
        try:
            audio.play_audio(samples*self.gain, speech.FS, blocking=False)
            self.stop.setEnabled(True)
        except Exception as error:
            q.QMessageBox.warning(self, "Playback", str(error))

    def stop_audio(self):
        if self.stop.isEnabled():
            self.stop.setEnabled(False)
            try:
                audio.stop_playback()
            except Exception as error:
                q.QMessageBox.warning(self, "Playback", str(error))

    def hideEvent(self, event):
        self.stop_audio()
        super().hideEvent(event)
