"""Offline, opt-in comparison of two stationary noise subtraction rules."""
import numpy as np
from PyQt6.QtCore import Qt

from signal_lab import controlled_speech as speech, enhancement_panel, spectral_subtraction as ss
from ..data import audio
from .widgets import Figure, FigureCanvas, QtWidgets as q


class SubtractionDialog(q.QDialog):
    def __init__(self, session, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Spectral subtraction | 6.1")
        area = parent.screen().availableGeometry()
        self.resize(min(920, area.width()-45), min(700, area.height()-55))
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
        self.session = session
        layout = q.QVBoxLayout(self)
        header = q.QHBoxLayout()
        layout.addLayout(header)
        header.addWidget(q.QLabel("Spectral subtraction", objectName="title"))
        header.addStretch()
        self.source = q.QComboBox()
        self.source.setAccessibleName("Source")
        for vowel in "aeiou":
            self.source.addItem(f"Synthetic /{vowel}/", vowel)
        if session is not None:
            self.source.addItem("Session / noise first", None)
        header.addWidget(self.source)
        settings = q.QHBoxLayout()
        layout.addLayout(settings)
        self.noise, self.level, self.method = (q.QComboBox() for _ in range(3))
        self.synthetic_controls = []
        for name, control in (("Noise", self.noise), ("SNR", self.level), ("Rule", self.method)):
            control.setAccessibleName(name)
            label = q.QLabel(name)
            if control is not self.method:
                self.synthetic_controls.extend((label, control))
            settings.addWidget(label)
            settings.addWidget(control, 1)
        for kind in enhancement_panel.NOISES:
            self.noise.addItem(kind.title(), kind)
        for db in enhancement_panel.LEVELS:
            self.level.addItem(f"{db} dB", db)
        self.level.setCurrentIndex(1)
        for key in ss.ORDERS:
            self.method.addItem(key.title(), key)
        self.method.setCurrentIndex(1)
        self.info = q.QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(420, 260)
        layout.addWidget(self.canvas, 1)
        self.metrics = q.QLabel(objectName="metrics")
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        controls = q.QHBoxLayout()
        layout.addLayout(controls)
        self.clean = q.QPushButton("Play clean")
        self.original = q.QPushButton("Play mixture")
        self.output = q.QPushButton("Play filtered", objectName="listen")
        self.stop = q.QPushButton("Stop")
        self.stop.setEnabled(False)
        self.clean.clicked.connect(lambda: self.play(self.reference))
        self.original.clicked.connect(lambda: self.play(self.x))
        self.output.clicked.connect(lambda: self.play(self.y))
        self.stop.clicked.connect(self.stop_audio)
        for button in (self.clean, self.original, self.output, self.stop):
            controls.addWidget(button)
        controls.addStretch()
        close = q.QPushButton("Close")
        close.clicked.connect(self.accept)
        controls.addWidget(close)
        for control in (self.source, self.noise, self.level):
            control.currentIndexChanged.connect(self.load)
        self.method.currentIndexChanged.connect(self.draw)
        self.load()

    def load(self):
        self.stop_audio()
        self.x = self.y = self.reference = None
        self.results = {}
        vowel = self.source.currentData()
        for control in self.synthetic_controls:
            control.setVisible(vowel is not None)
        try:
            if vowel is None:
                samples, _ = self.session.snapshot()
                if len(samples) < 3520:
                    raise ValueError("Need 400 ms of noise only, then at least 40 ms of speech.")
                calibration, x = samples[:3200], samples[3200:19200].astype(float)
                note = "Use only if the first 400 ms contain noise alone. Showing up to 2 s after calibration."
            else:
                index, condition = next((i, c) for i, c in enumerate(speech.conditions())
                                        if c.vowel == vowel and c.length_ratio == 1.)
                pair = enhancement_panel.panel(index, condition)[self.noise.currentData(),
                                                                 self.level.currentData()]
                self.reference, calibration, x = pair.clean, pair.calibration, pair.mixture
                note = "Synthetic vowel with independent 400 ms noise calibration. Clean reference for scoring only."
            self.results = {key: ss.subtract(x, calibration, key) for key in ss.ORDERS}
        except (ValueError, ArithmeticError) as error:
            self.info.setText(str(error))
            self.figure.clear()
            self.canvas.draw()
            self.metrics.hide()
            for button in (self.original, self.output, self.clean, self.method):
                button.setEnabled(False)
            return
        self.x = x
        self.info.setText(note)
        self.clean.setEnabled(self.reference is not None)
        self.original.setEnabled(True)
        self.output.setEnabled(True)
        self.method.setEnabled(True)
        peaks = [np.max(abs(x)), *(np.max(abs(r.samples)) for r in self.results.values())]
        if self.reference is not None:
            peaks.append(np.max(abs(self.reference)))
        self.peak = max(.01, *peaks)
        self.gain = .95/max(.95, self.peak)
        self.draw()

    def draw(self):
        self.stop_audio()
        if not self.results:
            return
        result = self.results[self.method.currentData()]
        self.y = result.samples
        score = "No clean reference: SNR unknown"
        if self.reference is not None:
            before = np.sum((self.x-self.reference)**2)
            after = np.sum((self.y-self.reference)**2)
            score = f"SNR change {10*np.log10(before/after):+.2f} dB"
        self.metrics.setText(f"{score}    |    {len(self.x)/8:.1f} ms    |    Playback gain {self.gain:.3f}")
        self.metrics.show()
        self.figure.clear()
        top, middle, mask = self.figure.subplots(3, 1, sharex=True)
        for ax, wave, name, color in ((top, self.x, "Mixture", "#354ea4"),
                                      (middle, self.y, "Filtered", "#b7441d")):
            ax.plot(np.arange(len(wave))/8, wave, lw=.75, color=color)
            ax.set_ylim(-self.peak*1.05, self.peak*1.05)
            ax.set_ylabel(name, color=color, fontsize=9)
            ax.grid(color="#e0e3ee", lw=.6)
        half_bin = ss.FS/(2*ss.FRAME)
        mask.imshow(20*np.log10(result.gain.T), origin="lower", cmap="magma", aspect="auto",
                    interpolation="nearest", vmin=-20, vmax=0,
                    extent=(-5, len(result.gain)*10-5, -half_bin, 4000+half_bin))
        mask.set_ylim(0, 4000)
        mask.set_ylabel("Hz")
        mask.set_xlabel("Time (ms)    |    Gain: dark = -20 dB, light = 0 dB", fontsize=9)
        mask.set_xlim(0, len(self.x)/8)
        for ax in self.figure.axes:
            ax.spines[:].set_visible(False)
            ax.tick_params(labelsize=8)
        self.canvas.draw_idle()

    def play(self, samples):
        self.stop_audio()
        try:
            audio.play_audio(samples*self.gain, ss.FS, blocking=False)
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
