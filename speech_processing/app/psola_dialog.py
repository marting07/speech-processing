"""Opt-in pitch and duration preview. All samples stay in memory."""
import numpy as np
from PyQt6.QtCore import Qt

from signal_lab import controlled_speech as speech, psola
from ..data import audio
from .widgets import Figure, FigureCanvas, QtWidgets as q


class PsolaDialog(q.QDialog):
    def __init__(self, session, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("PSOLA | Pitch and duration")
        area = parent.screen().availableGeometry()
        self.resize(min(920, area.width()-50), min(640, area.height()-60))
        self.setStyleSheet("""
            QDialog {background: #f5f6fc;}
            QLabel {color: #172543;}
            QLabel#title {font-size: 19px; font-weight: bold;}
            QLabel#metrics {background: #16213d; color: #f6f7ff;
                            padding: 10px; border-radius: 5px;}
            QPushButton {background: white; color: #172543; border: 1px solid #bec7df;
                         padding: 6px 12px; border-radius: 5px;}
            QPushButton:hover, QPushButton:focus {border-color: #354ea4;}
            QPushButton#listen {background: #354ea4; color: white;}
            QPushButton:disabled, QPushButton#listen:disabled {color: #727991; background: #e5e8f0;}
        """)
        self.session = session
        layout = q.QVBoxLayout(self)
        header = q.QHBoxLayout()
        layout.addLayout(header)
        header.addWidget(q.QLabel("TD-PSOLA", objectName="title"))
        header.addStretch()
        self.source = q.QComboBox()
        self.source.setAccessibleName("Preview source")
        for vowel in "aeiou":
            self.source.addItem(f"Synthetic /{vowel}/", vowel)
        if session is not None:
            self.source.addItem(f"Session {session.revision} / whole recording", None)
            for i in range(len(session.segments)):
                self.source.addItem(f"Session {session.revision} / segment {i+1}", i)
        header.addWidget(self.source)
        settings = q.QHBoxLayout()
        layout.addLayout(settings)
        self.pitch, self.duration = q.QDoubleSpinBox(), q.QDoubleSpinBox()
        for name, control in (("Pitch", self.pitch), ("Duration", self.duration)):
            control.setAccessibleName(name+" multiplier")
            control.setRange(.8, 1.25)
            control.setSingleStep(.05)
            control.setSuffix(" x")
            control.setValue(1.)
            control.setKeyboardTracking(False)
            settings.addWidget(q.QLabel(name))
            settings.addWidget(control)
            control.valueChanged.connect(self.render_preview)
        settings.addStretch()
        reset = q.QPushButton("Reset to 1.00")
        reset.clicked.connect(self.reset)
        settings.addWidget(reset)
        self.info = q.QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(420, 245)
        layout.addWidget(self.canvas, 1)
        self.metrics = q.QLabel(objectName="metrics")
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        controls = q.QHBoxLayout()
        layout.addLayout(controls)
        self.original = q.QPushButton("Play original")
        self.output = q.QPushButton("Play PSOLA", objectName="listen")
        self.stop = q.QPushButton("Stop")
        self.stop.setEnabled(False)
        self.original.clicked.connect(lambda: self.play(self.x))
        self.output.clicked.connect(lambda: self.play(self.y))
        self.stop.clicked.connect(self.stop_audio)
        for button in (self.original, self.output, self.stop):
            controls.addWidget(button)
        controls.addStretch()
        close = q.QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        controls.addWidget(close)
        self.source.currentIndexChanged.connect(self.load)
        self.load()

    def reset(self):
        self.pitch.blockSignals(True)
        self.pitch.setValue(1.)
        self.pitch.blockSignals(False)
        self.duration.blockSignals(True)
        self.duration.setValue(1.)
        self.duration.blockSignals(False)
        self.render_preview()

    def load(self):
        self.stop_audio()
        key = self.source.currentData()
        if isinstance(key, str):
            wave = speech.synthesize(speech.Condition(key, "frication", 1., 115, 1., 0), 550001)
            wave = .8*wave/np.max(abs(wave))
        else:
            wave, _ = self.session.snapshot(key)
        self.x = wave[:2*psola.FS].astype(float, copy=False)
        self.scope = "First 2 s only" if len(wave) > len(self.x) else "Full selection"
        self.render_preview()

    def render_preview(self):
        self.stop_audio()
        self.figure.clear()
        self.y = None
        try:
            r = psola.transform(self.x, pitch=self.pitch.value(), duration=self.duration.value())
        except (ValueError, ArithmeticError) as error:
            self.info.setText(str(error))
            self.metrics.hide()
            self.output.setEnabled(False)
            self.original.setEnabled(False)
            self.canvas.draw()
            return
        self.y = r.samples
        peak = np.max(abs(self.x))
        self.gain = .95/max(.95, peak, np.max(abs(self.y)))
        self.original.setEnabled(True)
        self.output.setEnabled(True)
        self.metrics.show()
        self.info.setText(f"{self.scope}   |   8 kHz   |   Vertical ticks show voiced marks."
                          "   Ratios: 0.80 to 1.25.")
        note = (f"{len(r.analysis)} input / {len(r.synthesis)} output marks" if len(r.synthesis)
                else "No voiced marks: pitch change inactive")
        self.metrics.setText(f"{len(self.x)/8:.1f} to {len(self.y)/8:.1f} ms    |    "
                             f"{note}    |    Playback gain {self.gain:.3f}")
        top, bottom = self.figure.subplots(2, 1, sharex=True, sharey=True)
        limit = max(.01, peak)
        for ax, name, wave, marks, color in (
                (top, "Original", self.x, r.analysis, "#354ea4"),
                (bottom, "PSOLA", self.y, r.synthesis, "#b7441d")):
            ax.set_title(name, loc="left", fontsize=10, weight="bold", color=color)
            ax.plot(np.arange(len(wave))/8, wave, lw=.85, color=color)
            ax.vlines(marks/8, 1.05*limit, 1.24*limit, color=color, lw=.8)
            ax.spines[:].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.grid(color="#e0e3ee", lw=.6)
        bottom.set_ylim(-1.07*limit, 1.3*limit)
        bottom.set_xlim(0, max(len(self.x), len(self.y))/8)
        bottom.set_xlabel("Time from selection start (ms)")
        self.canvas.draw_idle()

    def play(self, samples):
        self.stop_audio()
        try:
            audio.play_audio(self.gain*samples, psola.FS, blocking=False)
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
