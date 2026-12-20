"""Phase recovery on a synthetic vowel or an independent working-rate snapshot."""
import numpy as np
from PyQt6.QtCore import Qt

from signal_lab import cepstral, controlled_speech as speech, griffin_lim as gl
from ..data import audio
from .widgets import Figure, FigureCanvas, QtWidgets as q


class GriffinLimDialog(q.QDialog):
    def __init__(self, session, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Griffin-Lim phase recovery | 5.6")
        area = parent.screen().availableGeometry()
        self.resize(min(940, area.width()-50), min(680, area.height()-60))
        self.setStyleSheet("""
            QDialog {background: #f1f5f6;}
            QLabel {color: #193e49;}
            QLabel#title {font-size: 18px; font-weight: bold;}
            QLabel#metrics {background: #103542; color: #effcfa; padding: 9px; border-radius: 5px;}
            QPushButton {background: white; color: #193e49; border: 1px solid #bfced1;
                         padding: 6px 12px; border-radius: 5px;}
            QPushButton:hover, QPushButton:focus {border-color: #12665f;}
            QPushButton#listen {background: #12665f; color: white;}
            QPushButton:disabled, QPushButton#listen:disabled {color: #70838a; background: #e7edef;}
        """)
        self.session = session
        layout = q.QVBoxLayout(self)
        header = q.QHBoxLayout()
        layout.addLayout(header)
        header.addWidget(q.QLabel("Griffin-Lim", objectName="title"))
        header.addStretch()
        self.source = q.QComboBox()
        self.source.setAccessibleName("Analysis source")
        for vowel in "aeiou":
            self.source.addItem(f"Synthetic /{vowel}/", vowel)
        if session is not None:
            self.source.addItem(f"Session {session.revision} / whole recording", None)
            for i in range(len(session.segments)):
                self.source.addItem(f"Session {session.revision} / segment {i+1}", i)
        header.addWidget(self.source)
        self.method = q.QComboBox()
        self.method.setAccessibleName("Reconstruction to compare")
        for i in gl.STEPS:
            self.method.addItem(f"GL{i} / " + ("noise phase" if not i else f"iteration {i}"), i)
        self.method.setCurrentIndex(len(gl.STEPS)-1)
        for key, name in (("synthetic", "CEP1 / synthetic source"),
                          ("control", "Full cepstrum + phase"), ("lpc", "LPC 5.2 + residual")):
            self.method.addItem(name, key)
        header.addWidget(self.method)
        self.info = q.QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(465, 320)
        layout.addWidget(self.canvas, 1)
        self.metrics = q.QLabel(objectName="metrics")
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        controls = q.QHBoxLayout()
        layout.addLayout(controls)
        self.original = q.QPushButton("Play original")
        self.output = q.QPushButton("Play selection", objectName="listen")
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
        self.method.currentIndexChanged.connect(self.draw)
        self.load()

    def load(self):
        self.stop_audio()
        self.figure.clear()
        self.outputs = {}
        self.x = self.y = None
        self.metrics.hide()
        for widget in (self.original, self.output, self.method):
            widget.setEnabled(False)
        key = self.source.currentData()
        start = 0
        if isinstance(key, str):
            wave = speech.synthesize(speech.Condition(key, "frication", 1., 115, 1., 0), 550001)
            wave = .8 * wave / np.max(abs(wave))
        else:
            wave, _ = self.session.snapshot(key)
            if key is not None:
                start = self.session.segments[key][0]
        x = wave[:2*gl.FS].astype(float, copy=False)
        try:
            if len(x) < 320:
                raise ValueError("Choose at least 40 ms of audio.")
            target = gl.magnitude(x)
            recovery = gl.recover(target, len(x))
            reference = cepstral.compare(x)
        except (ValueError, ArithmeticError) as error:
            self.info.setText(str(error))
            self.canvas.draw()
            return
        self.x, self.start = x, start
        self.outputs = dict(recovery.snapshots, synthetic=reference.synthetic,
                            control=reference.control, lpc=reference.lpc)
        self.errors = recovery.errors
        self.scores = {k: self.errors[k] if isinstance(k, int)
                       else gl.relative_error(target, gl.magnitude(y))
                       for k, y in self.outputs.items()}
        self.gain = .95 / max(.95, np.max(abs(x)), *(np.max(abs(y)) for y in self.outputs.values()))
        note = "First 2 s only" if len(wave) > len(x) else "Full selection"
        self.info.setText(f"{note}   |   8 kHz   |   Hamming 30 / 10 ms   |   "
                          "Griffin-Lim uses magnitude only. Phase is estimated, not unique.")
        self.metrics.show()
        for widget in (self.original, self.output, self.method):
            widget.setEnabled(True)
        self.draw()

    def draw(self):
        self.stop_audio()
        if not self.outputs:
            return
        key = self.method.currentData()
        self.y = self.outputs[key]
        rms = np.sqrt(np.mean((self.x-self.y)**2))
        self.metrics.setText(f"Magnitude error: {100*self.scores[key]:.2f}%    |    "
                             f"RMS error: {rms:.3g}    |    Peak: {np.max(abs(self.y)):.3f}    |    "
                             f"Playback gain: {self.gain:.3f}")
        self.figure.clear()
        top, middle, curve = self.figure.subplots(3, 1, height_ratios=[1, 1, 1.55])
        times = (self.start + np.arange(len(self.x)))/gl.FS
        limit = 1.06*max(.01, np.max(abs(self.x)), np.max(abs(self.y)))
        for ax, values, name, color in ((top, self.x, "Original", "#245e89"),
                                         (middle, self.y, "Selection", "#087366")):
            ax.plot(times, values, color=color, lw=.8)
            ax.set(ylabel=name, xlim=(times[0], times[-1]), ylim=(-limit, limit))
        top.tick_params(labelbottom=False)
        middle.set_xlabel("Time (s)")
        curve.set(xlim=(-.5, 32.5), xlabel="Griffin-Lim iteration", ylabel="Magnitude error (%)")
        curve.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 32])
        curve.plot(100*self.errors, color="#087366", lw=2)
        curve.fill_between(np.arange(len(self.errors)), 0, 100*self.errors, color="#dff2ef")
        curve.scatter(gl.STEPS, 100*self.errors[list(gl.STEPS)], color="#087366", zorder=3)
        if isinstance(key, int):
            curve.scatter(key, 100*self.errors[key], color="#c7501e", s=65, zorder=4)
        else:
            curve.axhline(100*self.scores[key], color="#c7501e", ls="--")
            curve.set_xlabel("Griffin-Lim iteration   |   Dashed line: selected reference")
        curve.set_ylim(0, max(1., 110*max(self.errors.max(), self.scores[key])))
        for ax in self.figure.axes:
            ax.spines[:].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.grid(color="#dde6ed", lw=.6)
        self.canvas.draw_idle()

    def play(self, samples):
        self.stop_audio()
        try:
            audio.play_audio(self.gain*samples, gl.FS, blocking=False)
            self.stop.setEnabled(True)
        except Exception as error:
            q.QMessageBox.warning(self, "Playback", str(error))

    def stop_audio(self):
        if self.stop.isEnabled():
            try:
                audio.stop_playback()
            except Exception as error:
                q.QMessageBox.warning(self, "Playback", str(error))
            self.stop.setEnabled(False)

    def hideEvent(self, event):
        self.stop_audio()
        super().hideEvent(event)
