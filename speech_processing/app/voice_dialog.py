"""Read-only comparison of three fixed profiles on one session interval."""
import numpy as np
from PyQt6.QtCore import Qt

from .widgets import Figure, FigureCanvas, QtWidgets as q
from ..data import audio
from ..voice import preview


class VoiceDialog(q.QDialog):
    def __init__(self, session, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Voice analysis")
        self.setObjectName("voice")
        self.setStyleSheet("""
            QDialog#voice { background: #f1f5f6; }
            QLabel { color: #193e49; }
            QLabel#summary { color: #12665f; font-weight: bold; }
            QPushButton { background: white; color: #193e49; border: 1px solid #bfced1;
                          padding: 6px 12px; border-radius: 5px; }
            QPushButton:hover, QPushButton:focus { border-color: #12665f; }
            QPushButton#output { background: #12665f; color: white; }
            QPushButton:disabled, QPushButton#output:disabled { color: #70838a; background: #e7edef; }
        """)
        area = parent.screen().availableGeometry()
        self.resize(min(880, area.width()-50), min(650, area.height()-60))
        self.session = session
        self.playing = False
        layout = q.QVBoxLayout(self)
        header = q.QHBoxLayout()
        layout.addLayout(header)
        header.addWidget(q.QLabel(f"Session {session.revision}  /  8 kHz", objectName="summary"))
        self.region = q.QComboBox()
        self.region.setAccessibleName("Voice analysis interval")
        self.region.addItem("Whole recording", None)
        for i, (a, b) in enumerate(session.segments):
            self.region.addItem(f"Segment {i+1}: {a/session.fs:.3f} - {b/session.fs:.3f} s", i)
        header.addWidget(self.region)
        header.addStretch()
        header.addWidget(q.QLabel("Fixed profiles  /  10 ms hop"))
        self.interval = q.QLabel()
        self.interval.setWordWrap(True)
        layout.addWidget(self.interval)
        self.figure = Figure(figsize=(7.6, 4.1), layout="constrained")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(500, 330)
        layout.addWidget(self.canvas, 1)
        self.info = q.QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        controls = q.QHBoxLayout()
        layout.addLayout(controls)
        self.original = q.QPushButton("Play original")
        self.output = q.QPushButton("Play vocoder", objectName="output")
        self.stop_button = q.QPushButton("Stop")
        self.original.clicked.connect(lambda: self.play(self.result.samples))
        self.output.clicked.connect(lambda: self.play(self.result.synthesis.output))
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        for button in (self.original, self.output, self.stop_button):
            controls.addWidget(button)
        controls.addStretch()
        close = q.QPushButton("Close")
        close.clicked.connect(self.accept)
        close.setDefault(True)
        controls.addWidget(close)
        self.region.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        self.stop()
        self.figure.clear()
        self.result = None
        self.info.clear()
        try:
            result = preview(self.session, self.region.currentData())
        except (ValueError, ArithmeticError) as error:
            self.interval.setText(str(error))
        else:
            self.result = result
            self.draw_result(result)
        self.original.setEnabled(self.result is not None)
        self.output.setEnabled(self.result is not None)
        self.canvas.draw()

    def draw_result(self, result):
        start, end = result.start/result.fs, result.end/result.fs
        note = "First 2 s only" if result.end < result.region_end else "Full selection"
        self.interval.setText(f"{note}: {start:.3f} - {end:.3f} s   |   "
                              "Pitch and formants: 30 ms   |   Vocoder pitch: 40 ms")
        x, y = result.samples, result.synthesis.output
        limit = max(np.max(abs(x)), np.max(abs(y)))
        self.gain = .95 / max(.95, limit)
        t = start + np.arange(len(x))/result.fs
        axes = self.figure.subplots(4, 1, sharex=True, height_ratios=[1, 1.2, 1.5, 1])
        for ax, wave, title, color in ((axes[0], x, "Original", "#245e89"),
                                       (axes[3], y, "LPC1 output", "#087366")):
            ax.plot(t, wave, lw=.7, color=color)
            ax.set_ylim(-1.05*max(limit, .01), 1.05*max(limit, .01))
            ax.set_ylabel(title)
        f0 = result.f0
        axes[1].plot(start + result.pitch.centers, f0, ".-", ms=3, color="#087366")
        axes[1].set(ylabel="F0 (Hz)", ylim=(60, 520))
        tracks = result.formants.smoothed
        for i, color in enumerate(("#245e89", "#a74520", "#087366")):
            axes[2].plot(start + result.formants.times, tracks[:, i], ".-", ms=3,
                         color=color, label=f"F{i+1}")
        axes[2].set(ylabel="Formants (Hz)", ylim=(0, 4000))
        axes[2].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False, fontsize=8)
        axes[-1].set(xlabel="Session time (s)", xlim=(start, end))
        for ax in axes:
            ax.spines[:].set_visible(False)
            ax.yaxis.label.set(fontsize=9, color="#193e49")
            ax.tick_params(labelsize=8)
            ax.grid(color="#dde6ed", lw=.6)
        voiced = np.isfinite(f0).sum()
        valid = np.isfinite(tracks).all(axis=1).sum()
        self.info.setText(f"F0: {voiced}/{len(f0)} frames   |   F1-F3: {valid}/{len(tracks)} triplets"
                          f"   |   LPC1: {len(result.packet):,} bytes"
                          f"\nGaps indicate missing estimates. Shared playback gain: {self.gain:.3f}")

    def play(self, samples):
        self.stop()
        try:
            audio.play_audio(samples * self.gain, self.result.fs, blocking=False)
        except Exception as error:
            q.QMessageBox.warning(self, "Playback", str(error))
        else:
            self.playing = True
            self.stop_button.setEnabled(True)

    def stop(self):
        if self.playing:
            try:
                audio.stop_playback()
            except Exception as error:
                q.QMessageBox.warning(self, "Playback", str(error))
            self.playing = False
            self.stop_button.setEnabled(False)

    def hideEvent(self, event):
        self.stop()
        super().hideEvent(event)
