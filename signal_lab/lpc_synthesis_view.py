"""Standalone LPC comparison page; never edits recognition audio."""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6 import QtWidgets as q

import audio_io
from .lpc_synthesis import analyze, measure, quantize, reconstruct
from .sources import Audio, load_wav
from .vocal_tract import VOWELS, synthesize


def _db(value):
    if value is None:
        return "undefined"
    return "exact" if np.isinf(value) else f"{value:.2f} dB"


class SynthesisLab(q.QWidget):
    def __init__(self, recording):
        super().__init__()
        self.recording = recording
        self.playing = False
        layout = q.QHBoxLayout(self)
        scroll = q.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(262)
        controls = q.QWidget()
        scroll.setWidget(controls)
        layout.addWidget(scroll)
        side = q.QVBoxLayout(controls)
        side.setSpacing(4)

        def button(label, callback):
            item = q.QPushButton(label)
            item.clicked.connect(callback)
            side.addWidget(item)

        side.addWidget(q.QLabel("<b>01 &nbsp; Source</b>"))
        self.vowel = q.QComboBox()
        self.vowel.addItems(["Glide /a/ to /i/"] + [f"Vowel /{v}/" for v in VOWELS])
        side.addWidget(self.vowel)
        button("Generate", self.generate)
        button("Open PCM WAV...", self.open_wav)
        button("Use current recording", self.use_recording)
        side.addSpacing(10)
        side.addWidget(q.QLabel("<b>02 &nbsp; LPC analysis</b>"))
        form = q.QFormLayout()
        self.order = q.QSpinBox()
        self.order.setRange(1, 24)
        self.order.setValue(12)
        self.offset = q.QDoubleSpinBox()
        self.offset.setDecimals(3)
        self.offset.setSingleStep(.1)
        self.offset.setSuffix(" s")
        form.addRow("Order", self.order)
        form.addRow("Start", self.offset)
        self.duration = q.QSpinBox()
        self.duration.setRange(50, 2000)
        self.duration.setSingleStep(50)
        self.duration.setValue(2000)
        self.duration.setSuffix(" ms")
        form.addRow("Length", self.duration)
        side.addLayout(form)
        self.pre = q.QCheckBox("Pre-emphasis 0.97")
        self.pre.setChecked(True)
        side.addWidget(self.pre)
        self.q16 = q.QCheckBox("16-bit residual")
        side.addWidget(self.q16)
        side.addWidget(q.QLabel("30 ms window / 10 ms hop"))
        button("Apply settings", self.apply)
        side.addSpacing(10)
        side.addWidget(q.QLabel("<b>03 &nbsp; Listen</b>"))
        for i, label in enumerate(("Original", "Residual", "Reconstruction")):
            button(label, lambda checked=False, index=i: self.play(index))
        button("Stop", self.stop)
        self.level = q.QLabel()
        side.addWidget(self.level)
        side.addStretch()

        pane = q.QVBoxLayout()
        layout.addLayout(pane, 1)
        self.title = q.QLabel()
        self.title.setWordWrap(True)
        pane.addWidget(self.title)
        self.figure = Figure(facecolor="#f6f8fb")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(330, 315)
        pane.addWidget(self.canvas, 1)
        self.metrics = q.QLabel()
        self.metrics.setWordWrap(True)
        pane.addWidget(self.metrics)
        self.generate()

    def generate(self):
        i = self.vowel.currentIndex()
        vowel = tuple(VOWELS)[i-1] if i else "a"
        audio, _ = synthesize(VOWELS[vowel], None if i else VOWELS["i"])
        self.load(Audio(audio.samples, audio.fs, self.vowel.currentText()))

    def open_wav(self):
        path, _ = q.QFileDialog.getOpenFileName(self, "Import audio", "", "PCM WAV (*.wav *.WAV)")
        if path:
            try:
                self.load(load_wav(path))
            except (ValueError, OSError) as exc:
                q.QMessageBox.warning(self, "WAV import", str(exc))

    def use_recording(self):
        x, fs = self.recording()
        if not x.size:
            q.QMessageBox.information(self, "Recording", "Record speech in Speech Recognition first.")
            return
        self.load(Audio(x.copy(), fs, "Recording snapshot"))

    def load(self, source):
        self._compare(source, 0.)

    def apply(self):
        self._compare(self.source, self.offset.value())

    def _compare(self, source, offset):
        fs = source.fs
        start = round(offset*fs)
        x = source.samples[start:start+round(fs*self.duration.value()/1000)]
        order = self.order.value()
        alpha = .97 if self.pre.isChecked() else 0.
        try:
            packet = analyze(x, fs, order=order, emphasis=alpha)
            if self.q16.isChecked():
                packet = quantize(packet)
            y = reconstruct(packet)
            m = measure(x, packet, y)
        except (ValueError, ArithmeticError) as exc:
            q.QMessageBox.warning(self, "LPC analysis", str(exc))
            return

        self.stop()
        self.source = source
        self.offset.setMaximum(((len(source.samples)-1)*1000//fs)/1000)
        self.offset.setValue(offset)
        self.tracks = (x, packet.residual, y)
        peak = max(float(np.max(np.abs(t))) for t in self.tracks)
        self.gain = .95/max(.95, peak)
        self.level.setText(f"Shared playback gain: {self.gain:.3f}")
        self.title.setText(
            f"<b>{source.description}</b> &nbsp; {fs} Hz &nbsp; {len(x)} samples"
            f" &nbsp; LPC {order} &nbsp; pre-emphasis {alpha:g}"
            f" &nbsp; {'16-bit' if self.q16.isChecked() else 'Full precision'}")
        self.metrics.setText(
            f"<b>Prediction gain</b> {_db(m.prediction_db)} &nbsp; | &nbsp; "
            f"<b>Signal / error</b> {_db(m.reconstruction_db)} &nbsp; | &nbsp; "
            f"<b>Max |k|</b> {m.max_reflection:.6f}<br>"
            f"RMS error {m.rms_error:.2e} &nbsp; Peak {m.peak_error:.2e}"
            f" &nbsp; Boundary error {m.boundary_error:.2e}")
        self.figure.clear()
        axes = self.figure.subplots(4, 1, sharex=True)
        self.figure.subplots_adjust(left=.14, right=.96, top=.93, bottom=.14, hspace=.73)
        t = (start+np.arange(len(x)))/fs
        names = ("Original", "Residual", "Reconstruction", "Error  /  separate scale")
        colors = ("#175a89", "#ab481b", "#067366", "#734875")
        for i, (axis, values) in enumerate(zip(axes, (*self.tracks, y-x), strict=True)):
            axis.plot(t, values, color=colors[i], lw=.8, marker="." if len(x)<3 else None)
            axis.set_title(names[i], loc="left", color=colors[i], fontsize=9, weight="bold")
            limit = peak if i < 3 else m.peak_error
            axis.set_ylim(-1.1*(limit or 1), 1.1*(limit or 1))
            axis.set_yticks([-(limit or 1), 0, limit or 1],
                            labels=[f"{-(limit or 1):.1g}", "0", f"{limit or 1:.1g}"])
            axis.tick_params(labelsize=8, colors="#384d60")
            axis.grid(color="#dde6ed", lw=.6)
            axis.spines[:].set_visible(False)
        axes[-1].set_xlim(t[0], t[-1]+1/fs)
        axes[-1].set_xlabel("Time (s)", fontsize=9)
        self.canvas.draw_idle()

    def play(self, index):
        self.stop()
        try:
            audio_io.play_audio(self.tracks[index]*self.gain, self.source.fs, blocking=False)
            self.playing = True
        except Exception as exc:
            q.QMessageBox.warning(self, "Playback", str(exc))

    def stop(self):
        if self.playing:
            try:
                audio_io.stop_playback()
            except Exception as exc:
                self.level.setText("Could not stop playback")
                self.level.setToolTip(str(exc))
                return
            self.playing = False

    def hideEvent(self, event):
        self.stop()
        super().hideEvent(event)
