"""Side-by-side glottal excitation and LPC output, with shared playback level."""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6 import QtWidgets as q

import audio_io
from .glottal import REFERENCE, SYNTHETIC, render
from .lpc_synthesis import analyze
from .sources import Audio, load_wav
from .vocal_tract import VOWELS, synthesize

NAMES = (REFERENCE, *SYNTHETIC)
COLORS = ("#1b507d", "#b64819", "#087665", "#764794")


def spin(low, high, value, suffix):
    field = q.QSpinBox()
    field.setRange(low, high)
    field.setValue(value)
    field.setSuffix(suffix)
    return field


class GlottalLab(q.QWidget):
    def __init__(self, recording):
        super().__init__()
        self.recording = recording
        self.playing = False
        layout = q.QHBoxLayout(self)
        sidebar = q.QScrollArea()
        sidebar.setWidgetResizable(True)
        sidebar.setFixedWidth(245)
        box = q.QWidget()
        sidebar.setWidget(box)
        layout.addWidget(sidebar)
        controls = q.QVBoxLayout(box)
        controls.setSpacing(4)

        def button(title, action):
            b = q.QPushButton(title)
            b.clicked.connect(action)
            controls.addWidget(b)

        controls.addWidget(q.QLabel("<b>01 &nbsp; Reference signal</b>"))
        self.vowel = q.QComboBox()
        self.vowel.addItems([f"Vowel /{v}/" for v in VOWELS])
        controls.addWidget(self.vowel)
        button("Generate at 120 Hz", self.generate)
        button("Open PCM WAV...", self.open_wav)
        button("Use current recording", self.use_recording)
        controls.addWidget(q.QLabel("First 2 seconds at most"))
        controls.addSpacing(8)
        controls.addWidget(q.QLabel("<b>02 &nbsp; Synthetic sources</b>"))
        form = q.QFormLayout()
        self.f0 = spin(70, 400, 120, " Hz")
        self.noise = spin(0, 100, 20, " %")
        form.addRow("Target F0", self.f0)
        form.addRow("Mixed noise", self.noise)
        controls.addLayout(form)
        button("Apply to fixed LPC", self.apply)
        controls.addSpacing(8)
        controls.addWidget(q.QLabel("<b>03 &nbsp; View only</b>"))
        zoom = q.QFormLayout()
        self.offset = spin(0, 0, 0, " ms")
        self.width = spin(10, 2000, 50, " ms")
        self.offset.setSingleStep(10)
        self.width.setSingleStep(10)
        zoom.addRow("Start", self.offset)
        zoom.addRow("Span", self.width)
        controls.addLayout(zoom)
        controls.addSpacing(8)
        controls.addWidget(q.QLabel("<b>04 &nbsp; Listen to full clip</b>"))
        self.selector = q.QComboBox()
        self.selector.addItems(NAMES)
        self.selector.setCurrentText("Rosenberg")
        controls.addWidget(self.selector)
        button("Play excitation", lambda: self.play(False))
        button("Play LPC output", lambda: self.play(True))
        button("Stop", self.stop)
        controls.addStretch()

        pane = q.QVBoxLayout()
        layout.addLayout(pane, 1)
        self.title = q.QLabel()
        self.title.setWordWrap(True)
        pane.addWidget(self.title)
        self.figure = Figure(facecolor="#f6f8fb")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(410, 325)
        pane.addWidget(self.canvas, 1)
        self.status = q.QLabel()
        self.status.setWordWrap(True)
        pane.addWidget(self.status)
        self.generate()
        self.offset.valueChanged.connect(self.draw)
        self.width.valueChanged.connect(self.draw)

    def generate(self):
        vowel = tuple(VOWELS)[self.vowel.currentIndex()]
        audio, _ = synthesize(VOWELS[vowel])
        self.load(Audio(audio.samples, audio.fs, f"/{vowel}/ at 120 Hz"))

    def open_wav(self):
        path, _ = q.QFileDialog.getOpenFileName(self, "Import audio", "", "PCM WAV (*.wav *.WAV)")
        if path:
            try:
                self.load(load_wav(path))
            except (ValueError, OSError) as exc:
                q.QMessageBox.warning(self, "WAV import", str(exc))

    def use_recording(self):
        x, fs = self.recording()
        self.load(Audio(x.copy(), fs, "Recording snapshot"))

    def load(self, audio):
        if len(audio.samples) < round(.04*audio.fs):
            q.QMessageBox.information(self, "Glottal sources", "Provide at least 40 ms of audio.")
            return
        try:
            x = audio.samples[:2*audio.fs]
            self._update(analyze(x, audio.fs), audio.fs, audio.description, reset=True)
        except (ValueError, ArithmeticError) as exc:
            q.QMessageBox.warning(self, "LPC analysis", str(exc))

    def apply(self):
        try:
            self._update(self.packet, self.fs, self.description, reset=False)
        except (ValueError, ArithmeticError) as exc:
            q.QMessageBox.warning(self, "Glottal synthesis", str(exc))

    def _update(self, packet, fs, description, *, reset):
        self.stop()
        f0, noise = self.f0.value(), self.noise.value()
        clips = render(packet, fs, f0, noise=noise/100)
        self.packet, self.fs, self.description = packet, fs, description
        self.clips = clips
        n = len(packet.residual)
        if reset:
            self.offset.setValue(0)
            self.offset.setMaximum(max(0, int(n*1000/fs)-10))
        self.title.setText(f"<b>{description}</b> &nbsp; {fs} Hz / {n/fs:.3f} s &nbsp; "
                           f"LPC 12 &nbsp; Target {f0} Hz &nbsp; Mixed noise {noise}%")
        peak = max(np.max(np.abs(x)) for v in clips.values() for x in (v.excitation, v.output))
        self.gain = .95/max(.95, peak)
        self.status.setText(
            f"Output levels relative to residual synthesis. Shared playback gain: {self.gain:.3f}."
            "<br>Each column shares a scale. F0 is imposed, not estimated from speech.")
        self.draw()

    def draw(self):
        self.figure.clear()
        axes = self.figure.subplots(4, 2, sharex=True, sharey="col")
        self.figure.subplots_adjust(left=.045, right=.96, top=.86, bottom=.13, hspace=.7, wspace=.1)
        start = round(self.offset.value()*self.fs/1000)
        stop = min(len(self.packet.residual), start+round(self.width.value()*self.fs/1000))
        t = np.arange(start, stop)*1000/self.fs
        ref = self.clips[REFERENCE].output
        power = ref @ ref
        for row, (name, color) in enumerate(zip(NAMES, COLORS, strict=True)):
            v = self.clips[name]
            level = v.output @ v.output
            db = f"{10*np.log10(level/power):+.2f} dB" if power and level else "silence"
            for col, x in enumerate((v.excitation, v.output)):
                ax = axes[row, col]
                ax.axhline(0., color="#d4dee6", lw=.8)
                ax.plot(t, x[start:stop], color=color, lw=.85)
                ax.set_title(name if not col else db, color=color, fontsize=9, weight="bold", loc="left")
                ax.set_yticks([])
                ax.tick_params(labelsize=8, colors="#384d60")
                ax.spines[:].set_visible(False)
                ax.locator_params(axis="x", nbins=4)
        axes[-1, 0].set_xlim(t[0], t[-1]+1000/self.fs)
        self.figure.text(.045, .95, "Excitation", color="#384d60", weight="bold")
        self.figure.text(.525, .95, "LPC output", color="#384d60", weight="bold")
        self.figure.text(.5, .02, "Time (ms)", ha="center", fontsize=9)
        self.canvas.draw_idle()

    def play(self, output):
        self.stop()
        v = self.clips[self.selector.currentText()]
        try:
            audio_io.play_audio((v.output if output else v.excitation)*self.gain, self.fs,
                                blocking=False)
            self.playing = True
        except Exception as exc:
            q.QMessageBox.warning(self, "Playback", str(exc))

    def stop(self):
        if self.playing:
            try:
                audio_io.stop_playback()
                self.playing = False
            except Exception as exc:
                self.status.setText(f"Could not stop playback: {exc}")

    def hideEvent(self, event):
        self.stop()
        super().hideEvent(event)
