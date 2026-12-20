"""Offline comparison of input, estimated controls and parameter-only synthesis."""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6 import QtWidgets as q

import audio_io
from . import controlled_speech, vocoder
from .formants import analysis_audio
from .sources import load_wav
from .vocal_tract import VOWELS

BLUE, TEAL, RUST = "#195785", "#087366", "#a74520"


class VocoderLab(q.QWidget):
    def __init__(self, recording):
        super().__init__()
        self.recording = recording
        self.playing = False
        layout = q.QHBoxLayout(self)
        sidebar = q.QScrollArea()
        sidebar.setWidgetResizable(True)
        sidebar.setFixedWidth(244)
        box = q.QWidget()
        sidebar.setWidget(box)
        layout.addWidget(sidebar)
        controls = q.QVBoxLayout(box)
        controls.setSpacing(5)

        def button(title, action):
            b = q.QPushButton(title)
            b.clicked.connect(action)
            controls.addWidget(b)

        controls.addWidget(q.QLabel("<b>01 &nbsp; Synthetic example</b>"))
        self.vowel = q.QComboBox()
        self.vowel.addItems([f"Vowel /{v}/" for v in VOWELS])
        controls.addWidget(self.vowel)
        self.onset = q.QComboBox()
        self.onset.addItems(["Frication", "Burst"])
        controls.addWidget(self.onset)
        button("Generate and encode", self.generate)
        controls.addSpacing(10)
        controls.addWidget(q.QLabel("<b>02 &nbsp; Other input</b>"))
        button("Open PCM WAV...", self.open_wav)
        button("Use current recording", self.use_recording)
        controls.addWidget(q.QLabel("First 2 s, converted to 8 kHz"))
        controls.addSpacing(10)
        controls.addWidget(q.QLabel("<b>03 &nbsp; Listen</b>"))
        for i, label in enumerate(("Original", "Synthetic excitation", "Before level control", "Vocoder output")):
            button(label, lambda checked=False, index=i: self.play(index))
        button("Stop", self.stop)
        controls.addSpacing(10)
        self.info = q.QLabel()
        self.info.setWordWrap(True)
        controls.addWidget(self.info)
        controls.addStretch()

        pane = q.QVBoxLayout()
        layout.addLayout(pane, 1)
        self.title = q.QLabel()
        self.title.setWordWrap(True)
        pane.addWidget(self.title)
        self.figure = Figure(facecolor="#f6f8fb")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(410, 385)
        pane.addWidget(self.canvas, 1)
        self.status = q.QLabel()
        self.status.setWordWrap(True)
        pane.addWidget(self.status)
        self.generate()

    def generate(self):
        vowel = tuple(VOWELS)[self.vowel.currentIndex()]
        onset = self.onset.currentText().lower()
        condition = controlled_speech.Condition(vowel, onset, 1., 115, 1., 0)
        wave = controlled_speech.synthesize(condition, 470001)
        self.load(.8*wave/np.max(abs(wave)), vocoder.FS, f"{onset.title()} + /{vowel}/")

    def open_wav(self):
        path, _ = q.QFileDialog.getOpenFileName(self, "Import audio", "", "PCM WAV (*.wav *.WAV)")
        if path:
            try:
                audio = load_wav(path)
                self.load(audio.samples, audio.fs, audio.description)
            except (OSError, ValueError) as exc:
                q.QMessageBox.warning(self, "WAV import", str(exc))

    def use_recording(self):
        samples, fs = self.recording()
        self.load(samples, fs, "Recording snapshot")

    def load(self, samples, fs, description):
        if len(samples) < round(.04*fs):
            q.QMessageBox.information(self, "LPC Vocoder", "Provide at least 40 ms of audio.")
            return
        try:
            x = analysis_audio(samples[:2*fs], fs)
            data = vocoder.encode(x)
            result = vocoder.decode(data)
            p = vocoder.unpack(data)
        except (ValueError, ArithmeticError) as exc:
            q.QMessageBox.warning(self, "LPC Vocoder", str(exc))
            return
        self.stop()
        self.tracks = (x, result.excitation, result.raw, result.output)
        # The uncontrolled decoder can be tens of dB louder than the A/B pair.
        shared = .95/max(.95, np.max(abs(x)), np.max(abs(result.output)))
        self.gains = (shared, .95/max(.95, np.max(abs(result.excitation))),
                      .95/max(.95, np.max(abs(result.raw))), shared)
        self.title.setText(f"<b>{description}</b> &nbsp; {len(x)/vocoder.FS:.3f} s"
                           " &nbsp; LPC 12 &nbsp; 30 ms / 10 ms hop &nbsp; F0 window 40 ms")
        voiced = int(np.count_nonzero(p.hz))
        silent = int(np.count_nonzero(p.rms == 0))
        self.info.setText(
            f"<b>{len(p.hz)} blocks</b><br>Voiced: {voiced}<br>"
            f"Unvoiced: {len(p.hz)-voiced-silent}<br>Silent: {silent}<br><br>"
            f"<b>{len(data):,} bytes</b><br>LPC, F0 and RMS only<br>No residual transmitted")
        self.status.setText(
            f"Playback gain: original and output {shared:.3f} | excitation {self.gains[1]:.3f}"
            f" | before control {self.gains[2]:.3f}."
            "<br>Waveforms share a scale. RMS levels are measured before playback.")
        self.draw(p)

    def draw(self, p):
        self.figure.clear()
        axes = self.figure.subplots(4, 1, sharex=True)
        self.figure.subplots_adjust(left=.095, right=.97, top=.935, bottom=.12, hspace=.75)
        x, _, raw, output = self.tracks
        t = np.arange(len(x))/vocoder.FS
        centers = p.centers/vocoder.FS
        limit = 1.06*max(np.max(abs(x)), np.max(abs(output)), 1e-6)
        for ax, values, color in ((axes[0], x, BLUE), (axes[3], output, TEAL)):
            ax.plot(t, values, color=color, lw=.75)
            ax.set_ylim(-limit, limit)
            ax.set_yticks([0])
        axes[1].plot(centers, np.where(p.hz > 0, p.hz, np.nan), ".-", color=TEAL, ms=4)
        for i, (hz, rms) in enumerate(zip(p.hz, p.rms, strict=True)):
            if not hz:
                axes[1].axvspan(i*.01, (i+1)*.01, color="#f8e3d4" if rms else "#e1e5ec", lw=0)
        axes[1].set_ylim(60, max(180, p.hz.max()+20))
        for values, color, label in ((x, BLUE, "Input"), (raw, RUST, "Before"), (output, TEAL, "After")):
            db = 20*np.log10(np.maximum(vocoder.levels(values), 1e-6))
            axes[2].plot(centers, db, color=color, lw=1.4, label=label)
        axes[2].legend(loc="lower right", fontsize=7, ncol=3)
        titles = ("Original", "Estimated F0 (Hz)   /   sand: unvoiced   gray: silent",
                  "Block RMS (dBFS)", "Vocoder output")
        for ax, title in zip(axes, titles, strict=True):
            ax.set_title(title, loc="left", color="#29435d", fontsize=9, weight="bold")
            ax.tick_params(labelsize=8, colors="#384d60")
            ax.grid(color="#dde6ed", lw=.6)
            ax.spines[:].set_visible(False)
        axes[-1].set_xlim(0, len(x)/vocoder.FS)
        axes[-1].set_xlabel("Time (s)", fontsize=9)
        self.canvas.draw_idle()

    def play(self, index):
        self.stop()
        try:
            audio_io.play_audio(self.tracks[index]*self.gains[index], vocoder.FS, blocking=False)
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
