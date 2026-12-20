"""Offline 5.5 comparison. All times refer to the chosen session or example."""
import numpy as np
from PyQt6.QtCore import Qt

from signal_lab import cepstral as cep, controlled_speech as speech, transforms as tr
from ..data import audio
from .widgets import Figure, FigureCanvas, QtWidgets as q


class CepstralDialog(q.QDialog):
    def __init__(self, session, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Cepstral synthesis | 5.5")
        self.setStyleSheet("""
            QDialog {background: #f1f5f6;}
            QLabel {color: #193e49;}
            QLabel#title {font-size: 17px; font-weight: bold;}
            QPushButton {background: white; color: #193e49; border: 1px solid #bfced1;
                         padding: 6px 12px; border-radius: 5px;}
            QPushButton:hover, QPushButton:focus {border-color: #12665f;}
            QPushButton#listen {background: #12665f; color: white;}
            QPushButton:disabled, QPushButton#listen:disabled {color: #70838a; background: #e7edef;}
        """)
        area = parent.screen().availableGeometry()
        self.resize(min(900, area.width()-50), min(680, area.height()-60))
        self.session = session
        self.tracks = None
        layout = q.QVBoxLayout(self)
        header = q.QHBoxLayout()
        layout.addLayout(header)
        header.addWidget(q.QLabel("Cepstral synthesis", objectName="title"))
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
        self.method.setAccessibleName("Synthesis method")
        self.method.addItem("CEP1 / synthetic source", "synthetic")
        self.method.addItem("Full cepstrum + phase", "control")
        self.method.addItem("LPC 5.2 + residual", "lpc")
        header.addWidget(self.method)
        self.info = q.QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(490, 315)
        layout.addWidget(self.canvas, 1)
        slider = q.QHBoxLayout()
        layout.addLayout(slider)
        self.frame = q.QSlider(Qt.Orientation.Horizontal)
        self.frame.setAccessibleName("Envelope frame")
        self.position = q.QLabel()
        slider.addWidget(self.position)
        slider.addWidget(self.frame)
        self.metrics = q.QLabel()
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        controls = q.QHBoxLayout()
        layout.addLayout(controls)
        self.original = q.QPushButton("Play original")
        self.output = q.QPushButton("Play synthesis", objectName="listen")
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
        self.frame.valueChanged.connect(self.inspect)
        self.load()

    def load(self):
        self.stop_audio()
        key = self.source.currentData()
        start = 0
        if isinstance(key, str):
            wave = speech.synthesize(speech.Condition(key, "frication", 1., 115, 1., 0), 550001)
            wave = .8 * wave / np.max(abs(wave))
        else:
            wave, _ = self.session.snapshot(key)
            if key is not None:
                start = self.session.segments[key][0]
        self.offset = start / cep.FS
        self.tracks = None
        self.x = wave[:2*cep.FS].astype(float, copy=False)
        try:
            if len(self.x) < 320:
                raise ValueError("Choose at least 40 ms of audio.")
            result = cep.compare(self.x)
            coeff = cep.unpack(result.packet).coefficients
            self.envelope = 20*np.log10(abs(cep.minimum_phase(coeff)))
            self.spectrum = tr.fft(result.analysis.cepstrum).real * (20/np.log(10))
            self.tracks = result
        except (ValueError, ArithmeticError) as error:
            self.info.setText(str(error))
            self.metrics.clear()
            self.position.clear()
            self.figure.clear()
            self.canvas.draw()
        for widget in (self.original, self.output, self.method, self.frame):
            widget.setEnabled(self.tracks is not None)
        if self.tracks is None:
            return
        self.gain = .95 / max(.95, *(np.max(abs(y)) for y in
                                    (self.x, result.control, result.lpc, result.synthetic)))
        note = "First 2 s only" if len(wave) > len(self.x) else "Full selection"
        self.info.setText(f"{note}   |   8 kHz   |   Hamming 30 / 10 ms   |   "
                          f"CEP1: {len(result.packet):,} bytes, no original phase or residual")
        self.frame.blockSignals(True)
        self.frame.setRange(0, len(self.envelope)-1)
        self.frame.setValue(len(self.envelope)//2)
        self.frame.blockSignals(False)
        self.draw()

    def draw(self):
        self.stop_audio()
        if self.tracks is None:
            return
        self.y = getattr(self.tracks, self.method.currentData())
        peak = np.max(abs(self.y))
        error = np.sqrt(np.mean((self.y-self.x)**2))
        self.metrics.setText(f"RMS error: {error:.3g}   |   Output peak: {peak:.3f}   |   "
                             f"Shared playback gain: {self.gain:.3f}")
        self.figure.clear()
        original, output, self.detail = self.figure.subplots(3, 1, height_ratios=[1, 1, 1.6])
        self.markers = []
        times = self.offset + np.arange(len(self.x))/cep.FS
        last_center = self.offset + (len(self.envelope)-1)*cep.HOP/cep.FS
        limit = 1.06 * max(.01, peak, np.max(abs(self.x)))
        for ax, signal, name, color in ((original, self.x, "Original", "#245e89"),
                                        (output, self.y, "Synthesis", "#087366")):
            ax.plot(times, signal, color=color, lw=.8)
            ax.set(ylabel=name, xlim=(times[0], last_center), ylim=(-limit, limit))
            if last_center > times[-1]:
                ax.axvspan(times[-1], last_center, color="#e7edef")
            self.markers.append(ax.axvline(times[0], color="#af5019", lw=1.3))
        original.tick_params(labelbottom=False)
        output.set_xlabel("Time (s)")
        for ax in self.figure.axes:
            ax.spines[:].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.grid(color="#dde6ed", lw=.6)
        self.detail.set(xlim=(0, 4000), ylim=(-100, 15), xlabel="Frequency (Hz)",
                        ylabel="Input (dB rel. peak)")
        freq = np.arange(cep.FRAME//2+1)*cep.FS/cep.FRAME
        self.raw, = self.detail.plot(freq, np.zeros_like(freq), color="#245e89", label="Input spectrum")
        self.smooth, = self.detail.plot(freq, np.zeros_like(freq), color="#af5019", lw=2,
                                        label="CEP1 envelope (13 coefficients)")
        self.detail.legend(fontsize=8, loc="lower left", ncol=2)
        self.inspect()

    def inspect(self):
        i = self.frame.value()
        center = self.offset + i*cep.HOP/cep.FS
        note = " (padded)" if i*cep.HOP >= len(self.x) else ""
        self.position.setText(f"Frame {i+1}/{len(self.envelope)}   |   {center:.3f} s{note}")
        for line in self.markers:
            line.set_xdata([center, center])
        n = cep.FRAME//2+1
        peak = self.spectrum[i, :n].max()
        silent = self.tracks.analysis.rms[i] == 0
        for line, values in ((self.raw, self.spectrum), (self.smooth, self.envelope)):
            line.set_ydata(np.full(n, -100.) if silent else np.maximum(-100., values[i, :n]-peak))
        self.canvas.draw_idle()

    def play(self, samples):
        self.stop_audio()
        try:
            audio.play_audio(self.gain*samples, cep.FS, blocking=False)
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
