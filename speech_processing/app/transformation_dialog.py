"""7.1: compare the new voice transform with the unchanged PSOLA path."""
import numpy as np
from PyQt6.QtCore import QSignalBlocker

from signal_lab import psola, transforms, voice_transform
from .psola_dialog import PsolaDialog
from .widgets import QtWidgets as q


class TransformationDialog(PsolaDialog):
    def __init__(self, session, parent):
        super().__init__(session, parent)
        self.setWindowTitle("Voice transformation | 7.1")
        self.findChild(q.QLabel, "title").setText("Voice transformation")

    def load(self):
        # The 5.7 constructor invokes load after creating the source and controls.
        if not hasattr(self, "formants"):
            self.formants = q.QDoubleSpinBox()
            self.formants.setAccessibleName("Formant multiplier")
            self.formants.setRange(.9, 1.1)
            self.formants.setSingleStep(.05)
            self.formants.setSuffix(" x")
            self.formants.setValue(1.)
            self.formants.setKeyboardTracking(False)
            self.formants.valueChanged.connect(self.render_preview)
            settings = self.layout().itemAt(1).layout()
            settings.insertWidget(4, q.QLabel("Formants"))
            settings.insertWidget(5, self.formants)
            self.output.setText("Play result")
            self.reference = q.QPushButton("Play PSOLA")
            self.reference.clicked.connect(lambda: self.play(self.baseline))
            controls = self.layout().itemAt(self.layout().count()-1).layout()
            controls.insertWidget(controls.indexOf(self.output), self.reference)
        super().load()

    def reset(self):
        with QSignalBlocker(self.formants):
            self.formants.setValue(1.)
        super().reset()

    def render_preview(self):
        self.stop_audio()
        self.figure.clear()
        self.y = self.baseline = None
        p, d, f = self.pitch.value(), self.duration.value(), self.formants.value()
        try:
            result = voice_transform.transform(self.x, pitch=p, duration=d, formants=f)
            self.baseline = (result.samples if f == 1 else
                             psola.transform(self.x, pitch=p, duration=d).samples)
        except (ValueError, ArithmeticError) as error:
            self.info.setText(str(error))
            self.metrics.hide()
            for button in (self.original, self.reference, self.output):
                button.setEnabled(False)
            self.canvas.draw()
            return
        self.y = result.samples
        for button in (self.original, self.reference, self.output):
            button.setEnabled(True)
        peak = max(np.max(abs(w)) for w in (self.x, self.baseline, self.y))
        self.gain = .95/max(.95, peak)
        note = "   |   Lowering formants: F3 unreliable in noise." if f < 1 else ""
        self.info.setText(f"{self.scope}   |   Pitch & duration: 0.80 to 1.25   |   Formants: 0.90 to 1.10{note}")
        note = (f"{len(result.synthesis)} output marks" if len(result.synthesis)
                else "No voiced marks: duration only")
        self.metrics.setText(f"{len(self.x)/8:.1f} to {len(self.y)/8:.1f} ms    |    "
                             f"{note}    |    Playback gain {self.gain:.3f}")
        self.metrics.show()
        top, middle, spectrum = self.figure.subplots(3, 1, height_ratios=(1, 1, 1.65))
        limit = max(.01, peak)*1.05
        for ax, name, wave, color in ((top, "Original", self.x, "#354ea4"),
                                      (middle, "Result", self.y, "#b7441d")):
            ax.plot(np.arange(len(wave))/8, wave, color=color, lw=.75)
            ax.set_ylabel(name, fontsize=9, color=color)
            ax.set_ylim(-limit, limit)
            ax.set_xlim(0, max(len(self.x), len(self.y))/8)
        top.tick_params(labelbottom=False)
        middle.set_xlabel("Time (ms)", fontsize=9)
        power = []
        for wave in (self.baseline, self.y):
            spec = transforms.stft(wave, transforms.window("Hamming", 240), 80)
            power.append(np.mean(abs(spec.bins[:, :121])**2, axis=0))
        scale = max(1e-24, np.max(power))
        for values, name, color, style in ((power[0], "PSOLA", "#354ea4", "-"),
                                           (power[1], "Result", "#b7441d", "--")):
            spectrum.plot(np.arange(121)*psola.FS/240, 10*np.log10(np.maximum(values/scale, 1e-8)),
                          style, color=color, lw=1.4, label=name)
        spectrum.set_xlim(0, 4000)
        spectrum.set_ylim(-80, 3)
        spectrum.set_ylabel("dB", fontsize=9)
        spectrum.set_xlabel("Frequency (Hz)   |   Mean power relative to shared maximum", fontsize=9)
        spectrum.legend(fontsize=8, loc="upper right", ncol=2, frameon=False)
        for ax in self.figure.axes:
            ax.spines[:].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.grid(color="#e0e3ee", lw=.6)
        self.canvas.draw_idle()
