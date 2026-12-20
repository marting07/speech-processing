"""6.4: compare the two adaptive filters on exactly the same inputs."""
import numpy as np

from signal_lab import adaptive_panel as panel
from signal_lab import lms, nlms
from .lms_dialog import LMSDialog
from .widgets import QtWidgets as q


class NLMSDialog(LMSDialog):
    """Reuse the frozen synthetic source selectors and playback lifecycle."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("NLMS comparison | 6.4")
        self.findChild(q.QLabel, "title").setText("LMS vs NLMS")
        header = self.layout().itemAt(0).layout()
        header.itemAt(header.count()-1).widget().setText(
            f"{lms.TAPS} taps   |   LMS {lms.STEP}   |   NLMS {nlms.STEP}   |   8 kHz")
        self.normalized = q.QPushButton("Play NLMS", objectName="listen")
        self.normalized.clicked.connect(lambda: self.play(self.candidate.samples))
        controls = self.layout().itemAt(self.layout().count()-1).layout()
        controls.insertWidget(controls.indexOf(self.stop), self.normalized)
        self.output.setObjectName("baseline")

    def compare(self):
        self.stop_audio()
        self.pair = self.cases[self.noise.currentData(), self.level.currentData()]
        self.results = {arm: (panel.responses(self.pair, arm, lms.LMS),
                              panel.responses(self.pair, arm, nlms.NLMS))
                        for arm in panel.ARMS}
        waves = [self.pair.clean, self.pair.mixture]
        waves.extend(r.samples for pair in self.results.values() for r in pair)
        self.peak = max(np.max(abs(x)) for x in waves)
        self.gain = .95/max(.95, self.peak)
        self.draw()

    def draw(self):
        self.stop_audio()
        arm = self.arm.currentData()
        self.result, self.candidate = self.results[arm]
        note = ("Synchronous reference drives the interference." if arm == "synchronous"
                else "Negative control: unrelated noise reference.")
        self.info.setText(f"Synthetic only. {note} Both filters start from zero.")
        clean = self.pair.clean
        noise = self.pair.mixture-clean
        self.figure.clear()
        top, middle, bottom = self.figure.subplots(3, 1, sharex=True)
        bottom.axhline(0, lw=.8, color="#53607a")
        scores = []
        for axes, result, name, style, color in (
                (top, self.result, "LMS", "o-", "#354ea4"),
                (middle, self.candidate, "NLMS", "s--", "#b7441d")):
            axes.plot(np.arange(len(clean))/8, result.samples, lw=.7, color=color)
            axes.set_ylim(-self.peak*1.05, self.peak*1.05)
            axes.set_ylabel(name, color=color, fontsize=9)
            values = panel.curve(noise, result.residual)
            bottom.plot(np.arange(20, 320, 40), values, style, color=color, markersize=4, label=name)
            delta = panel.attenuation(noise, result.samples-clean)
            distortion = 100*np.sqrt(np.sum((result.voice-clean)**2)/np.sum(clean**2))
            scores.append(f"{name}: SNR change {delta:+.2f} dB    |    Voice error {distortion:.2f}%")
        self.metrics.setText("\n".join(scores))
        bottom.legend(loc="upper left", fontsize=8, ncol=2, frameon=False)
        bottom.margins(y=.35)
        bottom.set_ylabel("Reduction (dB)", fontsize=9)
        bottom.set_xlabel("Time (ms)   |   Noise reduction per 40 ms block", fontsize=9)
        bottom.set_xlim(0, 320)
        for ax in self.figure.axes:
            ax.spines[:].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.grid(color="#e0e3ee", lw=.6)
        self.canvas.draw_idle()
