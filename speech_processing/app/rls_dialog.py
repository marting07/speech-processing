"""6.5: paired offline comparison on the frozen two-channel examples."""
import numpy as np

from signal_lab import adaptive_panel as panel
from signal_lab.lms import LMS
from signal_lab.nlms import NLMS
from signal_lab.rls import FORGETTING, RIDGE, RLS, TAPS
from .lms_dialog import LMSDialog
from .widgets import QtWidgets as q

METHODS = ((LMS, "#354ea4", "o-"), (NLMS, "#b7441d", "s--"), (RLS, "#702875", "^-."))


class RLSDialog(LMSDialog):
    """Reuse 6.3 selectors, synthetic sources and playback stop behavior."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("RLS comparison | 6.5")
        self.findChild(q.QLabel, "title").setText("RLS comparison")
        header = self.layout().itemAt(0).layout()
        header.itemAt(header.count()-1).widget().setText(
            f"{TAPS} taps   |   Forgetting {FORGETTING}   |   Initial ridge {RIDGE:g}")
        controls = self.layout().itemAt(self.layout().count()-1).layout()
        self.output.setText("Play RLS")
        self.play_lms = q.QPushButton("LMS")
        self.play_nlms = q.QPushButton("NLMS")
        for button, method in ((self.play_lms, LMS), (self.play_nlms, NLMS)):
            button.setAccessibleName(f"Play {method.__name__}")
            button.clicked.connect(lambda checked, key=method: self.play(self.selected[key].samples))
            controls.insertWidget(controls.indexOf(self.output), button)

    def compare(self):
        self.stop_audio()
        self.pair = self.cases[self.noise.currentData(), self.level.currentData()]
        self.results = {arm: {method: panel.responses(self.pair, arm, method)
                              for method, _, _ in METHODS} for arm in panel.ARMS}
        waves = [self.pair.clean, self.pair.mixture]
        waves.extend(r.samples for group in self.results.values() for r in group.values())
        self.peak = max(np.max(abs(x)) for x in waves)
        self.gain = .95/max(.95, self.peak)
        self.draw()

    def draw(self):
        self.stop_audio()
        arm = self.arm.currentData()
        self.selected = self.results[arm]
        self.result = self.selected[RLS]
        note = ("Synchronized reference before propagation." if arm == "synchronous"
                else "Negative control: unrelated noise reference.")
        self.info.setText(f"Synthetic only. {note} Shared playback gain: {self.gain:.3f}.")
        clean = self.pair.clean
        noise = self.pair.mixture-clean
        self.figure.clear()
        *waves, curve = self.figure.subplots(4, 1, sharex=True, height_ratios=(1, 1, 1, 2))
        curve.axhline(0, lw=.8, color="#53607a")
        scores = []
        for axis, (method, color, style) in zip(waves, METHODS, strict=True):
            result = self.selected[method]
            name = method.__name__
            axis.plot(np.arange(len(clean))/8, result.samples, lw=.7, color=color)
            axis.set_ylim(-self.peak*1.05, self.peak*1.05)
            axis.set_ylabel(name, color=color, fontsize=9, rotation=0, ha="right", va="center")
            axis.set_yticks([0])
            values = panel.curve(noise, result.residual)
            curve.plot(np.arange(20, 320, 40), values, style, color=color, markersize=4, label=name)
            delta = panel.attenuation(noise, result.samples-clean)
            distortion = 100*np.sqrt(np.sum((result.voice-clean)**2)/np.sum(clean**2))
            scores.append(f"{name}: SNR change {delta:+.2f} dB    |    Voice error {distortion:.2f}%")
        self.metrics.setText("\n".join(scores))
        curve.legend(loc="upper left", fontsize=8, ncol=3, frameon=False)
        curve.margins(y=.4)
        curve.set_ylabel("Reduction (dB)", fontsize=9)
        curve.set_xlabel("Time (ms)   |   Noise reduction per 40 ms block", fontsize=9)
        curve.set_xlim(0, 320)
        for axis in self.figure.axes:
            axis.spines[:].set_visible(False)
            axis.tick_params(labelsize=8)
            axis.grid(color="#e0e3ee", lw=.6)
        self.canvas.draw_idle()
