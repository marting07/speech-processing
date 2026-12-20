"""Paired inspection of the stage 4 and 4.1 formant estimates."""
import numpy as np
from PyQt6 import QtWidgets as q

from .formant_view import COLORS
from .formants import analyze_formants
from .pole_models import MODELS, RULES
from .robust_formants import analyze
from .sources import _noise


def analysis_mix(x, level):
    if level == "Off" or len(x) < 2 or not np.any(x):
        return x
    noise = _noise(len(x), 3079)
    noise -= noise.mean()
    scale = np.sqrt((x @ x)/(noise @ noise))*10**(-int(level)/20)
    return x + scale*noise


class RobustPanel(q.QGroupBox):
    def __init__(self, owner):
        super().__init__("Formants 4.1 / Hamming")
        self.owner = owner
        form = q.QFormLayout(self)

        def choice(label, options, default):
            field = q.QComboBox()
            for item in options:
                field.addItem(str(item), item)
            field.setCurrentText(default)
            field.currentIndexChanged.connect(owner.draw)
            form.addRow(label, field)
            return field

        self.model = choice("LPC", MODELS, "Burg")
        self.order = choice("Order", RULES, "MDL")
        self.match = choice("Poles", ("Width", "Bands", "Temporal"), "Temporal")
        self.filtering = choice("Kalman R", ("Fixed", "Adaptive"), "Adaptive")
        self.noise = choice("SNR (dB)", ("Off", "30", "20", "10"), "Off")
        self.plot_type = choice("Plot", ("Tracks", "Order + R", "Bandwidths"), "Tracks")
        note = q.QLabel("Noise affects analysis only. Play and export use the original.")
        note.setWordWrap(True)
        form.addRow(note)

    def plot(self):
        page = self.owner
        fs = page.audio.fs
        x = analysis_mix(page.result.signal, self.noise.currentText())
        fit = analyze(x, fs, *page.framing, model=self.model.currentData(),
                      rule=self.order.currentData(), temporal=self.match.currentText()=="Temporal",
                      bands_only=self.match.currentText()=="Bands",
                      adaptive=self.filtering.currentText()=="Adaptive")
        if not len(fit.times):
            return "No complete frames. Choose an earlier start or a longer signal."
        t = fit.times + page.result.offset/fs
        old = analyze_formants(x, fs, *page.framing, order=8).states[:, :3]
        new = fit.states[:, :3]
        truth = page.tract.frequencies(t) if page.tract is not None else None
        summary = f"Triplets: {np.isfinite(new).all(1).sum()}/{len(t)}"
        if truth is not None:
            def accuracy(y):
                return np.all(abs(y-truth)<=100, axis=1).mean()*100
            summary += (f"   |   All within 100 Hz: stage 4 (p=8) {accuracy(old):.1f}%"
                        f"   |   4.1 {accuracy(new):.1f}%")
        else:
            summary += "   |   No reference. Synthesize a vowel to measure error."
        kind = self.plot_type.currentText()
        if kind == "Order + R":
            top, ax = page.figure.subplots(2, 1, sharex=True)
            top.step(t, np.where(fit.orders, fit.orders, np.nan), where="mid",
                     color="#344c65", marker=".", ms=3)
            top.set(yticks=[6,8,10,12], ylim=(5,13), ylabel="LPC order")
            data = np.sqrt(fit.variance)
            ax.set(ylabel="sqrt(R) (Hz)", ylim=(0,130))
        else:
            ax = page.figure.subplots()
            if kind == "Tracks":
                data = new
                ax.set(ylabel="Frequency (Hz)", ylim=(0,4000))
                for i in range(3):
                    ax.plot(t, old[:,i], ".-", ms=2, lw=1, color="#a0a6ad",
                            label="Stage 4 (p=8)" if not i else None)
                    if truth is not None:
                        ax.plot(t, truth[:,i], "--", lw=1, color="#272e39", zorder=4,
                                label="Target" if not i else None)
            else:
                data = fit.bandwidth
                ax.set(ylabel="Pole bandwidth (Hz)", ylim=(0,620))
        for i, color in enumerate(COLORS):
            ax.plot(t, data[:,i], ".-", ms=3, lw=1.5, color=color, label=f"F{i+1}")
        ax.set_xlabel("Time (s)")
        ax.legend(ncol=3, fontsize=8, loc="upper right")
        ax.grid(alpha=.18)
        if not np.isfinite(new).any():
            ax.text(.5, .5, "No complete triplet", ha="center", transform=ax.transAxes)
        return summary
