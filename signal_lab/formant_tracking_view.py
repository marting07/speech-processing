"""Spectrogram overlay and frame inspection for the offline 4.5 tracker."""
import numpy as np
from PyQt6 import QtWidgets as q

from .formant_tracking import track
from .robust_formant_view import analysis_mix

COLORS = ("#56e1df", "#ffce5b", "#ff8eb9")


class FormantTrackingPanel(q.QGroupBox):
    def __init__(self, owner):
        super().__init__("Formant tracking 4.5")
        self.owner = owner
        self.source = self.axis = None
        form = q.QFormLayout(self)
        self.method = q.QComboBox()
        for label, key in (("DP + Kalman", "smoothed"), ("DP only", "measured"),
                           ("Frame only", "local"), ("Fusion 4.2", "fusion")):
            self.method.addItem(label, key)
        self.noise = q.QComboBox()
        self.noise.addItems(["Off", "30", "20", "10"])
        form.addRow("Track", self.method)
        form.addRow("SNR (dB)", self.noise)
        self.poles = q.QCheckBox("Show LPC candidates")
        self.target = q.QCheckBox("Synthetic reference")
        self.target.setChecked(True)
        for box in (self.poles, self.target):
            form.addRow(box)
            box.toggled.connect(owner.draw)
        self.method.currentIndexChanged.connect(owner.draw)
        self.noise.currentIndexChanged.connect(owner.draw)
        note = q.QLabel("Offline / 8 kHz / Hamming. Noise affects analysis only. "
                        "Click the spectrogram to inspect a frame.")
        note.setWordWrap(True)
        form.addRow(note)
        self.readout = q.QLabel()
        form.addRow(self.readout)

    def click(self, event):
        if (not self.isHidden() and self.axis is not None and event.inaxes is self.axis
                and event.button == 1 and event.xdata is not None):
            self.index = int(np.argmin(abs(self.times-event.xdata)))
            self.inspect()
            self.owner.canvas.draw_idle()

    def inspect(self):
        i = self.index
        t = self.times[i]
        self.cursor.set_xdata([t, t])
        lines = [f"Frame {i+1}   /   {t:.3f} s"]
        if np.isfinite(self.values[i]).all():
            dp = self.method.currentData() in ("smoothed", "measured")
            for k, value in enumerate(self.values[i]):
                order = f"   LPC {self.fit.orders[i,k]}" if dp else ""
                lines.append(f"F{k+1}    {value:.0f} Hz{order}")
        else:
            lines.append("No supported triplet")
        self.readout.setText("\n".join(lines))

    def plot(self):
        page = self.owner
        self.axis = None
        self.target.setEnabled(page.tract is not None)
        level = self.noise.currentText()
        key = (page.audio.fs, page.framing, level)
        if self.source is not page.result.signal or self.key != key:
            x = analysis_mix(page.result.signal, level)
            self.fit = track(x, page.audio.fs, *page.framing)
            self.source, self.key = page.result.signal, key
            self.index = len(self.fit.times)//2
        fit = self.fit
        if not len(fit.times):
            self.readout.clear()
            return "No complete frames. Select a longer signal or an earlier start."
        offset = page.result.offset/page.audio.fs
        times = self.times = fit.times + offset
        y = self.values = getattr(fit, self.method.currentData())
        self.axis = ax = page.figure.subplots()
        half = page.framing[1]/2000
        df = 4000/(fit.magnitude.shape[1]-1)
        db = 20*np.log10(np.maximum(fit.magnitude/max(fit.magnitude.max(), 1e-12), 1e-4))
        ax.imshow(db.T, origin="lower", aspect="auto", cmap="inferno", vmin=-65, vmax=0,
                  interpolation="nearest", extent=(times[0]-half, times[-1]+half, -df/2, 4000+df/2))
        ax.set_facecolor("#100e19")
        if self.poles.isChecked():
            ax.scatter(np.repeat(times, list(map(len, fit.candidates))),
                       np.concatenate(fit.candidates), color="white", s=4, alpha=.36)
        for k, color in enumerate(COLORS):
            ax.plot(times, y[:, k], ".-", lw=1.6, ms=3, color=color, label=f"F{k+1}")
        valid = np.isfinite(y).all(1)
        info = f"{self.method.currentText()}  |  {valid.sum()}/{len(times)} triplets"
        if page.tract is not None and self.target.isChecked():
            truth = page.tract.frequencies(times)
            ax.plot(times, truth, "--", lw=1, color="white")
            info += f"  |  Joint within 100 Hz: {100*(abs(y-truth)<=100).all(1).mean():.1f}%"
        if not valid.any():
            ax.text(.5, .5, "No supported triplet", transform=ax.transAxes, color="white",
                    ha="center", bbox=dict(facecolor="#151321", alpha=.85))
        ax.set(xlabel="Time (s)", ylabel="Frequency (Hz)", ylim=(0, 4000),
               xlim=(offset, offset+len(self.source)/page.audio.fs))
        ax.legend(loc="upper right", ncol=3, fontsize=8, facecolor="#151321", labelcolor="white")
        self.cursor = ax.axvline(times[self.index], lw=.9, ls=":", color="white")
        self.inspect()
        return info + "  |  Spectrogram: -65 to 0 dB rel. peak"
