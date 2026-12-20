"""Controls and diagnostic views for stage 3.1 only."""
import numpy as np
from PyQt6 import QtWidgets as q

from .robust_pitch import ESTIMATORS, WINDOWS_MS, track_robust


class TrackingControls(q.QWidget):
    def __init__(self, refresh):
        super().__init__()
        layout = q.QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.window = q.QComboBox()
        self.window.addItems([f"{ms} ms" for ms in WINDOWS_MS])
        self.window.setCurrentIndex(1)
        self.panel = q.QComboBox()
        self.panel.addItems(["F0 + velocity", "YIN diagnostics", "Voicing + fusion"])
        self.rescue = q.QCheckBox("Spectral rescue")
        self.rescue.setToolTip("Use tone energy to reconsider weak periodicity. May admit more noise.")
        self.q = q.QDoubleSpinBox()
        self.q.setRange(.01, 100.)
        self.q.setValue(1.)
        self.q.setSingleStep(.25)
        self.q.setToolTip("Acceleration variance in units of 100 million Hz²/s⁴")
        self.r = q.QDoubleSpinBox()
        self.r.setRange(.01, 10000.)
        self.r.setValue(9.)
        self.r.setToolTip("Measurement variance in Hz²")
        layout.addWidget(q.QLabel("Pitch frame"), 0, 0)
        layout.addWidget(self.window, 0, 1)
        layout.addWidget(self.panel, 0, 2, 1, 2)
        layout.addWidget(q.QLabel("Q / 1e8"), 1, 0)
        layout.addWidget(self.q, 1, 1)
        layout.addWidget(q.QLabel("R (Hz²)"), 1, 2)
        layout.addWidget(self.r, 1, 3)
        layout.addWidget(self.rescue, 2, 0, 1, 4)
        self.rescue.toggled.connect(refresh)
        self.window.currentIndexChanged.connect(refresh)
        self.panel.currentIndexChanged.connect(refresh)
        self.q.setKeyboardTracking(False)
        self.r.setKeyboardTracking(False)
        self.q.valueChanged.connect(refresh)
        self.r.valueChanged.connect(refresh)
        self.hide()

    def plot(self, figure, audio, analysis, hop, reference):
        ms = WINDOWS_MS[self.window.currentIndex()]
        result = track_robust(analysis.signal, audio.fs, ms, hop,
                              q=self.q.value()*1e8, r=self.r.value(),
                              spectral=self.rescue.isChecked())
        if not len(result.centers):
            figure.text(.5,.5,"No complete pitch frames.",ha="center")
            return "Reduce pitch frame length or move Start earlier."
        offset = analysis.offset/audio.fs
        t = offset + result.centers
        tracks = dict(zip(ESTIMATORS,result.estimates,strict=True))
        truth = None if reference is None else reference.at(t,audio)
        top, bottom = figure.subplots(2,1,sharex=True,height_ratios=[1.65,1])
        for ax in (top,bottom):
            ax.set_facecolor("#f3f6f7")
            ax.grid(axis="y",alpha=.25)
            ax.tick_params(labelsize=8)
        top.set_xlim(offset,offset+len(analysis.signal)/audio.fs)
        top.set_ylim(result.bounds[0]-15,result.bounds[1]+15)
        top.set_ylabel("F0 (Hz)")
        bottom.set_xlabel("Time (s)")
        panel = self.panel.currentIndex()
        if panel == 0:
            first, second = "Voiced", "Kalman"
            bottom.plot(t,result.velocity,".-",color="#365bac",lw=1,ms=3)
            bottom.axhline(0,color="#42484c",lw=.6)
            bottom.set_ylabel("Rate (Hz/s)")
        elif panel == 1:
            first, second = "YIN", "YIN+"
            bottom.step(t,result.fallback.astype(int),where="mid",color="#365bac")
            bottom.set_yticks([0,1],["No","Yes"])
            bottom.set_ylim(-.25,1.25)
            bottom.set_ylabel("Fallback")
        else:
            first, second = "Fusion", "Voiced"
            bottom.step(t,result.support,where="mid",color="#365bac")
            bottom.set_yticks(range(5))
            bottom.set_ylim(-.25,4.25)
            bottom.set_ylabel("Votes")
        top.plot(t,tracks[first],".",ms=4,color="#bc5718",label=first)
        top.plot(t,tracks[second],".-",lw=1,ms=2,color="#007572",label=second)
        if truth is not None:
            top.plot(t,truth,"--",lw=1,color="#27232c",label="Reference")
        top.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=3,fontsize=8,frameon=False)
        voiced = np.isfinite(tracks["Voiced"]).sum()
        note = ""
        if truth is not None and np.any((truth < result.bounds[0]) | (truth > result.bounds[1])):
            note = " Reference outside range in some frames."
        return (f"{ms} ms pitch frame, {hop} ms hop  |  {result.bounds[0]:.1f}-500 Hz  |  "
                f"Voiced: {voiced}/{len(t)}  |  YIN fallback: {result.fallback.sum()}/{len(t)}."
                f"{note}")
