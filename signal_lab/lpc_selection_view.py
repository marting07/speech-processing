"""Experimental LPC comparison, separate from the frozen formant views."""
import numpy as np
from PyQt6 import QtWidgets as q

from .lpc_selection import CONTROLS, compare
from .robust_formant_view import analysis_mix


class SelectorPanel(q.QGroupBox):
    def __init__(self, owner):
        super().__init__("Adaptive LPC / Burg")
        self.owner = owner
        form = q.QFormLayout(self)
        def field(label, values):
            box = q.QComboBox()
            for value in values:
                box.addItem(str(value),value)
            form.addRow(label,box)
            box.currentIndexChanged.connect(owner.draw)
            return box

        self.method = field("Selector", ("Hybrid","Spectral","Geometry"))
        self.control = field("Reference", ("MDL",8,10,*CONTROLS))
        self.noise = field("SNR (dB)", ("Off","30","20","10"))
        self.formant = field("Track", ("F3","F2","F1"))
        note = q.QLabel("Hamming / Temporal / Adaptive R. Added noise affects analysis only. "
                        "Targets are used only for display and scoring.")
        note.setWordWrap(True)
        form.addRow(note)

    def plot(self):
        page = self.owner
        fs = page.audio.fs
        samples = analysis_mix(page.result.signal,self.noise.currentText())
        method, base = self.method.currentData(), self.control.currentData()
        fits = compare(samples,fs,*page.framing,methods=(method,base))
        times = fits[method].times + page.result.offset/fs
        if not len(times):
            return "No complete frames. Choose an earlier start or a longer signal."
        truth = page.tract.frequencies(times) if page.tract is not None else None
        index = int(self.formant.currentText()[1])-1
        top, bottom = page.figure.subplots(2,1,sharex=True,height_ratios=(2,1))
        if truth is not None:
            top.plot(times,truth[:,index],"--",lw=1.4,color="#222a38",label="Target",zorder=4)
        stats = []
        for name,color,marker in ((base,"#c35b22","o"),(method,"#006d70",".")):
            fit = fits[name]
            y = fit.states[:,:3]
            orders = np.where(fit.orders,fit.orders,np.nan)
            label = f"Fixed {name}" if isinstance(name,int) else name
            top.plot(times,y[:,index],color=color,lw=1.2,label=label,marker=marker,ms=3)
            bottom.step(times,orders,where="mid",lw=1.2,color=color,marker=marker,ms=3)
            good = np.isfinite(y).all(1).sum()
            summary = f"{label}: {good}/{len(times)} triplets"
            if truth is not None:
                hits = abs(y-truth)<=100
                summary += (f"   |   {self.formant.currentText()} {100*hits[:,index].mean():.1f}%"
                            f"   |   Joint {100*hits.all(1).mean():.1f}%")
            stats.append(summary)
        top.set_ylabel(f"{self.formant.currentText()} (Hz)")
        top.legend(ncol=3,fontsize=8,loc="upper right")
        top.margins(y=.22)
        if not any(np.isfinite(f.states).any() for f in fits.values()):
            top.text(.5,.5,"No complete triplet",ha="center",transform=top.transAxes)
            top.set_ylim(0,4000)
        bottom.set(yticks=[6,8,10,12],ylim=(5,13),ylabel="LPC order",xlabel="Time (s)")
        for ax in (top,bottom):
            ax.grid(alpha=.18)
        return "\n".join(stats+[("Tolerance: 100 Hz, including omissions." if truth is not None
                                  else "No reference. Only coverage is available.")])
