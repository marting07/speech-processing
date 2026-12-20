"""Stage 4.2: order provenance and paired tracks on the same signal."""
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PyQt6 import QtWidgets as q

from .multiorder import compare, METHODS, REFERENCES
from .pole_models import ORDERS
from .robust_formant_view import analysis_mix

COLORS = ("#147970","#4770b7","#cf7820","#973f58")


class MultiorderPanel(q.QGroupBox):
    def __init__(self, owner):
        super().__init__("Multi-order LPC / Burg")
        self.owner = owner
        form = q.QFormLayout(self)

        def field(label, values, default):
            box = q.QComboBox()
            for value in values:
                box.addItem(str(value),value)
            box.setCurrentText(default)
            form.addRow(label,box)
            box.currentIndexChanged.connect(owner.draw)
            return box

        self.method = field("Method", METHODS, "Fusion")
        self.control = field("Compare", REFERENCES, "Hybrid")
        self.noise = field("SNR (dB)", ("Off","30","20","10"), "Off")
        self.formant = field("Track", ("F1","F2","F3"), "F3")
        note = q.QLabel("Hamming / Adaptive R. Noise affects analysis only. "
                        "Gray cells indicate missing triplets.")
        note.setWordWrap(True)
        form.addRow(note)
        self.key = None

    def plot(self):
        page = self.owner
        fs = page.audio.fs
        method = self.method.currentData()
        control = self.control.currentData()
        level = self.noise.currentText()
        key = (fs,page.framing,level,method,control)
        if self.key != key or self.source is not page.result.signal:
            x = analysis_mix(page.result.signal,level)
            self.fits = compare(x,fs,*page.framing,methods=(method,control))
            self.source, self.key = page.result.signal, key
        fit = self.fits[method]
        times = fit.times+page.result.offset/fs
        if not len(times):
            return "No complete frames. Choose an earlier start or a longer signal."
        truth = page.tract.frequencies(times) if page.tract is not None else None
        k = self.formant.currentIndex()
        top, bottom = page.figure.subplots(2,1,sharex=True,height_ratios=(3,1))
        summaries = []
        for name,color in ((control,"#a0542a"),(method,"#006b71")):
            y = self.fits[name].states[:,:3]
            label = f"Fixed {name}" if isinstance(name,int) else name
            top.plot(times,y[:,k],".-",ms=3,lw=1.5,color=color,label=label)
            line = f"{label}: {np.isfinite(y).all(1).sum()}/{len(times)} triplets"
            if truth is not None:
                hits = abs(y-truth)<=100
                line += (f"   |   F{k+1} {100*hits[:,k].mean():.1f}%"
                         f"   |   Joint {100*hits.all(1).mean():.1f}%")
            summaries.append(line)
        if truth is not None:
            top.plot(times,truth[:,k],"--",lw=1.2,color="#253647",label="Target")
        if not any(np.isfinite(result.states).any() for result in self.fits.values()):
            top.text(.5,.5,"No complete triplet",ha="center",transform=top.transAxes)
            top.set_ylim(0,4000)
        top.legend(loc="upper right",ncol=3,fontsize=8)
        top.grid(alpha=.2)
        top.margins(y=.22)
        top.set_ylabel(f"F{k+1} (Hz)")

        half = page.framing[1]/2000
        palette = ListedColormap(("#dce1e5",*COLORS))
        bottom.imshow(fit.orders.T//2-2, vmin=0, vmax=4, cmap=palette, aspect="auto",
                      interpolation="nearest",extent=(times[0]-half,times[-1]+half,3.5,.5))
        bottom.set(yticks=[1,2,3],yticklabels=["F1","F2","F3"],xlabel="Time (s)")
        bottom.legend(handles=[Patch(color=c,label=str(p)) for p,c in zip(ORDERS,COLORS)],
                      loc="lower center",bbox_to_anchor=(.5,1),ncol=4,fontsize=8,frameon=False)
        mixed = (np.diff(fit.orders,axis=1)!=0).any(1).sum()
        summaries.append(f"{method}: {mixed} mixed-order frames   |   " +
                         ("Tolerance: 100 Hz" if truth is not None else "No reference"))
        return "\n".join(summaries)
