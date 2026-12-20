"""Source controls and plots for the isolated vowel laboratory."""
import numpy as np
from PyQt6 import QtWidgets as q
from PyQt6.QtCore import Qt

from .formants import analyze_formants
from .vocal_tract import VOWELS, WIDTHS, synthesize

COLORS = ("#007572", "#bd5109", "#425ab9")
VIEWS = ("LPC envelope", "Vowel triangle", "Kalman tracks", "Bandwidths")


def number(low, high, default):
    field = q.QSpinBox()
    field.setRange(low,high)
    field.setValue(default)
    field.setKeyboardTracking(False)
    return field


class FormantPanel(q.QGroupBox):
    def __init__(self, owner):
        super().__init__("Vowel source / 8 kHz")
        self.owner = owner
        self.fit = self.key = self.map_axes = None
        grid = q.QGridLayout(self)
        self.preset = q.QComboBox()
        self.preset.addItems(list(VOWELS))
        self.end = q.QComboBox()
        self.end.addItems(["Hold"] + list(VOWELS))
        self.f0 = number(70,400,120)
        self.duration = number(100,5000,1000)
        for i,(text,box) in enumerate([("Start",self.preset),("Glide to",self.end),
                                       ("F0 (Hz)",self.f0),("Time (ms)",self.duration)]):
            grid.addWidget(q.QLabel(text),i,0)
            grid.addWidget(box,i,1,1,2)
        grid.addWidget(q.QLabel("Hz"),4,1)
        grid.addWidget(q.QLabel("BW (Hz)"),4,2)
        self.centers = []
        self.widths = []
        for i,(center,bw) in enumerate(zip(VOWELS["a"],WIDTHS)):
            self.centers.append(number(150,3600,center))
            self.widths.append(number(20,500,bw))
            grid.addWidget(q.QLabel(f"F{i+1}"),5+i,0)
            grid.addWidget(self.centers[-1],5+i,1)
            grid.addWidget(self.widths[-1],5+i,2)
        self.preset.activated.connect(self.reset_target)
        make = q.QPushButton("Synthesize vowel")
        make.clicked.connect(self.make)
        grid.addWidget(make,8,0,1,3)
        grid.addWidget(q.QLabel("LPC order"),9,0)
        self.order = q.QComboBox()
        self.order.addItems(["6","8","10","12"])
        self.order.setCurrentText("8")
        grid.addWidget(self.order,9,1,1,2)
        self.panel = q.QComboBox()
        self.panel.addItems(VIEWS)
        grid.addWidget(self.panel,10,0,1,3)
        self.frame = q.QSlider(Qt.Orientation.Horizontal)
        self.frame.setTracking(False)
        grid.addWidget(q.QLabel("Frame"),11,0)
        grid.addWidget(self.frame,11,1,1,2)
        self.tip = q.QLabel("Choose a preset and synthesize, or analyze the current audio.")
        self.tip.setWordWrap(True)
        grid.addWidget(self.tip,12,0,1,3)
        self.order.currentIndexChanged.connect(owner.draw)
        self.panel.currentIndexChanged.connect(owner.draw)
        self.frame.valueChanged.connect(owner.draw)
        self.hide()

    def reset_target(self):
        for field,value in zip(self.centers,VOWELS[self.preset.currentText()]):
            field.setValue(value)
        for field,value in zip(self.widths,WIDTHS):
            field.setValue(value)

    def make(self):
        from .pitch_view import Reference
        start = tuple(field.value() for field in self.centers)
        widths = tuple(field.value() for field in self.widths)
        try:
            f0 = self.f0.value()
            audio,tract = synthesize(start,VOWELS.get(self.end.currentText()),widths=widths,
                                     f0=f0,seconds=self.duration.value()/1000)
            self.owner._replace(audio,0.,Reference(f0,f0),tract)
        except ValueError as exc:
            q.QMessageBox.warning(self,"Vowel source",str(exc))

    def click(self,event):
        if (self.isHidden() or self.map_axes is None or event.inaxes is not self.map_axes
                or event.button != 1 or event.xdata is None or event.ydata is None):
            return
        f1,f2 = round(event.ydata),round(event.xdata)
        if f2-f1 < 180 or self.centers[2].value()-f2 < 180:
            self.tip.setText("Leave 180 Hz between F1, F2 and F3. Adjust F3 first if needed.")
            return
        self.centers[0].setValue(f1)
        self.centers[1].setValue(f2)
        self.make()

    def _estimate(self):
        owner = self.owner
        order = int(self.order.currentText())
        key = (id(owner.result), order)
        if key != self.key:
            self.fit = analyze_formants(owner.result.signal,owner.audio.fs,*owner.framing,order)
            self.key = key
            self.frame.blockSignals(True)
            self.frame.setMaximum(max(0,len(self.fit.times)-1))
            self.frame.setValue(len(self.fit.times)//2)
            self.frame.blockSignals(False)
        return self.fit

    def plot(self):
        self.map_axes = None
        owner = self.owner
        fit = self._estimate()
        figure = owner.figure
        self.frame.setEnabled(len(fit.times)>1)
        self.tip.setText("Synthesis replaces the lab buffer only. Use Play view to listen.")
        if not len(fit.times):
            figure.text(.5,.5,"No complete frames.",ha="center")
            return "Move Start earlier or synthesize a longer vowel."
        t = fit.times+owner.result.offset/owner.audio.fs
        target = owner.tract.frequencies(t) if owner.tract is not None else None
        i = self.frame.value()
        panel = self.panel.currentText()
        ax = figure.subplots()
        ax.set_facecolor("#f3f6f7")
        ax.grid(alpha=.2)
        if panel == "LPC envelope":
            f,mag,env = fit.spectrum(i)
            ax.plot(f,mag,color="#97a4b1",lw=.9,label="Spectrum")
            if env is not None:
                ax.plot(f,env,color="#202d3b",lw=1.6,label="LPC")
            for j,(value,color) in enumerate(zip(fit.measured[i],COLORS)):
                if np.isfinite(value):
                    ax.axvline(value,color=color,lw=1.5,label=f"F{j+1}")
                if target is not None:
                    ax.axvline(target[i,j],ls=":",color=color,lw=1.4)
            ax.set(xlabel="Frequency (Hz)",ylabel="Relative level (dB)",xlim=(0,4000),ylim=(-85,5))
            self.tip.setText("Each spectrum has its own 0 dB peak. Dotted: source targets if known.")
        elif panel == "Vowel triangle":
            self.map_axes = ax
            self.tip.setText("Click inside the map to set F1 and F2 and synthesize. Labels are design targets.")
            for label,(f1,f2,_) in VOWELS.items():
                ax.text(f2,f1,f"/{label}/",color="#152c43",fontsize=13,ha="center",va="bottom")
            points = np.array([VOWELS[k][:2] for k in "iaui"])
            ax.plot(points[:,1],points[:,0],":",color="#8191a0")
            ax.plot(fit.states[:,1],fit.states[:,0],".-",color=COLORS[0],ms=3,label="Tracked")
            ax.scatter(fit.states[i,1],fit.states[i,0],s=45,color=COLORS[1],label="Frame")
            if target is not None:
                ax.scatter(target[i,1],target[i,0],s=90,facecolors="none",
                           edgecolors="#152c43",label="Target")
            ax.set(xlabel="F2 (Hz)",ylabel="F1 (Hz)",xlim=(2800,450),ylim=(1100,150))
        else:
            widths = panel == "Bandwidths"
            for j,color in enumerate(COLORS):
                if widths:
                    ax.plot(t,fit.bandwidth[:,j],".-",color=color,ms=2,label=f"BW{j+1}")
                    if target is not None:
                        ax.axhline(owner.tract.bandwidths[j],color=color,ls=":")
                else:
                    ax.plot(t,fit.measured[:,j],".",color=color,alpha=.4,ms=4)
                    ax.plot(t,fit.states[:,j],color=color,label=f"F{j+1}")
                    if target is not None:
                        ax.plot(t,target[:,j],":",color="#152c43")
            ax.axvline(t[i],color="#536371",lw=.9)
            ax.set(xlabel="Time (s)",ylabel="Bandwidth (Hz)" if widths else "Frequency (Hz)",
                   ylim=(0,620 if widths else 4000))
            self.tip.setText("Dotted: source targets if known." if widths else
                             "Points: LPC. Lines: Kalman. Dotted: source targets if known.")
        ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=5,fontsize=8,frameon=False)
        valid = np.isfinite(fit.measured[:,0])
        info = "No reliable triplet"
        if valid[i]:
            info = "   ".join(f"F{j+1} {f:.0f} (BW {b:.0f})"
                              for j,(f,b) in enumerate(zip(fit.measured[i],fit.bandwidth[i])))+" Hz"
        return (f"{t[i]:.3f} s  |  {info}  |  {valid.sum()}/{len(t)} frames  |  "
                "8 kHz, Hamming, pre-emphasis 0.97")
