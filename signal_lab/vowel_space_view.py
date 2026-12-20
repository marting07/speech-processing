"""Visual inspection of the human development pilot and a local signal."""
import csv
from pathlib import Path

import numpy as np
from PyQt6 import QtWidgets as q

from .formants import analysis_audio
from .vowel_space import FS, METHODS, VOWELS, estimate, nucleus, token

PILOT = Path(__file__).resolve().parents[1]/"docs/vowel_space_pilot.csv"
COLORS = ("#b34d20","#986309","#007969","#435ba6","#963e67")


def pilot_rows(method, level):
    if not PILOT.is_file():
        return []
    with PILOT.open() as f:
        return [row for row in csv.DictReader(f) if row["vowel"] in VOWELS and
                row["method"]==str(method) and row["level"]==str(level)
                and int(row["common"])>0]


def draw_space(ax, rows, point=None):
    for row in rows:
        vowel = row["vowel"]
        color = COLORS[VOWELS.index(vowel)]
        x,y = float(row["f2_median"]),float(row["f1_median"])
        ax.plot([float(row["f2_q25"]),float(row["f2_q75"])],[y,y],lw=2,color=color,alpha=.55)
        ax.plot([x,x],[float(row["f1_q25"]),float(row["f1_q75"])],lw=2,color=color,alpha=.55)
        ax.scatter(x,y,s=45,color=color,zorder=3,edgecolors="white")
        ax.annotate(f"/{vowel}/", (x,y),xytext=(6,6),textcoords="offset points",
                    color=color,weight="bold")
    if point is not None:
        ax.scatter(point[1],point[0],marker="D",s=85,color="#172638",edgecolors="white",
                   label="Current",zorder=4)
        ax.legend(loc="lower right",fontsize=8)
    ax.set_xlabel("F2 (Hz)")
    ax.set_ylabel("F1 (Hz)")
    ax.set_xlim(max(2850,ax.get_xlim()[1]),min(650,ax.get_xlim()[0]))
    ax.set_ylim(max(900,ax.get_ylim()[1]),min(150,ax.get_ylim()[0]))
    ax.grid(alpha=.2)


class VowelSpacePanel(q.QGroupBox):
    def __init__(self, owner):
        super().__init__("Vowel space / 8 kHz")
        self.owner = owner
        self.wave = self.source = None
        form = q.QFormLayout(self)

        def field(label, choices):
            box = q.QComboBox()
            for title,value in choices:
                box.addItem(title,value)
            box.currentIndexChanged.connect(owner.draw)
            form.addRow(label,box)
            return box

        self.method = field("Method", [(str(m) if m!=8 else "Fixed 8",m) for m in METHODS])
        self.level = field("Pilot", [("Original","original"),("+ noise 20 dB","20"),("+ noise 10 dB","10")])
        self.region = field("Current", [("Entire view","any"),("First half","first"),
                                      ("Last half","last"),("Manual","manual")])
        note = q.QLabel("MSWC Spanish development: approximate labels, not targets. "
                        "Bars show quartiles. Noise applies only to pilot data.")
        note.setWordWrap(True)
        form.addRow(note)
        tip = q.QLabel("Import a WAV or synthesize a vowel. Click the waveform to center "
                       "a 70 ms window. Analysis: 30 ms / 10 ms, Hamming.")
        tip.setWordWrap(True)
        form.addRow(tip)
        self.center = 0

    def click(self,event):
        if (self.isHidden() or self.wave is None or event.inaxes is not self.wave
                or event.button != 1 or event.xdata is None):
            return
        self.center = round((event.xdata-self.offset)*FS)
        if self.region.currentData()=="manual":
            self.owner.draw()
        else:
            self.region.setCurrentIndex(self.region.findData("manual"))

    def plot(self):
        page = self.owner
        if self.source is not page.result.signal:
            self.source = page.result.signal
            self.x = analysis_audio(self.source,page.audio.fs)
            self.center = len(self.x)//2
        x = self.x
        self.offset = page.result.offset/page.audio.fs
        method = self.method.currentData()
        region = self.region.currentData()
        if region=="manual":
            start = max(0,min(self.center-280,len(x)-560))
            bounds = (start,start+560) if len(x)>=560 else None
        else:
            bounds = nucleus(x,region)
        self.wave, space = page.figure.subplots(2,1,height_ratios=(1,3))
        self.wave.plot(self.offset+np.arange(len(x))/FS,x,color="#435565",lw=.7)
        self.wave.set(xlabel="Time (s)",ylabel="Amplitude")
        self.wave.margins(x=0)
        point = None
        message = "No periodic window. Import a longer vowel or click the waveform."
        if bounds is not None:
            start,end = self.offset+np.array(bounds)/FS
            self.wave.axvspan(start,end,color="#e89b33",alpha=.4)
            frames = estimate(x,bounds,(method,))[method]
            point = token(frames)
            message = f"{start:.3f} to {end:.3f} s   |   "
            if point is None:
                message += "Fewer than three complete triplets."
            else:
                message += "   ".join(f"F{i+1}: {v:.0f} Hz" for i,v in enumerate(point))
        rows = pilot_rows(method,self.level.currentData())
        draw_space(space,rows,point)
        count = sum(int(r["common"]) for r in rows)
        title = f"Spanish pilot: {count} shared tokens" if rows else "Pilot unavailable"
        space.set_title(title,fontsize=10)
        return message+"\nCurrent signal is not scored or classified."
