"""Shared-axis pitch comparison for the active lab viewport."""
from dataclasses import dataclass

import numpy as np

from .pitch import METHODS, track


@dataclass(frozen=True)
class Reference:
    start: float
    end: float

    @classmethod
    def generated(cls, kind, frequency, second):
        if kind == "Chirp":
            return cls(frequency, second)
        if kind in ("Sine", "Harmonics", "Square", "Triangle", "Sawtooth"):
            return cls(frequency, frequency)
        return None

    def at(self, times, audio):
        return self.start+(self.end-self.start)*times*audio.fs/(len(audio.samples)-1)


def draw_pitch(figure, audio, analysis, framing, reference):
    fs = audio.fs
    result = track(analysis.signal, fs, *framing)
    offset = analysis.offset/fs
    times = result.centers+offset
    low, high = result.bounds
    if not len(times):
        figure.text(.5,.5,"No complete frames. Move Start earlier or use longer audio.",
                    ha="center",wrap=True)
        return "Pitch needs at least one full frame."
    truth = None if reference is None else reference.at(times,audio)
    colors = ("#007572","#b1470a","#3c5dac","#a12054")
    axes = figure.subplots(4,1,sharex=True,sharey=True)
    for ax,name,hz,color in zip(axes,METHODS,result.hz,colors,strict=True):
        valid = np.isfinite(hz)
        ax.set_facecolor("#f3f6f7")
        ax.set_ylim(low-10,high+10)
        ax.set_xlim(offset,offset+len(analysis.signal)/fs)
        ax.grid(axis="y",alpha=.25)
        ax.plot(times,hz,".-",lw=1.2,ms=3,color=color)
        if truth is not None:
            ax.plot(times,truth,ls="--",lw=1,color="#25242a")
        ax.set_title(name,loc="left",color=color,fontsize=10,fontweight="bold")
        median = f"{np.median(hz[valid]):.1f} Hz" if valid.any() else "No F0"
        ax.set_title(f"{median}   |   {valid.sum()}/{len(times)} frames",loc="right",fontsize=9)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("Time (s)")
    figure.supylabel("Fundamental frequency (Hz)",fontsize=10)
    note = "No known reference."
    if truth is not None:
        note = "Dashed: generated F0."
        if np.any((truth < low) | (truth > high)):
            note += " Reference outside range in some frames."
    return (f"F0 {low:.1f}-{high:.0f} Hz   |   {framing[0]} ms frames, {framing[1]} ms hop"
            f"   |   Median and detected frames. Gaps: no estimate. {note}")
