"""Render normalized within/outside F3 gains from the audit CSV to stdout."""
import csv
from pathlib import Path
import sys

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
INK, RED, TEAL = "#18314a", "#b04123", "#006d6b"


def figure():
    with (ROOT/"docs/lpc_residual_new.csv").open() as stream:
        rows = {r["subset"]:r for r in csv.DictReader(stream)
                if (r["group"], r["snr"], r["half_hz"]) == ("glide", "20", "100")}
    fig = Figure(figsize=(11,7.1), dpi=135, facecolor="white")
    axes = fig.subplots(1,2)
    fig.subplots_adjust(left=.11, right=.97, top=.75, bottom=.25, wspace=.31)
    fig.text(.055,.91,"Menos energía residual global, más alrededor de F3",
             color=INK, size=19, weight="bold")
    fig.text(.055,.85,"Transiciones sintéticas a 20 dB   /   MDL eligió 10   /   Panel nuevo",
             color=INK, size=12)
    selected = ("lost","both","gained","neither")
    labels = ("Solo 8","Ambos","Solo 10","Ninguno")
    a = [rows["chosen10_"+s] for s in selected]
    ax, bx = axes
    for plot in axes:
        plot.spines[["right","top","left"]].set_visible(False)
        plot.spines["bottom"].set_color("#c3ced7")
        plot.tick_params(colors=INK, labelsize=10, length=0, pad=7)
        plot.grid(axis="y",alpha=.2)
        plot.set_axisbelow(True)
        plot.axhline(0,color=INK, lw=.9)
    ax.set_title("Dentro de F3 ±100 Hz", color=INK, size=13, weight="bold", pad=16)
    ax.set_ylabel("Reducción media (puntos de E8)",color=INK)
    values = [float(r["mix_in"]) for r in a]
    bars = ax.bar(range(4),values,width=.62,color=[TEAL if v>0 else RED for v in values])
    ax.bar_label(bars, fmt="%+.2f", padding=4, color=INK, fontsize=10)
    ax.set(xticks=range(4), xticklabels=[f"{k}\nn={r['frames']}" for k,r in zip(labels,a)],
           xlabel="Órdenes con un polo cercano", ylim=(-2,2.15))
    ax.xaxis.label.set_color(INK)
    ax.xaxis.labelpad = 10

    bx.set_title("Polo solo con 8: desglose por banda",color=INK,size=13,weight="bold",pad=16)
    for i, band in enumerate(("in","out")):
        delta = [float(a[0][s+"_"+band]) for s in ("source","noise","cross","mix")]
        bars = bx.bar(np.arange(4)+(i-.5)*.4,delta,width=.38,color=("#436399","#ce8325")[i])
        bx.bar_label(bars, fmt="%+.2f",padding=3,color=INK,fontsize=8)
    bx.set(xticks=range(4),xticklabels=["Señal","Ruido","Cruce","Mezcla"],ylim=(-4,15))
    bx.legend(handles=[Patch(color="#436399",label="Dentro"),Patch(color="#ce8325",label="Fuera")],
              loc="upper left",frameon=False,fontsize=9)
    fig.text(.055,.085,"Positivo: el orden 10 reduce la energía. Negativo: la aumenta. E8 = energía residual total del orden 8.",
             color=INK, size=10)
    fig.text(.055,.043,"Cada trama se normaliza antes de promediar. Señal + ruido + término cruzado = mezcla.",
             color=INK,size=10)
    return fig


if __name__ == "__main__":
    figure().savefig(sys.stdout.buffer,format="png")
