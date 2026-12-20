"""Render the 20 dB transition comparison from the synthetic panels to PNG on stdout."""
from pathlib import Path
import sys

import numpy as np
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_pole_geometry import TOL, analyze_clip, replication

TEAL = "#006d6b"
RED = "#b04123"
INK = "#1d334b"


def points():
    clips = [analyze_clip(x, ref) for group, _, _, snr, x, ref in replication()
             if group == "glide" and snr == "20"]
    return {key: np.concatenate([c[key][c["order"] == 10] for c in clips])
            for key in ("delta", "p8_offset", "p10_offset", "p8_radius", "p10_radius")}


def render(data):
    fig = Figure(figsize=(11, 7.4), dpi=135, facecolor="white")
    axes = fig.subplots(2, 2, gridspec_kw={"height_ratios": (1, .76)})
    fig.subplots_adjust(left=.09, right=.96, top=.84, bottom=.14, hspace=.65, wspace=.27)
    fig.text(.04, .934, "Dónde queda el polo más cercano a F3", size=20, weight="bold", color=INK)
    fig.text(.04, .888, f"Panel nuevo   /   Transiciones a 20 dB   /   "
             f"{len(data['delta'])} tramas donde MDL eligió el orden 10", color=INK, size=12)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#aabac7")
        ax.tick_params(colors=INK, labelsize=9)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    extent = 100*np.ceil(max(np.nanmax(abs(data[f"p{p}_offset"])) for p in (8,10))/100)
    for ax, order in zip(axes[0], (8, 10)):
        x = data[f"p{order}_offset"]
        y = data[f"p{order}_radius"]
        inside = abs(x) <= TOL
        ax.axvspan(-TOL, TOL, color="#d7f0ea")
        ax.scatter(x, y, s=7, c=np.where(inside, TEAL, RED), alpha=.45, linewidths=0)
        ax.set(xlim=(-extent, extent), ylim=(0, 1.02), ylabel="Radio",
               xlabel="Frecuencia del polo menos F3 (Hz)")
        ax.set_title(f"Orden {order}   /   {inside.sum()} dentro de ±100 Hz",
                     color=INK, size=12, weight="bold", loc="left")
    margin = -data["delta"]
    bins = [margin <= 2, (margin > 2) & (margin <= 10), margin > 10]
    for ax, p, q, title, color in ((axes[1,0], 8, 10, "Polo cercano solo con 8", RED),
                                   (axes[1,1], 10, 8, "Polo cercano solo con 10", TEAL)):
        event = (abs(data[f"p{p}_offset"]) <= TOL) & ~(abs(data[f"p{q}_offset"]) <= TOL)
        counts = [(int((event & b).sum()), int(b.sum())) for b in bins]
        bars = ax.bar(range(3), [100*k/n for k,n in counts], color=color, width=.58)
        ax.bar_label(bars, labels=[f"{k}/{n}  ({100*k/n:.1f}%)" for k,n in counts],
                     color=INK, fontsize=9, padding=3)
        ax.set(ylim=(0,72), ylabel="% del intervalo", xticks=range(3),
               xticklabels=["Hasta 2", "Más de 2 a 10", "Más de 10"])
        ax.set_title(title, color=INK, size=12, weight="bold", loc="left")
    fig.text(.52, .066, "Ventaja de orden 10 en puntos MDL = MDL(8) − MDL(10)",
             color=INK, ha="center", size=11)
    fig.text(.52, .023, "Raíces estables antes de los filtros. Los puntos no representan identidades entre órdenes.",
             color=INK, ha="center", size=9)
    return fig


if __name__ == "__main__":
    render(points()).savefig(sys.stdout.buffer, format="png")
