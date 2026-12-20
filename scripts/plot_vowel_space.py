"""Draw only aggregate, shared-token pilot data. PNG to stdout."""
from pathlib import Path
import sys

from matplotlib.figure import Figure

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from signal_lab.vowel_space_view import draw_space, pilot_rows


def figure():
    fig = Figure(figsize=(11,5.1),dpi=132,facecolor="white")
    fig.subplots_adjust(left=.075,right=.98,top=.77,bottom=.24,wspace=.23)
    ink = "#18314a"
    fig.text(.035,.91,"Espacio vocálico estimado en voz humana",size=18,weight="bold",color=ink)
    fig.text(.035,.84,"MSWC español, desarrollo   /   Audio original   /   130 ventanas comunes a los tres métodos",
             size=11,color=ink)
    for i,(ax,method) in enumerate(zip(fig.subplots(1,3),("Fusion","Hybrid",8))):
        rows = pilot_rows(method,"original")
        if len(rows)!=5 or sum(int(r["common"]) for r in rows)!=130:
            raise ValueError("Expected the complete 4.3 pilot.")
        draw_space(ax,rows)
        ax.set_title(str(method) if i<2 else "Orden 8",color=ink,weight="bold",size=11)
        ax.set_xlim(2800,650)
        ax.set_ylim(850,150)
        if i:
            ax.set_ylabel("")
        ax.tick_params(labelsize=8,colors=ink)
    fig.text(.035,.065,"Medianas y cuartiles por palabra. Las vocales son aproximaciones, no anotaciones fonéticas.",
             color=ink,size=10)
    return fig


if __name__=="__main__":
    figure().savefig(sys.stdout.buffer,format="png")
