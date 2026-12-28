"""Standalone Qt viewer. No playback, file controls or individual exports."""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import (QApplication, QComboBox, QGridLayout, QHBoxLayout,
                             QLabel, QPushButton, QVBoxLayout, QWidget)

from experiments.attention_t8 import describe, trace

INK = "#182844"
BLUE = "#2657c8"
ORANGE = "#c64a16"


class Viewer(QWidget):
    def __init__(self, report, sessions):
        super().__init__()
        self.report, self.sessions = report, sessions
        self.position = 0
        self.query = None
        self.setWindowTitle("T.8 | Atención del Transformer")
        self.resize(1080, 760)
        self.setStyleSheet("""
            QWidget {background: #f5f6fa; color: #182844; font-size: 13px;}
            QComboBox, QPushButton {background: white; border: 1px solid #b7c3db;
                border-radius: 5px; padding: 5px;}
            QPushButton:hover {background: #dce6ff;}
            QPushButton:disabled {color: #8291ac;}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        title = QLabel("T.8   /   Atención temporal     ·     CV7 desarrollo")
        title.setStyleSheet("font-size: 19px; font-weight: bold")
        layout.addWidget(title)
        controls = QGridLayout()
        layout.addLayout(controls)

        def choice(col, label, values, row=0):
            controls.addWidget(QLabel(label), row, col*2)
            box = QComboBox()
            box.addItems(values)
            controls.addWidget(box, row, col*2+1)
            return box

        self.mode = choice(0, "Vista", ["Resumen"] + (["Palabras"] if sessions else []))
        self.model = choice(1, "Modelo", [f"{'Log-Mel' if t['features']=='log_mel' else 'MFCC'} / {t['seed']}"
                                         for t in report["trials"]])
        self.layer = choice(2, "Bloque", ["1", "2"])
        self.head = choice(3, "Cabeza", ["1", "2", "3", "4"])
        self.canvas = FigureCanvasQTAgg(Figure(facecolor="#f5f6fa", layout="constrained"))
        self.figure = self.canvas.figure
        self.canvas.mpl_connect("button_press_event", self.click)
        self.detail = QWidget()
        nav = QHBoxLayout(self.detail)
        nav.setContentsMargins(0, 0, 0, 0)
        self.filters = []
        for label, values in (("Resultado", ["Todos", "Aciertos", "Errores"]),
                              ("Referencia", ["Todas", *report["labels"]]),
                              ("Predicción", ["Todas", *report["labels"]])):
            nav.addWidget(QLabel(label))
            box = QComboBox()
            box.addItems(values)
            self.filters.append(box)
            nav.addWidget(box)
            box.currentIndexChanged.connect(self.reset)
        self.buttons = []
        for label, step in (("Anterior", -1), ("Siguiente", 1)):
            button = QPushButton(label)
            button.clicked.connect(lambda _, step=step: self.move(step))
            self.buttons.append(button)
            nav.addWidget(button)
        layout.addWidget(self.detail)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(self.canvas, 1)
        note = QLabel("Pesos de atención, no importancia causal. Los rechazos no tienen atención.")
        layout.addWidget(note)
        for box in (self.mode, self.model):
            box.currentIndexChanged.connect(self.reset)
        for box in (self.layer, self.head):
            box.currentIndexChanged.connect(self.render)
        self.render()

    def reset(self):
        self.position, self.query = 0, None
        self.render()

    def move(self, step):
        self.position += step
        self.query = None
        self.render()

    def click(self, event):
        if self.matrix is not None and event.inaxes is self.matrix and event.ydata is not None:
            self.query = int(np.clip(round((event.ydata-15)/10), 0, self.length-1))
            self.render()

    def render(self):
        self.matrix = None
        self.figure.clear()
        trial = self.report["trials"][self.model.currentIndex()]
        layer, head = self.layer.currentIndex(), self.head.currentIndex()
        private = bool(self.mode.currentIndex())
        self.detail.setVisible(private)
        if private:
            self.word(self.sessions[trial["features"], trial["seed"]], layer, head)
        else:
            self.summary(trial, layer, head)
        for ax in self.figure.axes:
            ax.tick_params(labelsize=9, colors=INK)
            ax.spines[["right", "top"]].set_visible(False)
        self.canvas.draw_idle()

    def summary(self, trial, layer, head):
        groups = trial["groups"]
        matrix = np.asarray(trial["confusion"])
        self.status.setText(f"Top-1 {trial['top1']:.2%}    ·    {groups['correct']['count']} aciertos"
                            f"    ·    {groups['wrong']['count']} errores con atención"
                            f"    ·    {matrix[:, -1].sum()} rechazos")
        grid = self.figure.add_gridspec(2, 2, width_ratios=[1.4, 1])
        ax = self.figure.add_subplot(grid[:, 0])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.sum(axis=1).max())
        words = self.report["labels"]
        ax.set_xticks(range(11), [*words, "Rech."], rotation=45, ha="right")
        ax.set_yticks(range(10), words)
        ax.set(xlabel="Predicción", ylabel="Referencia", title="Confusiones del modelo")
        for i, j in zip(*np.nonzero(matrix)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.sum(axis=1).max()/2 else INK)
        bars = self.figure.add_subplot(grid[0, 1])
        mass = self.figure.add_subplot(grid[1, 1])
        for key, label, color, shift in (("correct", "Aciertos", BLUE, -.18),
                                         ("wrong", "Errores", ORANGE, .18)):
            if not groups[key]["count"]:
                continue
            values = np.asarray(groups[key]["means"])[layer]
            bars.bar(np.arange(4)+shift, values[:, 0], .34, color=color, label=label)
            mass.bar(np.arange(3)+shift, values[head, 2:], .34, color=color,
                     label=f"{label}: {values[head, 1]:.1f} ms")
        for plot in (bars, mass):
            for container in plot.containers:
                plot.bar_label(container, fmt="%.3f", fontsize=8, padding=2, color=INK)
        bars.set(xticks=range(4), xticklabels=[f"C{i+1}" for i in range(4)],
                 title=f"Concentración · bloque {layer+1}", ylim=(0, max(.1, bars.dataLim.ymax*1.55)))
        bars.axvspan(head-.45, head+.45, color=INK, alpha=.08)
        mass.set(xticks=range(3), xticklabels=["Inicio", "Centro", "Final"],
                 title=f"Masa recibida · B{layer+1} C{head+1}", ylim=(0, max(.6, mass.dataLim.ymax*1.8)))
        bars.legend(loc="upper right", frameon=False, fontsize=9)
        mass.legend(loc="upper right", title="Distancia media", frameon=False, fontsize=9)

    def word(self, session, layer, head):
        result, actual, predicted = [b.currentIndex() for b in self.filters]
        ok = session.truth == session.guesses
        mask = (np.ones_like(ok), ok, ~ok)[result]
        if actual:
            mask &= session.truth == actual-1
        if predicted:
            mask &= session.guesses == predicted-1
        indices = np.flatnonzero(mask)
        self.buttons[0].setEnabled(self.position > 0)
        self.buttons[1].setEnabled(self.position+1 < len(indices))
        if not len(indices):
            self.status.setText("Sin coincidencias. Cambia los filtros.")
            return
        i = indices[self.position]
        _, weights, _ = trace(session.model, session.items[i])
        metrics, received = describe(weights)
        a = weights[layer, head]
        self.length = len(a)
        q = self.length//2 if self.query is None else self.query
        t = 15+10*np.arange(self.length)
        bounds = [10, t[-1]+5]
        words = self.report["labels"]
        self.status.setText(f"{self.position+1}/{len(indices)}   ·   {words[session.truth[i]]} → "
                            f"{words[session.guesses[i]]}   ·   Concentración {metrics[layer, head, 0]:.3f}"
                            f"   ·   Distancia {metrics[layer, head, 1]:.1f} ms"
                            "   ·   Pulsa una fila del mapa para explorarla.")
        top, ax, bottom = self.figure.subplots(3, 1, sharex=True, height_ratios=[1, 2, 1])
        self.matrix = ax
        top.imshow(session.mel[i].T, origin="lower", extent=[*bounds, .5, 24.5],
                   aspect="auto", interpolation="nearest", cmap="magma")
        top.set_ylabel("Banda Mel")
        top.set_title("Log-Mel antes de normalizar · contraste local")
        image = ax.imshow(a, origin="lower", extent=bounds*2, aspect="auto",
                          interpolation="nearest", cmap="inferno", vmin=0)
        self.figure.colorbar(image, ax=[top, ax, bottom], label="Peso de atención", shrink=.6)
        ax.set_ylabel("Consulta (ms)")
        ax.axhline(t[q], color="white", lw=1, ls="--")
        for plot in (top, ax, bottom):
            plot.axvline(t[q], color="#63adff", lw=1)
        bottom.plot(t, a[q], color=ORANGE, label=f"Consulta {t[q]} ms")
        bottom.plot(t, received[layer, head], color=BLUE, label="Media recibida")
        bottom.set(xlabel="Tiempo de clave desde el recorte (ms)", ylabel="Peso", xlim=bounds)
        bottom.set_ylim(bottom=0)
        bottom.legend(fontsize=9, frameon=False)


def show(report, sessions):
    app = QApplication.instance() or QApplication([])
    viewer = Viewer(report, sessions)
    viewer.show()
    app.exec()
