"""Local blind reading tool. Start with a new, private CSV for each reader."""
import argparse
import csv
from io import StringIO
from pathlib import Path
import sys

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6 import QtWidgets as q

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.vowel_agreement import parse
from scripts.vowel_plates import FIELDS, TASK, cohort, display_spectrum, fingerprint


class Reader(q.QWidget):
    def __init__(self, cases, stream):
        super().__init__()
        self.cases, self.stream = cases, stream
        self.setWindowTitle("Lectura espectral independiente")
        self.resize(980, 640)
        layout = q.QVBoxLayout(self)
        self.title = q.QLabel()
        layout.addWidget(self.title)
        self.canvas = FigureCanvasQTAgg(Figure(layout="constrained"))
        layout.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("button_press_event", self.click)
        controls = q.QHBoxLayout()
        layout.addLayout(controls)
        self.field = q.QComboBox()
        self.field.addItems(["Inicio", "Fin", "F1", "F2", "F3"])
        controls.addWidget(self.field)
        self.inputs = []
        for label in ("Inicio ms", "Fin ms", "F1 Hz", "F2 Hz", "F3 Hz"):
            box = q.QLineEdit()
            box.setPlaceholderText(label)
            box.setMaxLength(4)
            box.editingFinished.connect(self.draw)
            self.inputs.append(box)
            controls.addWidget(box)
        self.status = q.QComboBox()
        self.status.addItems(["marked", "unclear", "absent"])
        controls.addWidget(self.status)
        self.save = q.QPushButton("Guardar y avanzar")
        self.save.clicked.connect(self.advance)
        controls.addWidget(self.save)
        self.note = q.QLabel()
        layout.addWidget(self.note)
        self.index = 0
        self.load()

    def load(self):
        key, word, x = self.cases[self.index]
        self.title.setText(f"{self.index+1}/{len(self.cases)}     {key}     {word}     {TASK[word]}")
        self.note.setText("Clic: inicio, fin y bandas. Elige el campo para corregir o saltar. "
                          "Deja en blanco las bandas dudosas.")
        self.status.setCurrentIndex(0)
        self.field.setCurrentIndex(0)
        for box in self.inputs:
            box.clear()
        self.power = display_spectrum(x)
        self.draw()

    def draw(self):
        fig = self.canvas.figure
        fig.clear()
        self.wave, self.spec = fig.subplots(2, sharex=True, height_ratios=(1, 4))
        self.wave.plot(np.arange(8000)/8, self.cases[self.index][2], lw=.7)
        self.spec.imshow(self.power, origin="lower", cmap="inferno", vmin=-48,
                         vmax=0, extent=(-1, 999, -15.625, 4015.625), aspect="auto")
        self.spec.set(xlim=(0, 1000), ylim=(0, 4000), xlabel="ms", ylabel="Hz",
                      xticks=np.arange(0, 1001, 50))
        self.spec.grid(color="white", alpha=.3)
        for i, box in enumerate(self.inputs):
            if box.text().isdecimal():
                value = int(box.text())
                if i < 2:
                    for axis in (self.wave, self.spec):
                        axis.axvline(value, color="turquoise")
                else:
                    self.spec.axhline(value, color="cyan", ls=":")
        self.canvas.draw_idle()

    def click(self, event):
        i = self.field.currentIndex()
        if event.inaxes != self.spec and not (i < 2 and event.inaxes == self.wave):
            return
        self.inputs[i].setText(str(round(event.xdata if i < 2 else event.ydata)))
        self.field.setCurrentIndex(min(i+1, 4))
        self.draw()

    def advance(self):
        key = self.cases[self.index][0]
        row = [key, *(box.text().strip() for box in self.inputs), self.status.currentText()]
        buf = StringIO()
        csv.writer(buf).writerows([FIELDS, row])
        try:
            parse(buf.getvalue().encode(), {key})
        except ValueError:
            self.note.setText("Revisa intervalo (>=50 ms) y orden de bandas. "
                              "Para abstenerte borra todas las medidas.")
            return
        csv.writer(self.stream).writerow(row)
        self.stream.flush()
        if self.index + 1 == len(self.cases):
            self.setDisabled(True)
            self.note.setText("Lectura completa. Puedes cerrar la ventana.")
        else:
            self.index += 1
            self.load()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plates", type=Path)
    parser.add_argument("new_csv", type=Path)
    args = parser.parse_args()
    cases = list(cohort())
    if fingerprint(cases) != (args.plates / "cohort.sha256").read_text().strip():
        parser.error("Not the same development data")
    app = q.QApplication([])
    with args.new_csv.open("x", newline="") as stream:
        csv.writer(stream).writerow(FIELDS)
        reader = Reader(cases, stream)
        reader.show()
        app.exec()
