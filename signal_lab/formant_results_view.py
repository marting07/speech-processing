"""Read-only 4.12 comparison. No corpus, playback or estimator required."""
import csv
from pathlib import Path

from PyQt6 import QtWidgets as q
from PyQt6.QtCore import Qt

DOCS = Path(__file__).resolve().parents[1]/"docs"
VOWELS = ("all", "a", "e", "i", "o", "u")
POLICIES = ("fixed", "R", "Q", "QR")


def read_table(name):
    with (DOCS/f"formant_closure_{name}_412.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def combo(choices):
    widget = q.QComboBox()
    for name, key in choices:
        widget.addItem(name, key)
    return widget


class FormantResults(q.QWidget):
    def __init__(self):
        super().__init__()
        self.synthetic = read_table("synthetic")
        self.real = read_table("real")
        layout = q.QVBoxLayout(self)
        layout.addWidget(q.QLabel("<h2>Formants &nbsp; / &nbsp; Development results 4.12</h2>"))
        self.panel = combo([("Synthetic", "synthetic"), ("MSWC Spanish", "real")])
        self.bank = combo([("Burg", "Burg"), ("LPC-E", "LPC-E")])
        self.selector = combo([("4.5", "4.5"), ("D", "D")])
        self.snr = combo([("All SNRs", "all"), ("Clean", "clean"), ("20 dB", "20"), ("10 dB", "10")])
        self.region = combo([("All voiced", "voiced"), ("Transition", "transition"), ("Steady", "steady")])
        self.sheet = combo([("Consensus", "consensus"), ("Reader A", "reader_a"), ("Reader B", "reader_b")])
        self.policy = combo([("Fixed", "fixed"), ("Adaptive R", "R"), ("Adaptive Q", "Q"), ("Adaptive QR", "QR")])
        self.policy.setCurrentIndex(2)
        controls = q.QGridLayout()
        layout.addLayout(controls)
        for i, (title, field) in enumerate((("Panel", self.panel), ("Bank", self.bank),
                ("Selector", self.selector), ("Compare", self.policy), ("Noise", self.snr),
                ("Region", self.region), ("Reference", self.sheet))):
            row, col = divmod(i, 4)
            controls.addWidget(q.QLabel(title), row*2, col)
            controls.addWidget(field, row*2+1, col)
            field.currentIndexChanged.connect(self.refresh)
        self.description = q.QLabel()
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        self.table = q.QTableWidget(len(VOWELS), 10)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(q.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(q.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(84)
        header.setSectionResizeMode(q.QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)
        self.note = q.QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.refresh()

    def refresh(self):
        real = self.panel.currentData() == "real"
        self.snr.setEnabled(not real)
        self.region.setEnabled(not real)
        self.sheet.setEnabled(real)
        bank, selector, policy = (c.currentData() for c in (self.bank, self.selector, self.policy))
        selected, reference = {}, {}
        for r in self.real if real else self.synthetic:
            if real and r["sheet"] != self.sheet.currentData():
                continue
            if not real and (r["snr"] != self.snr.currentData() or r["region"] != self.region.currentData()):
                continue
            if (r["bank"], r["selector"], r["policy"]) == ("Burg", "4.5", "fixed"):
                reference[r["vowel"]] = r
            if r["bank"] == bank and r["selector"] == selector:
                selected[r["vowel"], r["policy"]] = r
        self.table.setHorizontalHeaderLabels(["Vowel", "Baseline", "Fixed", "Selected", "vs fixed",
                                              "Measured", "F1 MAE", "F2 MAE", "F3 MAE", "Jumps"])
        self.description.setText(
            ("F2 + F3 within 100 Hz per annotated nucleus. Visual AI readings, not human ground truth."
             if real else "F1 + F2 + F3 within 100 Hz per frame. Known synthetic pole frequencies.")
            + " Baseline: Burg / 4.5 / fixed. Fixed uses the selected bank and selector. "
              "Missing estimates count as misses.")
        hit, total, measured = (("upper_hits", "upper_refs", "upper_measured") if real else
                                ("joint100", "frames", "detected"))
        sparse = []
        for i, vowel in enumerate(VOWELS):
            fixed, row = selected[vowel, "fixed"], selected[vowel, policy]
            n = int(row[total])
            if real and vowel != "all" and int(row[measured]) < 5:
                sparse.append("/"+vowel+"/")
            scores = [f'{r[hit]}/{n}' if n else "N/A" for r in (reference[vowel], fixed, row)]
            delta = f'{int(row[hit])-int(fixed[hit]):+d}' if n else "N/A"
            mae = [f'{float(row[k]):.1f}' if row[k] else "N/A" for k in ("mae_f1", "mae_f2", "mae_f3")]
            values = ["All" if i == 0 else f"/{vowel}/", *scores, delta,
                      f'{row[measured]}/{n}', *mae, f'{row["jumps"]}/{row["adjacent"]}']
            for col, text in enumerate(values):
                item = q.QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, col, item)
        self.note.setText("Selected policy: MAE in Hz on measurable references per formant. "
                          "Jumps >350 Hz / adjacent pairs " + ("in complete clips." if real else "in scored regions.")
                          + (" Fewer than five measurable nuclei: "+", ".join(sparse)+"." if sparse else ""))
