"""Opt-in Studio partition audit. No sealing on preview or navigation."""
import sqlite3

from PyQt6 import QtWidgets as q
from PyQt6.QtCore import Qt

from ..data.corpus_ledger import SplitLedger
from ..data.corpus_split import PERSONAL, INDEPENDENT
from .review_dialog import storage_error


class PartitionDialog(q.QDialog):
    def __init__(self, store, assignment, parent=None):
        super().__init__(parent)
        self.store = store
        self.assignment = assignment
        self.preview = None
        self.setWindowTitle("Speech Corpus Studio | Partitions")
        layout = q.QVBoxLayout(self)
        self.mode = q.QComboBox()
        self.mode.addItem("Personal / selected full plan", PERSONAL)
        self.mode.addItem("Independent / all eligible speakers", INDEPENDENT)
        layout.addWidget(self.mode)
        self.info = q.QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.counts = q.QTableWidget(0, 5)
        self.counts.setHorizontalHeaderLabels(["Partition", "Takes", "Speakers", "Sessions", "Digits / 10"])
        self.counts.verticalHeader().hide()
        self.counts.horizontalHeader().setSectionResizeMode(q.QHeaderView.ResizeMode.Stretch)
        self.counts.horizontalHeader().setMinimumSectionSize(95)
        self.counts.setEditTriggers(q.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.counts.setMaximumHeight(150)
        layout.addWidget(self.counts)
        self.exclusions = q.QLabel()
        self.status = q.QLabel()
        for label in (self.exclusions, self.status):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            layout.addWidget(label)
        layout.addStretch()
        buttons = q.QDialogButtonBox(q.QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        for name, title, action in (("inspect", "Preview", self._preview),
                                    ("seal", "Seal...", self._seal),
                                    ("verify", "Verify seal", self._verify)):
            button = buttons.addButton(title, q.QDialogButtonBox.ButtonRole.ActionRole)
            button.setAutoDefault(False)
            button.clicked.connect(action)
            setattr(self, name, button)
        layout.addWidget(buttons)
        self.mode.currentIndexChanged.connect(self._reset)
        self._reset()
        self.resize(620, 390)

    def _reset(self):
        mode = self.mode.currentData()
        key = self.assignment.id if mode == PERSONAL else None
        self.ledger = SplitLedger(self.store, mode, key)
        self.info.setText(
            "Personal: sessions 1–3 for adaptation, 4 for development, 5 for test. "
            "Five distinct UTC dates required. Pilot audio is excluded."
            if mode == PERSONAL else
            "Global: all active full plans, not just this speaker. Pilot and previously reserved "
            "speakers are excluded. Confirm unique speaker identities outside Studio.")
        self.preview = None
        self.seal.setEnabled(False)
        self.counts.setRowCount(0)
        self.exclusions.clear()
        self.status.setText("Preview checks private recordings, not the current queue filters. "
                            "It does not save a split or run recognition.")

    def _show(self, result):
        self.counts.setRowCount(3)
        for i, row in enumerate(result.counts()):
            for j, value in enumerate(row):
                self.counts.setItem(i, j, q.QTableWidgetItem(str(value)))
        skipped = ", ".join(f"{status}: {n}" for status, n in result.excluded)
        self.exclusions.setText("Excluded recordings: " + (skipped or "none"))

    def _preview(self):
        self._reset()
        try:
            if self.ledger.sealed():
                self._verify()
                return
            result = self.ledger.preview()
            self._show(result)
            result.check_ready()
        except (OSError, sqlite3.Error, ValueError) as exc:
            self.status.setText(storage_error(exc))
            return
        self.preview = result
        self.seal.setEnabled(True)
        self.status.setText(f"Preview {result.checksum[:16]}. Check coverage before sealing. "
                            "Digit counts include isolated and connected speech.")

    def _seal(self):
        if self.preview is None:
            return
        answer = q.QMessageBox.question(
            self, "Seal private partition?",
            "Confirm identity, consent and final collection scope. This reserves the speakers "
            "and writes one permanent split. Later changes may invalidate it; it cannot be replaced. "
            "No test is run. Continue?",
            defaultButton=q.QMessageBox.StandardButton.No)
        if answer != q.QMessageBox.StandardButton.Yes:
            return
        try:
            checksum = self.ledger.seal(self.preview, confirmed=True)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._reset()
            self.status.setText(storage_error(exc))
            return
        self.preview = None
        self.seal.setEnabled(False)
        self.status.setText(f"Sealed privately: {checksum[:16]}. No test data evaluated.")

    def _verify(self):
        self._reset()
        try:
            result = self.ledger.verify()
        except (OSError, sqlite3.Error, ValueError) as exc:
            self.status.setText(storage_error(exc))
            return
        self._show(result)
        self.status.setText(f"Verified {result.checksum[:16]}. Inventory and membership unchanged.")
