"""Per-assignment review queue and measured corpus coverage."""
import sqlite3

from PyQt6 import QtWidgets as q
from PyQt6.QtCore import Qt

from ..data.corpus_archive import ReviewArchive
from ..data.corpus_plan import SPEEDS
from ..data.corpus_review import Coverage, DECISIONS, PAUSES
from .review_dialog import ReviewDialog, storage_error


def _table(headers):
    table = q.QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels([str(header) for header in headers])
    table.setEditTriggers(q.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(q.QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(q.QAbstractItemView.SelectionMode.SingleSelection)
    table.setAlternatingRowColors(True)
    table.verticalHeader().hide()
    header = table.horizontalHeader()
    header.setSectionResizeMode(q.QHeaderView.ResizeMode.ResizeToContents)
    header.setStretchLastSection(True)
    return table


def _fill(table, rows):
    table.clearSelection()
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            table.setItem(i, j, q.QTableWidgetItem(str(text)))


class CorpusExplorer(q.QDialog):
    def __init__(self, store, assignment, day, parent=None):
        super().__init__(parent)
        self.archive = ReviewArchive(store, assignment)
        self.reviewer = ""
        self.setWindowTitle("Speech Corpus Studio | Explore and review")
        layout = q.QVBoxLayout(self)
        label = q.QLabel(f"Speaker {assignment.speaker[:12]}   /   "
                         f"{assignment.plan.size} prompts   /   Seed {assignment.plan.seed}")
        label.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(label)
        bar = q.QHBoxLayout()
        layout.addLayout(bar)
        self.day = q.QComboBox()
        self.day.addItem("All sessions", 0)
        for i in range(len(assignment.plan.sessions)):
            self.day.addItem(f"Session {i+1}", i+1)
        self.day.setCurrentIndex(day)
        refresh = q.QPushButton("Refresh")
        self.partitions = q.QPushButton("Partitions...")
        self.partitions.clicked.connect(self._partitions)
        bar.addWidget(self.day)
        bar.addStretch()
        bar.addWidget(self.partitions)
        bar.addWidget(refresh)
        self.summary = q.QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        tabs = q.QTabWidget()
        layout.addWidget(tabs, 1)
        queue = q.QWidget()
        tabs.addTab(queue, "Recordings")
        queue_layout = q.QVBoxLayout(queue)
        filters = q.QHBoxLayout()
        queue_layout.addLayout(filters)
        self.state = q.QComboBox()
        self.state.addItem("All decisions", "")
        for name in ("pending", *DECISIONS):
            self.state.addItem(name.capitalize(), name)
        self.flagged = q.QCheckBox("Warnings only")
        self.different = q.QCheckBox("Different digits")
        self.search = q.QLineEdit()
        self.search.setPlaceholderText("Heard digits")
        self.search.setMaxLength(32)
        for widget in (self.state, self.flagged, self.different, self.search):
            filters.addWidget(widget)
        self.table = _table(["Session", "Take", "Decision", "Heard", "Speed", "Pause",
                             "Review", "Warnings / reason"])
        queue_layout.addWidget(self.table)
        actions = q.QHBoxLayout()
        self.matches = q.QLabel()
        self.matches.setWordWrap(True)
        self.edit = q.QPushButton("Review selected...")
        actions.addWidget(self.matches)
        actions.addStretch()
        actions.addWidget(self.edit)
        queue_layout.addLayout(actions)
        coverage = q.QWidget()
        tabs.addTab(coverage, "Verified coverage")
        panel = q.QVBoxLayout(coverage)
        self.counts = q.QLabel()
        self.counts.setWordWrap(True)
        panel.addWidget(self.counts)
        self.pairs = _table(["From / to", *range(10), "Digit count"])
        self.pairs.verticalHeader().setDefaultSectionSize(22)
        header = self.pairs.horizontalHeader()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(36)
        for column in range(1, 11):
            header.setSectionResizeMode(column, q.QHeaderView.ResizeMode.Stretch)
        panel.addWidget(self.pairs, 1)
        self.conditions = _table(["Observed speed", "Pause", "No pause", "Single digit"])
        self.conditions.setMaximumHeight(123)
        panel.addWidget(self.conditions)
        close = q.QDialogButtonBox(q.QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)
        self.day.currentIndexChanged.connect(self._reload)
        refresh.clicked.connect(self._reload)
        self.state.currentIndexChanged.connect(self._filter)
        self.flagged.toggled.connect(self._filter)
        self.different.toggled.connect(self._filter)
        self.search.textChanged.connect(self._filter)
        self.table.itemSelectionChanged.connect(self._selection)
        self.table.cellDoubleClicked.connect(self._review)
        self.edit.clicked.connect(self._review)
        self._reload()
        screen = self.screen().availableGeometry()
        self.resize(min(screen.width() - 48, 830), min(screen.height() - 80, 660))

    def _partitions(self):
        from .partition_dialog import PartitionDialog

        dialog = PartitionDialog(self.archive.store, self.archive.assignment, self)
        dialog.exec()
        dialog.deleteLater()

    def _reload(self):
        plan = self.archive.assignment.plan
        day = self.day.currentData()
        total = len(plan.sessions[day - 1]) if day else plan.size
        try:
            self.scope = [t for t in self.archive.list_takes() if not day or t.day == day]
            stats = Coverage(self.archive.assignment, self.scope)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.scope = []
            self._filter()
            self.summary.setText(storage_error(exc))
            self.counts.clear()
            self.pairs.setRowCount(0)
            self.conditions.setRowCount(0)
            self.partitions.setEnabled(False)
            return
        self.partitions.setEnabled(True)
        breakdown = " / ".join(f"{stats.statuses[s]} {s}" for s in ("pending", *DECISIONS))
        reasons = ", ".join(f"{key}: {n}" for key, n in sorted(stats.reasons.items()))
        self.summary.setText(f"{len(self.scope)}/{total} recorded: {breakdown}. "
                             f"{stats.flagged} with warnings."
                             + (f" Rejections: {reasons}." if reasons else ""))
        self.counts.setText(
            f"Verified only: {stats.digits.total()} digits, {len(stats.pairs)}/100 distinct pairs, "
            f"{len(stats.sessions)} sessions. Takes with repeats: {stats.repeated}. "
            f"Different from prompt: {stats.mismatches}. Pairs never cross recordings.")
        _fill(self.pairs, [[i, *(stats.pairs[f"{i}{j}"] for j in range(10)),
                             stats.digits[str(i)]] for i in range(10)])
        _fill(self.conditions, [[s, *(stats.conditions[s, p] for p in PAUSES)] for s in SPEEDS])
        self._filter()

    def _filter(self):
        status = self.state.currentData()
        self.visible_takes = []
        rows = []
        for t in self.scope:
            if (status and t.status != status) or (self.flagged.isChecked() and not t.warnings):
                continue
            r = t.revision.review if t.revision else None
            heard = r.digits if r else None
            if self.search.text().strip() not in (heard or ""):
                continue
            if self.different.isChecked():
                p = self.archive.assignment.plan.sessions[t.day - 1][t.ordinal - 1]
                if not heard or heard == p.digits:
                    continue
            self.visible_takes.append(t)
            notes = list(t.warnings)
            if r and r.reason:
                notes.insert(0, r.reason)
            rows.append((t.day, t.ordinal, t.status, heard or "", r.speed if r else "",
                         r.pause if r else "", f"v{t.revision.number}" if r else "",
                         "; ".join(notes)))
        _fill(self.table, rows)
        self.matches.setText(f"{len(rows)} shown. Filters apply to recordings only.")
        if rows:
            self.table.selectRow(0)
        self._selection()

    def _selection(self):
        self.edit.setEnabled(bool(self.table.selectedItems()))

    def _review(self):
        if not self.table.selectedItems():
            return
        index = self.table.currentRow()
        take = self.visible_takes[index]
        try:
            dialog = ReviewDialog(self.archive, take, self.reviewer, self)
            saved = dialog.exec()
            if saved:
                self.reviewer = dialog.reviewer.text().strip()
            dialog.deleteLater()
        except (OSError, ValueError, sqlite3.Error) as exc:
            q.QMessageBox.warning(self, "Review unavailable", storage_error(exc))
        self._reload()
        if self.visible_takes:
            self.table.selectRow(min(index, len(self.visible_takes) - 1))
