"""Plan personal digit collections without touching shared audio or recognition."""
from collections import Counter
import sqlite3

from PyQt6 import QtWidgets as q
from PyQt6.QtCore import Qt

from ..data.corpus_plan import MAX_SEED, SPEEDS, design
from ..data.corpus_store import CorpusStore


class CorpusDialog(q.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Speech Corpus Studio | Spanish digits")
        self.store = CorpusStore()
        self.plan = None
        self.setStyleSheet("""
            QLabel#title {font-size: 19px; font-weight: bold;}
            QPushButton {padding: 5px 10px;}
            QPushButton#assign:enabled {background: #244ba1; color: white; border-radius: 4px;}
            QTableWidget {selection-background-color: #274d98; selection-color: white;}
        """)
        layout = q.QVBoxLayout(self)
        layout.addWidget(q.QLabel("Spanish digits  /  Session planner", objectName="title"))
        note = q.QLabel("Private on this device. Prompts are instructions, not transcripts. "
                        "Guided recording requires separate consent. No training or evaluation.")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.speaker = q.QComboBox()
        self.enroll = q.QPushButton("Add speaker")
        self.withdraw = q.QPushButton("Withdraw")
        self.saved = q.QComboBox()
        self.preset = q.QComboBox()
        self.preset.addItem("Pilot: 1 x 50", 50)
        self.preset.addItem("Full: 5 x 100", 500)
        self.seed = q.QSpinBox()
        self.seed.setRange(0, MAX_SEED)
        self.seed.setValue(42)
        self.day = q.QComboBox()
        self.assign = q.QPushButton("Save plan", objectName="assign")
        self.summary = q.QLabel()
        self.summary.setWordWrap(True)
        form = q.QFormLayout()
        form.setRowWrapPolicy(q.QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(q.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(form)
        for title, widgets in (
            ("Speaker", (self.speaker, self.enroll, self.withdraw)),
            ("Plan", (self.saved,)),
            ("Design", (self.preset, q.QLabel("Seed"), self.seed, self.assign)),
            ("Session", (self.day, self.summary)),
        ):
            row = q.QHBoxLayout()
            for i, widget in enumerate(widgets):
                row.addWidget(widget, int(i == 0 and title != "Session" or widget is self.summary))
            form.addRow(title, row)
        self.table = q.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Type", "Digits", "Read in Spanish", "Speed", "Pause"])
        self.table.setEditTriggers(q.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(q.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(q.QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table, 1)
        self.status = q.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        close = q.QDialogButtonBox(q.QDialogButtonBox.StandardButton.Close)
        self.capture = close.addButton("Guided recording...", q.QDialogButtonBox.ButtonRole.ActionRole)
        self.capture.clicked.connect(self._capture)
        self.explore = close.addButton("Explore and review...", q.QDialogButtonBox.ButtonRole.ActionRole)
        self.explore.clicked.connect(self._explore)
        self.pilot = close.addButton("Pilot 5...", q.QDialogButtonBox.ButtonRole.ActionRole)
        self.pilot.setToolTip("Local dev only: saved 50-prompt plan, seed 42, session 1.")
        self.pilot.clicked.connect(self._pilot)
        close.rejected.connect(self.reject)
        layout.addWidget(close)

        self.speaker.currentIndexChanged.connect(self._load_plans)
        self.saved.currentIndexChanged.connect(self._preview)
        self.preset.currentIndexChanged.connect(self._preview)
        self.seed.valueChanged.connect(self._preview)
        self.day.currentIndexChanged.connect(self._render)
        self.enroll.clicked.connect(self._enroll)
        self.withdraw.clicked.connect(self._withdraw)
        self.assign.clicked.connect(self._assign)
        self._reload()
        screen = self.screen().availableGeometry()
        self.resize(min(850, screen.width() - 48), min(650, screen.height() - 80))

    def _error(self, exc):
        self.status.setText(str(exc) if isinstance(exc, ValueError) else
                            "Cannot access the private registry. Check storage and permissions.")

    def _reload(self, selected=None):
        self.speaker.blockSignals(True)
        self.speaker.clear()
        self.speaker.addItem("Preview only", None)
        try:
            for item in self.store.speakers():
                label = item.id[:12] + (" (withdrawn)" if item.withdrawn else "")
                self.speaker.addItem(label, item)
                if item.id == selected:
                    self.speaker.setCurrentIndex(self.speaker.count() - 1)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._error(exc)
        finally:
            self.speaker.blockSignals(False)
        self._load_plans()

    def _load_plans(self, _index=None, *, selected=None):
        person = self.speaker.currentData()
        self.withdraw.setEnabled(bool(person and not person.withdrawn))
        self.saved.blockSignals(True)
        self.saved.clear()
        self.saved.addItem("New design", None)
        self.readable = True
        try:
            if person:
                for item in self.store.assignments(person.id):
                    label = f"{item.plan.size} prompts / seed {item.plan.seed} / {item.created} UTC"
                    self.saved.addItem(label, item)
                    if item.id == selected:
                        self.saved.setCurrentIndex(self.saved.count() - 1)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self.readable = False
            self._error(exc)
        finally:
            self.saved.blockSignals(False)
        self._preview()

    def _preview(self):
        saved = self.saved.currentData()
        person = self.speaker.currentData()
        self.assign.setEnabled(bool(self.readable and person and not person.withdrawn and not saved))
        self.capture.setEnabled(bool(self.readable and person and not person.withdrawn and saved))
        self.explore.setEnabled(self.capture.isEnabled())
        self.pilot.setEnabled(bool(self.capture.isEnabled() and saved.plan == design(50, 42)))
        self.preset.setEnabled(not saved)
        self.seed.setEnabled(not saved)
        if saved:
            self.plan = saved.plan
            for widget, value in ((self.preset, self.preset.findData(self.plan.size)),
                                  (self.seed, self.plan.seed)):
                widget.blockSignals(True)
                if widget is self.preset:
                    widget.setCurrentIndex(value)
                else:
                    widget.setValue(value)
                widget.blockSignals(False)
        else:
            self.plan = design(self.preset.currentData(), self.seed.value())
        self.day.clear()
        self.day.addItems([f"{i + 1} of {len(self.plan.sessions)}"
                           for i in range(len(self.plan.sessions))])

    def _render(self, index):
        if index < 0:
            return
        rows = self.plan.sessions[index]
        counts = Counter(p.speed for p in rows)
        pauses = sum(p.pause is True for p in rows)
        connected = sum(p.pause is not None for p in rows)
        speeds = " / ".join(f"{counts[s]} {s}" for s in SPEEDS)
        self.summary.setText(f"{len(rows)} prompts: {speeds}. "
                             f"Pause requested on {pauses}/{connected} sequences.")
        self.table.setRowCount(len(rows))
        for i, prompt in enumerate(rows):
            pause = "N/A" if prompt.pause is None else ("Yes" if prompt.pause else "No")
            for j, value in enumerate((prompt.kind, prompt.digits, prompt.words, prompt.speed, pause)):
                self.table.setItem(i, j, q.QTableWidgetItem(value))
        self.table.clearSelection()
        self.table.scrollToTop()

    def _explore(self):
        from .corpus_explorer import CorpusExplorer

        dialog = CorpusExplorer(self.store, self.saved.currentData(), self.day.currentIndex() + 1, self)
        dialog.exec()
        dialog.deleteLater()

    def _pilot(self):
        from .pilot_dialog import PilotDialog

        dialog = PilotDialog(self.store, self.saved.currentData(), self)
        dialog.exec()
        dialog.deleteLater()

    def _capture(self):
        from ..data.corpus_capture import CaptureSession
        from .capture_dialog import CaptureDialog

        try:
            session = CaptureSession(self.store, self.saved.currentData(), self.day.currentIndex() + 1)
            if session.prompt is None:
                self.status.setText("All prompts saved for this session.")
                return
            dialog = CaptureDialog(session, self)
            dialog.exec()
            dialog.deleteLater()
            self.status.setText(f"Session {session.day}: {session.ordinal - 1}/{len(session.rows)} saved.")
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._error(exc)

    def _confirm(self, message):
        return q.QMessageBox.question(self, "Speech Corpus Studio", message,
                                      defaultButton=q.QMessageBox.StandardButton.No
                                      ) == q.QMessageBox.StandardButton.Yes

    def _enroll(self):
        if not self._confirm("I confirm the participant is an adult and voluntarily agrees "
                             "to local registration for this study. Create a private speaker ID? "
                             "This does not authorize recording or sharing."):
            return
        try:
            speaker = self.store.enroll(adult=True, consent=True)
            self.status.setText("Speaker registered. Choose a design and save the plan.")
            self._reload(speaker)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._error(exc)

    def _withdraw(self):
        speaker = self.speaker.currentData().id
        if not self._confirm(f"Withdraw {speaker[:12]} permanently? "
                             "Existing plans and recordings remain private. "
                             "New plans and captures will be blocked."):
            return
        try:
            self.store.withdraw(speaker)
            self.status.setText("Speaker withdrawn.")
            self._reload(speaker)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._error(exc)

    def _assign(self):
        try:
            key = self.store.assign(self.speaker.currentData().id, self.plan)
            self.status.setText("Plan saved. Choose New design to create a different plan.")
            self._load_plans(selected=key)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._error(exc)
