"""Optional five-position workflow. Never start capture or export on entry."""
import sqlite3
from uuid import uuid4

from PyQt6 import QtWidgets as q

from ..data import corpus_pilot as pilot
from ..data.corpus_capture import CaptureSession


class PilotDialog(q.QDialog):
    def __init__(self, store, assignment, parent=None):
        super().__init__(parent)
        self.store, self.assignment = store, assignment
        self.setWindowTitle("Pilot 5 | Local development only")
        layout = q.QVBoxLayout(self)
        note = q.QLabel("Session 1, positions 1 to 5 only. No replacements. "
                        "Close this panel to listen and verify all five in Explore and review. "
                        "Recording permission does not authorize an exchange.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.capture = q.QPushButton("Guided recording (stop at 5)")
        self.allow = q.QPushButton("Authorize both engines...")
        self.revoke = q.QPushButton("Revoke permission...")
        self.export = q.QPushButton("Export privately...")
        for button, action in ((self.capture, self._capture), (self.allow, self._allow),
                               (self.revoke, self._revoke), (self.export, self._export)):
            button.setAutoDefault(False)
            button.clicked.connect(lambda checked, fn=action: self._run(fn))
            layout.addWidget(button)
        self.status = q.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.details = q.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(110)
        self.details.hide()
        layout.addWidget(self.details)
        close = q.QDialogButtonBox(q.QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)
        self.resize(470, 360)
        self._run(self._progress)

    def _run(self, action):
        self.details.clear()
        self.details.hide()
        try:
            action()
        except (OSError, sqlite3.Error, ValueError, TypeError):
            self.status.setText("Not completed. Check the five original takes, latest verified "
                                "reviews, current permission and private storage. "
                                "Revoke an old permission before renewing it.")

    def _confirm(self, text):
        return q.QMessageBox.question(
            self, "Private pilot", text, defaultButton=q.QMessageBox.StandardButton.No
        ) == q.QMessageBox.StandardButton.Yes

    def _session(self):
        return CaptureSession(self.store, self.assignment, 1, pilot5=True)

    def _progress(self):
        session = self._session()
        self.capture.setEnabled(session.prompt is not None)
        self.status.setText(f"{session.ordinal-1}/5 saved. Review and permission checked separately.")

    def _capture(self):
        from .capture_dialog import CaptureDialog

        session = self._session()
        if session.prompt is not None:
            dialog = CaptureDialog(session, self)
            dialog.exec()
            dialog.deleteLater()
        self._progress()

    def _allow(self):
        snapshot = pilot.preview(self.store, self.assignment)
        if self._confirm("The participant explicitly authorizes private export and local use "
                         "by both Speech Processing and HTK-Digits of the five original WAVs, "
                         "pseudonymous metadata and current verified transcripts for development "
                         "only, until revoked. No publication, training or test. Confirm?"):
            pilot.grant(self.store, self.assignment, snapshot, confirmed=True)
            self.status.setText("Permission recorded for these revisions only. Nothing exported.")

    def _revoke(self):
        if self._confirm("Block further use of this plan's pilot packages? "
                         "Existing files will not be erased."):
            pilot.revoke(self.store, self.assignment)
            self.status.setText("Permission revoked. Stop use of existing files.")

    def _export(self):
        from experiments.corpus_pilot5 import export

        if not self._confirm("Write a new private snapshot in local Studio storage? "
                             "Keep the folder and its SHA-256 private. No engine will run."):
            return
        destination = self.store.root.absolute()/("pilot5-"+uuid4().hex)
        pin = export(self.store, self.assignment, destination, confirmed=True)
        self.status.setText("Private folder and descriptor SHA-256. Do not publish or log.")
        self.details.setPlainText(str(destination)+"\n"+pin)
        self.details.show()
