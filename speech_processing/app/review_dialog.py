"""Human review of one stored take. Never pass a prompt to a recognizer."""
import sqlite3

from PyQt6 import QtWidgets as q
from PyQt6.QtCore import QTimer, Qt

from ..data import audio
from ..data.corpus_plan import SPEEDS
from ..data.corpus_review import DECISIONS, PAUSES, REASONS, Review, normalize
from ..dsp.corpus_quality import RATE


def storage_error(exc):
    return (str(exc) if isinstance(exc, ValueError) else
            "Private registry unavailable. Check permissions and free space.")


def _choice(options):
    box = q.QComboBox()
    box.addItem("Select...", "")
    for value in options:
        box.addItem(value.capitalize(), value)
    return box


class ReviewDialog(q.QDialog):
    def __init__(self, archive, take, reviewer, parent=None):
        super().__init__(parent)
        self.archive = archive
        self.take = take
        self.playing = False
        self.elapsed = QTimer(self, singleShot=True)
        self.elapsed.setTimerType(Qt.TimerType.PreciseTimer)
        self.elapsed.timeout.connect(self._elapsed)
        self.setWindowTitle(f"Review | Session {take.day} / Take {take.ordinal}")
        layout = q.QVBoxLayout(self)
        self.notice = q.QLabel("Listen first. Enter what was said, not what was requested.")
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.play = q.QPushButton("Listen")
        self.stop = q.QPushButton("Stop")
        self.stop.setEnabled(False)
        self.reveal = q.QCheckBox("Compare with prompt")
        row = q.QHBoxLayout()
        for item in (self.play, self.stop, self.reveal):
            row.addWidget(item)
        layout.addLayout(row)
        self.request = q.QLabel()
        self.request.setWordWrap(True)
        layout.addWidget(self.request)
        self.literal = q.QLineEdit()
        self.literal.setMaxLength(256)
        self.literal.setPlaceholderText("Spanish digit words or numbers. No personal data.")
        self.normalized = q.QLabel()
        self.normalized.setWordWrap(True)
        self.speed = _choice(SPEEDS)
        self.pause = _choice(PAUSES)
        self.reason = _choice(REASONS)
        self.reviewer = q.QLineEdit(reviewer)
        self.reviewer.setMaxLength(7)
        self.reviewer.setPlaceholderText("Local code, e.g. R1")
        self.status = _choice(DECISIONS)
        self.status.setCurrentIndex(1)
        form = q.QFormLayout()
        form.setFieldGrowthPolicy(q.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(form)
        for label, field in (("Heard", self.literal), ("Digits", self.normalized),
                             ("Observed speed", self.speed), ("Internal pause", self.pause),
                             ("Reviewer", self.reviewer), ("Decision", self.status),
                             ("Rejection reason", self.reason)):
            form.addRow(label, field)
        self.confirm = q.QCheckBox("I listened and verified the text, speed and pause.")
        self.confirm.setEnabled(False)
        layout.addWidget(self.confirm)
        self.history = q.QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setMaximumHeight(88)
        self.history.setPlaceholderText("No previous revisions")
        layout.addWidget(self.history)
        if take.warnings:
            self.notice.setText("Acoustic warnings: " + "; ".join(take.warnings))
        if take.revision:
            for rev in archive.history(take):
                r = rev.review
                self.history.appendPlainText(
                    f"v{rev.number} | {rev.created} UTC | {r.reviewer} | {r.status} | "
                    f"{r.literal} | {r.speed} | pause: {r.pause} | {r.reason}")
            r = take.revision.review
            self.literal.setText(r.literal)
            for box, value in ((self.status, r.status), (self.speed, r.speed),
                               (self.pause, r.pause), (self.reason, r.reason)):
                box.setCurrentIndex(box.findData(value))
        self.message = q.QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        buttons = q.QDialogButtonBox(q.QDialogButtonBox.StandardButton.Cancel)
        self.save = buttons.addButton("Save revision", q.QDialogButtonBox.ButtonRole.ActionRole)
        layout.addWidget(buttons)
        for button in (self.play, self.stop, *buttons.buttons()):
            button.setAutoDefault(False)
        self.play.clicked.connect(self._play)
        self.stop.clicked.connect(self._stop)
        self.save.clicked.connect(self._save)
        buttons.rejected.connect(self.reject)
        self.reveal.toggled.connect(self._compare)
        self.literal.textChanged.connect(self._changed)
        self.reviewer.textChanged.connect(self._changed)
        for box in (self.speed, self.pause, self.status):
            box.currentIndexChanged.connect(self._changed)
        self._changed()
        self.resize(550, 550)

    def _changed(self):
        self.confirm.setChecked(False)
        self.normalized.setText(normalize(self.literal.text()) or "Not a digit sequence")
        self.reason.setEnabled(self.status.currentData() == "rejected")
        self.confirm.setVisible(self.status.currentData() == "verified")
        self._compare()

    def _compare(self):
        text = ""
        if self.reveal.isChecked():
            t = self.take
            p = self.archive.assignment.plan.sessions[t.day - 1][t.ordinal - 1]
            digits = normalize(self.literal.text())
            match = "" if not digits else ("Match" if digits == p.digits else "Different digits")
            pause = "N/A" if p.pause is None else ("yes" if p.pause else "no")
            text = f"Requested: {p.words} / {p.speed} / pause: {pause}. {match}"
        self.request.setText(text)

    def _play(self):
        self._stop()
        self.confirm.setChecked(False)
        self.confirm.setEnabled(False)
        try:
            pcm = self.archive.samples(self.take)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.message.setText(storage_error(exc))
            return
        try:
            audio.play_audio(pcm, RATE)
        except Exception:
            self.message.setText("Playback unavailable. Check the output device.")
            return
        self.message.setText("Playing. Wait for the full take before confirming.")
        self.playing = True
        self.stop.setEnabled(True)
        self.elapsed.start((len(pcm) * 1000 + RATE - 1) // RATE)

    def _elapsed(self):
        self.message.clear()
        self.confirm.setEnabled(True)

    def _stop(self):
        if self.elapsed.isActive():
            self.elapsed.stop()
            self.message.setText("Stopped early. Listen again to verify.")
        if self.playing:
            try:
                audio.stop_playback()
            except Exception:
                self.message.setText("Could not stop playback.")
            self.playing = False
            self.stop.setEnabled(False)

    def _save(self):
        review = Review(self.status.currentData(), self.reviewer.text().strip(),
                        self.literal.text(), self.speed.currentData(), self.pause.currentData(),
                        self.reason.currentData() if self.reason.isEnabled() else "")
        try:
            self.archive.append(self.take, review, confirmed=self.confirm.isChecked())
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.message.setText(storage_error(exc))
            return
        self.accept()

    def done(self, result):
        self._stop()
        super().done(result)
