"""Guided capture with explicit consent, room calibration and manual commit."""
import sqlite3
from time import monotonic

from PyQt6 import QtWidgets as q
from PyQt6.QtCore import QTimer, Qt

from ..data import audio
from ..data.corpus_mic import StudioMic
from ..dsp.corpus_quality import RATE, MAX_TAKE


class CaptureDialog(q.QDialog):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.mic = self.pcm = self.quality = None
        self.is_room = False
        self.playing = False
        self.timer = QTimer(self, interval=50)
        self.timer.timeout.connect(self._tick)
        self.setWindowTitle("Speech Corpus Studio | Guided recording")
        layout = q.QVBoxLayout(self)
        layout.setSpacing(12)
        self.heading = q.QLabel()
        self.words = q.QLabel()
        self.words.setStyleSheet("font-size: 23px; font-weight: bold; padding: 10px;")
        self.words.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.instructions = q.QLabel()
        self.consent = q.QCheckBox("I have permission to record and store voice and room audio locally.")
        self.consent.setToolTip("Saving the first take also saves the three seconds of room audio.")
        self.room = q.QLabel("Stay quiet during calibration. Saving the first take also saves "
                             "the three seconds of room audio.")
        self.meter = q.QProgressBar()
        self.report = q.QLabel()
        self.status = q.QLabel()
        for widget in (self.heading, self.words, self.instructions, self.consent,
                       self.room, self.meter, self.report, self.status):
            if isinstance(widget, q.QLabel):
                widget.setWordWrap(True)
            layout.addWidget(widget)
        self.calibrate = q.QPushButton("Calibrate (3 s)")
        self.record = q.QPushButton("Record")
        self.stop = q.QPushButton("Stop")
        self.play = q.QPushButton("Listen")
        self.retry = q.QPushButton("Discard take")
        self.save = q.QPushButton("Save and next")
        close = q.QPushButton("Close")
        for buttons in ((self.calibrate, self.record, self.stop, close),
                        (self.play, self.retry, self.save)):
            row = q.QHBoxLayout()
            for button in buttons:
                button.setAutoDefault(False)
                row.addWidget(button)
            layout.addLayout(row)
        self.consent.toggled.connect(self._consent)
        self.calibrate.clicked.connect(lambda: self._start(True))
        self.record.clicked.connect(lambda: self._start(False))
        self.stop.clicked.connect(self._finish)
        self.play.clicked.connect(self._play)
        self.retry.clicked.connect(self._discard)
        self.save.clicked.connect(self._save)
        close.clicked.connect(self.reject)
        self._prompt()
        self.resize(610, 460)

    def _prompt(self):
        s = self.session
        self.heading.setText(f"Session {s.day}   /   {s.ordinal - 1} of {len(s.rows)} saved")
        p = s.prompt
        if p:
            self.words.setText(p.words)
            pause = ("isolated digit" if p.pause is None else
                     "include an internal pause" if p.pause else "no internal pause")
            self.instructions.setText(f"{p.digits}   /   {p.speed}   /   {pause}. "
                                      "Leave a short quiet margin before and after speaking.")
        else:
            self.words.setText("Session complete")
            self.instructions.clear()
        self._controls()

    def _controls(self):
        idle = self.mic is None
        pending = self.pcm is not None
        ready = idle and self.consent.isChecked() and self.session.prompt is not None
        self.consent.setEnabled(idle and self.session.prompt is not None)
        self.calibrate.setEnabled(ready and not pending)
        self.record.setEnabled(ready and not pending and self.session.background is not None)
        self.stop.setEnabled(not idle and not self.is_room)
        self.play.setEnabled(ready and pending)
        self.retry.setEnabled(ready and pending)
        self.save.setEnabled(bool(ready and pending and self.quality.active_samples))

    def _error(self, exc):
        self.status.setText(str(exc) if isinstance(exc, (ValueError, audio.AudioIOError))
                            else "Private storage unavailable. Check permissions and free space.")
        self._controls()

    def _consent(self, agreed):
        if not agreed:
            self._discard()
            self.session.revoke()
            self.room.setText("Permission cleared. Recalibrate before recording.")
            self.status.clear()
        else:
            try:
                self.session.authorize(consent=True)
                self._prompt()
            except (ValueError, OSError, sqlite3.Error) as exc:
                self.consent.setChecked(False)
                self._error(exc)
        self._controls()

    def _start(self, room):
        self._silence()
        try:
            self.session.check()
            if room:
                self.session.reset_room()
                self.room.setText("Remain quiet for three seconds.")
            self.is_room = room
            self.mic = StudioMic(room)
            self.mic.start()
        except (ValueError, OSError, sqlite3.Error, audio.AudioIOError) as exc:
            self.mic = None
            self._error(exc)
            return
        self.deadline = monotonic() + self.mic.samples.size / RATE + 2
        self.status.setText("Measuring background..." if room else "Recording. Click Stop when finished.")
        self.meter.setRange(0, self.mic.samples.size)
        self.meter.setValue(0)
        self.timer.start()
        self._controls()

    def _tick(self):
        mic = self.mic
        if mic is None:
            return
        self.meter.setValue(mic.count)
        self.meter.setFormat(f"{mic.count/RATE:.1f} / {mic.samples.size/RATE:.0f} s"
                             f"    Peak {mic.recent_peak():.1f} dBFS")
        if monotonic() > self.deadline and not mic.full:
            mic.failed = True
        if mic.full or mic.failed:
            self._finish()

    def _finish(self):
        self.timer.stop()
        mic, self.mic = self.mic, None
        try:
            pcm = mic.finish()
            self.meter.setValue(pcm.size)
            self.meter.setFormat(f"{pcm.size/RATE:.2f} s captured")
            if self.is_room:
                self.session.set_room(pcm)
                bg = self.session.background
                self.room.setText(f"Room {bg.rms_dbfs:.1f} dBFS RMS. "
                                  f"Activity opens at {bg.open_dbfs:.1f}, closes at "
                                  f"{bg.close_dbfs:.1f} dBFS. " + "; ".join(bg.warnings))
                self.status.setText(f"Ready. Up to {MAX_TAKE // RATE} seconds per take.")
            else:
                result = self.session.assess(pcm)
                self.pcm, self.quality = pcm, result
                contrast = "n/a" if result.contrast_db is None else f"{result.contrast_db:.1f} dB"
                self.report.setText(
                    f"{pcm.size/RATE:.2f} s   /   RMS {result.rms_dbfs:.1f} dBFS   /   "
                    f"Peak {result.peak_dbfs:.1f} dBFS   /   {result.clipped} clipped samples\n"
                    f"Activity {result.active_samples/pcm.size:.1%}   /   Contrast {contrast}\n"
                    + ("; ".join(result.warnings) or "No acoustic warnings."))
                self.status.setText("Review before saving." if result.active_samples else
                                    "Discard and retry. No activity detected.")
        except (ValueError, OSError, sqlite3.Error, audio.AudioIOError) as exc:
            self._error(exc)
        self._controls()

    def _play(self):
        try:
            audio.play_audio(self.pcm, RATE)
            self.playing = True
        except Exception:
            self.status.setText("Playback unavailable. Take still in memory.")

    def _silence(self):
        if self.playing:
            try:
                audio.stop_playback()
            except Exception:
                pass
            self.playing = False

    def _discard(self):
        self._silence()
        self.pcm = self.quality = None
        self.report.clear()
        self.status.clear()
        self.meter.reset()
        self._controls()

    def _save(self):
        self._silence()
        warnings = self.session.background.warnings + self.quality.warnings
        if warnings and q.QMessageBox.question(
            self, "Review warnings", "; ".join(warnings) + ". Save anyway?",
            defaultButton=q.QMessageBox.StandardButton.No
        ) != q.QMessageBox.StandardButton.Yes:
            return
        try:
            self.session.save(self.pcm, accept_warnings=True)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self._error(exc)
            return
        self._discard()
        self._prompt()
        self.status.setText("Saved privately. No transcription assigned.")

    def done(self, result):
        self.timer.stop()
        if self.mic is not None:
            self.mic.cancel()
            self.mic = None
        self._discard()
        self.session.revoke()
        super().done(result)
