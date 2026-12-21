"""Synthetic PCM only. Never open the real microphone or a participant registry."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from speech_processing.data.corpus_capture import CaptureSession
from speech_processing.data.corpus_plan import design
from speech_processing.data.corpus_store import CorpusStore
from speech_processing.dsp.corpus_quality import (
    RATE, CALIBRATION, MAX_TAKE, FRAME, activity, calibrate, inspect_take,
)


def room():
    return np.tile(np.array([32, -32], dtype=np.int16), CALIBRATION // 2)


def take():
    x = np.zeros(RATE, dtype=np.int16)
    x[10*FRAME:40*FRAME] = np.tile([8192, -8192], 15*FRAME)
    return x


class EnergyTests(unittest.TestCase):
    def test_calibration_and_hysteresis_reset(self):
        bg = calibrate(room())
        self.assertAlmostEqual(bg.rms_dbfs, -60.20599913)
        self.assertAlmostEqual(bg.open_dbfs, bg.rms_dbfs + 10)
        self.assertAlmostEqual(bg.close_dbfs, bg.open_dbfs - 4)
        self.assertEqual(list(activity([-53, -49, -53, -55, -53, -50], bg)),
                         [False, True, True, False, False, True])
        self.assertEqual(list(activity([-53], bg)), [False])
        self.assertEqual(calibrate(room() // 32).open_dbfs, -55)
        self.assertTrue(calibrate(room() * 20).warnings)
        noisy = room()
        noisy[:FRAME] = 2000
        self.assertIn("Uneven", calibrate(noisy).warnings[0])

    def test_bad_room_and_invalid_buffers(self):
        for x in (room()[:-1], room()*0, room()*200, room().astype(float),
                  room()[:, None], room()[:0]):
            with self.assertRaises(ValueError):
                calibrate(x)
        with self.assertRaises(ValueError):
            inspect_take(np.zeros(MAX_TAKE + 1, dtype=np.int16), calibrate(room()))

    def test_known_levels_and_boundaries(self):
        result = inspect_take(take(), calibrate(room()))
        self.assertEqual(result.warnings, ())
        self.assertEqual((result.first_sample, result.end_exclusive, result.active_samples),
                         (3200, 12800, 9600))
        self.assertAlmostEqual(result.peak_dbfs, -12.04119983)
        self.assertAlmostEqual(result.rms_dbfs, 10*np.log10(.6 / 16))
        self.assertAlmostEqual(result.contrast_db, 20*np.log10(8192 / 32))

    def test_same_level_burst_relative_to_three_room_levels(self):
        for scale, detected in [(1, True), (4, True), (16, False)]:
            bg = calibrate(room() * scale)
            x = room()[:RATE] * scale
            x[10*FRAME:40*FRAME] = 1024
            result = inspect_take(x, bg)
            self.assertEqual(result.active_samples, 30*FRAME if detected else 0)

    def test_edges_clipping_silence_and_short_final_frame(self):
        bg = calibrate(room())
        x = np.full(FRAME + 7, 128, dtype=np.int16)
        r = inspect_take(x, bg)
        self.assertEqual(r.active_samples, len(x))
        self.assertEqual(r.end_exclusive, len(x))
        for flag in ("Activity near start", "Activity near end", "Very short activity",
                     "Low peak level", "Low contrast to background"):
            self.assertIn(flag, r.warnings)
        x[:2] = [-32768, 32767]
        self.assertEqual(inspect_take(x, bg).clipped, 2)
        silent = inspect_take(np.zeros(MAX_TAKE, dtype=np.int16), bg)
        self.assertEqual(silent.active_samples, 0)
        self.assertIsNone(silent.contrast_db)
        self.assertIn("Time limit reached", silent.warnings)


class RecordingFixture(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "studio"
        self.store = CorpusStore(root)
        self.speaker = self.store.enroll(adult=True, consent=True)
        self.store.assign(self.speaker, design())
        self.assignment, = self.store.assignments(self.speaker)
        self.session = self.open_session()

    def open_session(self):
        return CaptureSession(self.store, self.assignment, 1)

    def ready(self, session):
        session.authorize(consent=True)
        session.set_room(room())


class RecordingTests(RecordingFixture):
    def test_authorization_calibration_and_withdrawal(self):
        s = self.session
        with self.assertRaises(ValueError):
            s.authorize(consent=1)
        with self.assertRaises(ValueError):
            s.set_room(room())
        s.authorize(consent=True)
        with self.assertRaises(ValueError):
            s.save(take())
        s.set_room(room())
        s.revoke()
        with self.assertRaises(ValueError):
            s.save(take())
        self.ready(s)
        self.store.withdraw(self.speaker)
        for action in (self.open_session, s.check, lambda: s.save(take())):
            with self.assertRaises(ValueError):
                action()
        with self.store._connect() as db:
            self.assertFalse(db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'studio_%'").fetchall())

    def test_preserve_original_wav_and_resume_without_reusing_consent(self):
        self.ready(self.session)
        x = take()
        self.session.save(x)
        self.session.save(x)
        resumed = self.open_session()
        self.assertEqual(resumed.prompt, self.assignment.plan.sessions[0][2])
        self.assertIsNone(resumed.authorized)
        self.assertIsNone(resumed.background)
        self.ready(resumed)
        resumed.save(x)
        with self.store._connect() as db:
            runs = db.execute("SELECT room_wav,room_sha256 FROM studio_runs_v1").fetchall()
            takes = db.execute("SELECT wav,sha256,quality FROM studio_takes_v1 ORDER BY ordinal").fetchall()
        self.assertEqual((len(runs), len(takes)), (2, 3))
        self.assertEqual(json.loads(takes[0][2])["active_samples"], 9600)
        for record, original in ((runs[0], room()), (takes[0], x)):
            data, digest = record[:2]
            self.assertEqual(sha256(data).hexdigest(), digest)
            with wave.open(BytesIO(data), "rb") as wav:
                self.assertEqual(wav.getparams()[:4], (1, 2, RATE, len(original)))
                self.assertEqual(wav.readframes(len(original)), original.astype("<i2").tobytes())
        self.assertEqual(self.store.assignments(self.speaker), [self.assignment])

    def test_warnings_require_review_but_silence_is_blocked(self):
        s = self.session
        self.ready(s)
        with self.assertRaises(ValueError):
            s.save(take()*0, accept_warnings=True)
        x = take()
        x[0] = -32768
        with self.assertRaises(ValueError):
            s.save(x)
        self.assertEqual(s.ordinal, 1)
        s.save(x, accept_warnings=True)
        self.assertEqual(s.ordinal, 2)

    def test_stale_writer_and_failed_insert_never_advance_or_leave_room(self):
        a, b = self.session, self.open_session()
        self.ready(a)
        self.ready(b)
        a.save(take())
        with self.assertRaises(ValueError):
            b.save(take())
        self.assertEqual(b.ordinal, 1)
        a.set_room(room())
        with self.store._connect() as db:
            db.execute("""CREATE TRIGGER simulated_failure BEFORE INSERT ON studio_takes_v1
                          BEGIN SELECT RAISE(ABORT, 'failed'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            a.save(take())
        with self.store._connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM studio_runs_v1").fetchone()[0], 1)
        self.assertEqual(a.ordinal, 2)
        self.assertEqual(self.open_session().ordinal, 2)

    def test_planned_days_do_not_share_progress_or_overrun(self):
        self.store.assign(self.speaker, design(500))
        full = self.store.assignments(self.speaker)[1]
        first = CaptureSession(self.store, full, 1)
        self.ready(first)
        first.save(take())
        self.assertEqual(CaptureSession(self.store, full, 2).ordinal, 1)
        self.assertEqual(self.open_session().ordinal, 1)
        with self.assertRaises(ValueError):
            CaptureSession(self.store, full, 0)
        self.ready(self.session)
        for _ in range(50):
            self.session.save(take())
        self.assertIsNone(self.open_session().prompt)
        with self.assertRaises(ValueError):
            self.session.save(take())


class GuidedDialogTests(RecordingFixture):
    def setUp(self):
        super().setUp()
        from PyQt6 import QtWidgets as q
        from speech_processing.app.capture_dialog import CaptureDialog
        self.app = q.QApplication.instance() or q.QApplication([])
        self.backend = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        self.dialog = CaptureDialog(self.session)
        self.addCleanup(self.dialog.close)
        self.dialog.show()

    def feed(self, pcm, status=False):
        callback = self.backend.return_value.InputStream.call_args.kwargs["callback"]
        callback(pcm[:, None], len(pcm), None, status)
        self.dialog._tick()

    def calibrated(self):
        w = self.dialog
        w.consent.click()
        w.calibrate.click()
        self.feed(np.concatenate([room(), take()]))
        self.assertTrue(w.record.isEnabled())

    def test_consent_review_discard_progress_and_close(self):
        w = self.dialog
        self.assertFalse(w.calibrate.isEnabled())
        self.assertFalse(w.record.isEnabled())
        self.backend.assert_not_called()
        self.calibrated()
        w.record.click()
        self.feed(take()*0)
        w.stop.click()
        self.assertFalse(w.save.isEnabled())
        w.retry.click()
        w.record.click()
        self.feed(take())
        w.stop.click()
        w.play.click()
        self.backend.return_value.play.assert_called_once()
        w.save.click()
        self.assertEqual(self.open_session().ordinal, 2)
        self.assertEqual(w.words.text(), self.session.prompt.words)
        w.record.click()
        stream = self.backend.return_value.InputStream.return_value
        stream.close.reset_mock()
        w.close()
        stream.close.assert_called_once()
        self.assertIsNone(self.session.authorized)
        self.assertFalse(w.timer.isActive())

    def test_stream_failures_and_timeout(self):
        w = self.dialog
        w.consent.click()
        stream = self.backend.return_value.InputStream.return_value
        stream.start.side_effect = RuntimeError("device unavailable")
        w.calibrate.click()
        stream.close.assert_called_once()
        self.assertFalse(w.record.isEnabled())
        stream.start.side_effect = None
        w.calibrate.click()
        w.deadline = 0
        w._tick()
        self.assertIsNone(w.mic)
        w.calibrate.click()
        self.feed(room())
        w.record.click()
        self.feed(take(), status=True)
        self.assertFalse(w.save.isEnabled())
        self.assertIsNone(w.pcm)
        self.assertTrue(w.record.isEnabled())
        w.record.click()
        self.feed(take())
        w.stop.click()
        w.consent.click()
        self.assertIsNone(w.pcm)
        self.assertIsNone(self.session.room)
        self.assertEqual(self.open_session().ordinal, 1)

    def test_warnings_require_explicit_yes_and_limit_stops_input(self):
        from PyQt6.QtWidgets import QMessageBox
        self.calibrated()
        w = self.dialog
        w.record.click()
        self.feed(np.full(MAX_TAKE + FRAME, -32768, dtype=np.int16))
        self.assertEqual(len(w.pcm), MAX_TAKE)
        self.assertIsNone(w.mic)
        self.assertIn("Time limit reached", w.report.text())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            w.save.click()
        self.assertTrue(w.save.isEnabled())
        self.assertEqual(self.open_session().ordinal, 1)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            w.save.click()
        self.assertEqual(self.open_session().ordinal, 2)
