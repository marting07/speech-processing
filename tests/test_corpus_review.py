"""Review and coverage tests use synthetic PCM and isolated temporary registries."""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from speech_processing.data.corpus_archive import ReviewArchive
from speech_processing.data.corpus_capture import CaptureSession
from speech_processing.data.corpus_plan import design
from speech_processing.data.corpus_review import Coverage, Review, normalize
from speech_processing.data.corpus_store import CorpusStore

VERIFIED = Review("verified", "R1", "cero seis seis tres", "slow", "yes")


class TranscriptTests(unittest.TestCase):
    def test_normalization_preserves_leading_zero_and_repeats(self):
        self.assertEqual(normalize("  CERO   seis 06 TRES  "), "06063")
        self.assertEqual(normalize("000"), "000")
        self.assertEqual(normalize("cero uno dos tres cuatro cinco seis siete ocho nueve"),
                         "0123456789")
        for text in ("", "  ", "seis, tres", "seis eh tres", "dos tres!", "３", "-9"):
            self.assertIsNone(normalize(text))

    def test_pending_draft_and_rejection_are_not_verification(self):
        Review("draft", "R2", "seis [unclear]").validate()
        Review("rejected", "R3", reason="noise").validate()
        replace(VERIFIED, literal="cero", pause="n/a").validate()
        for fields in (dict(status="pending"), dict(reviewer="name"), dict(literal=""),
                       dict(literal="seis eh tres"), dict(pause="n/a"), dict(literal="1"),
                       dict(speed=""), dict(status="rejected"), dict(reason="noise"),
                       dict(literal="0"*257), dict(speed="very fast"), dict(pause="")):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(VERIFIED, **fields).validate()


class ArchiveFixture(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "studio"
        self.store = CorpusStore(root)
        self.person = self.store.enroll(adult=True, consent=True)
        self.store.assign(self.person, design(500, 7))
        self.plan, = self.store.assignments(self.person)
        self.archive = ReviewArchive(self.store, self.plan)
        self.pcm = np.zeros(16000, dtype=np.int16)
        self.pcm[3200:12800] = 3000

    def record(self, count=1, day=1, flagged=False):
        capture = CaptureSession(self.store, self.plan, day)
        capture.authorize(consent=True)
        capture.set_room(np.full(48000, 40, dtype=np.int16))
        x = self.pcm.copy()
        if flagged:
            x[0] = 32767
        for _ in range(count):
            capture.save(x, accept_warnings=flagged)


class ArchiveTests(ArchiveFixture):
    def test_no_new_table_on_preview_or_playback(self):
        self.assertEqual(self.archive.list_takes(), [])
        self.record()
        t, = self.archive.list_takes()
        self.assertEqual(t.status, "pending")
        self.assertEqual(self.archive.history(t), [])
        np.testing.assert_array_equal(self.pcm, self.archive.samples(t))
        with self.store._connect() as db:
            self.assertFalse(db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='studio_reviews_v1'").fetchone())

    def test_revision_history_and_stale_edits(self):
        self.record()
        take, = self.archive.list_takes()
        with self.assertRaises(ValueError):
            self.archive.append(take, VERIFIED)
        self.archive.append(take, VERIFIED, confirmed=True)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.archive.append(take, Review("draft", "R2"))
        current, = self.archive.list_takes()
        self.assertEqual(current.revision.review, VERIFIED)
        self.archive.append(current, Review("rejected", "R2", reason="noise"))
        reopened = ReviewArchive(self.store, self.plan)
        latest, = reopened.list_takes()
        history = reopened.history(latest)
        self.assertEqual([rev.number for rev in history], [1, 2])
        self.assertEqual(history[0].review, VERIFIED)
        self.assertEqual(latest.status, "rejected")
        self.assertEqual(latest.digest, take.digest)
        np.testing.assert_array_equal(reopened.samples(latest), self.pcm)
        stats = Coverage(self.plan, [latest])
        self.assertFalse(stats.digits)
        self.assertEqual(stats.reasons, {"noise": 1})
        self.assertEqual(CaptureSession(self.store, self.plan, 1).ordinal, 2)

    def test_verified_coverage_not_prompt_counts_or_concatenation(self):
        self.record(4)
        self.record(day=2, flagged=True)
        a, b, c, d, e = self.archive.list_takes()
        self.archive.append(a, VERIFIED, confirmed=True)
        self.archive.append(b, Review("draft", "R1", "99"))
        self.archive.append(c, Review("rejected", "R1", "55", reason="cut off"))
        self.archive.append(e, Review("verified", "R1", "0", "normal", "n/a"), confirmed=True)
        rows = self.archive.list_takes()
        stats = Coverage(self.plan, rows)
        self.assertEqual(stats.digits, {"0": 2, "6": 2, "3": 1})
        self.assertEqual(stats.pairs, {"06": 1, "66": 1, "63": 1})
        self.assertEqual(stats.repeated, 1)
        self.assertEqual(stats.flagged, 1)
        self.assertEqual(stats.statuses, {"pending": 1, "verified": 2, "draft": 1, "rejected": 1})
        self.assertEqual(stats.conditions, {("slow", "yes"): 1, ("normal", "n/a"): 1})
        self.assertEqual(stats.sessions, {1: 1, 2: 1})
        self.assertEqual(stats.mismatches, 2)
        self.assertEqual(Coverage(self.plan, rows[:-1]).digits["0"], 1)

    def test_withdrawal_and_cross_assignment_fail_closed(self):
        self.record()
        t, = self.archive.list_takes()
        other_id = self.store.enroll(adult=True, consent=True)
        self.store.assign(other_id, self.plan.plan)
        other = ReviewArchive(self.store, self.store.assignments(other_id)[0])
        self.assertEqual(other.list_takes(), [])
        self.store.withdraw(self.person)
        for archive in (self.archive, other):
            for fn in (archive.samples, archive.history,
                       lambda row: archive.append(row, VERIFIED, confirmed=True)):
                with self.assertRaises(ValueError):
                    fn(t)
        with self.assertRaises(ValueError):
            self.archive.list_takes()

    def test_detect_corrupt_transcript_and_wav(self):
        self.record()
        take, = self.archive.list_takes()
        self.archive.append(take, VERIFIED, confirmed=True)
        with self.store._connect() as db:
            db.execute("UPDATE studio_reviews_v1 SET digits='123'")
        with self.assertRaises(ValueError):
            self.archive.list_takes()
        with self.store._connect() as db:
            db.execute("UPDATE studio_takes_v1 SET wav=X'01'")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.archive.samples(take)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.archive.append(take, Review("draft", "R2"))


class ExplorerTests(ArchiveFixture):
    def setUp(self):
        super().setUp()
        from speech_processing.app.corpus_explorer import CorpusExplorer, ReviewDialog, q
        self.app = q.QApplication.instance() or q.QApplication([])
        self.Explorer, self.Dialog = CorpusExplorer, ReviewDialog
        self.backend = self.enterContext(patch("speech_processing.data.audio._sounddevice"))

    def test_open_from_saved_plan_only(self):
        from speech_processing.app.corpus_dialog import CorpusDialog
        with patch("speech_processing.data.corpus_store.DEFAULT_ROOT", self.store.root):
            studio = CorpusDialog()
        self.addCleanup(studio.close)
        self.assertFalse(studio.explore.isEnabled())
        studio.speaker.setCurrentIndex(1)
        self.assertFalse(studio.explore.isEnabled())
        studio.saved.setCurrentIndex(1)
        studio.day.setCurrentIndex(3)
        with patch.object(self.Explorer, "exec", autospec=True, return_value=0) as run:
            studio.explore.click()
            run.assert_called_once()
        self.store.withdraw(self.person)
        studio._reload(self.person)
        studio.saved.setCurrentIndex(1)
        self.assertFalse(studio.explore.isEnabled())
        self.backend.assert_not_called()

    def test_explicit_listen_and_confirmation_then_revision(self):
        self.record()
        t, = self.archive.list_takes()
        dialog = self.Dialog(self.archive, t, "R1")
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.literal.text(), "")
        self.assertEqual(dialog.request.text(), "")
        dialog.literal.setText(VERIFIED.literal)
        dialog.speed.setCurrentIndex(1)
        dialog.pause.setCurrentIndex(1)
        dialog.status.setCurrentIndex(2)
        self.assertFalse(dialog.confirm.isEnabled())
        dialog.save.click()
        self.assertIn("listening", dialog.message.text())
        self.backend.return_value.play.side_effect = RuntimeError()
        dialog.play.click()
        self.assertFalse(dialog.confirm.isEnabled())
        self.backend.return_value.play.side_effect = None
        dialog.play.click()
        self.assertFalse(dialog.confirm.isEnabled())
        dialog.stop.click()
        self.assertFalse(dialog.elapsed.isActive())
        self.assertFalse(dialog.confirm.isEnabled())
        self.backend.return_value.stop.reset_mock()
        dialog.play.click()
        from PyQt6.QtTest import QTest
        QTest.qWait(1100)
        self.assertTrue(dialog.confirm.isEnabled())
        dialog.confirm.click()
        dialog.speed.setCurrentIndex(2)
        self.assertFalse(dialog.confirm.isChecked())
        dialog.speed.setCurrentIndex(1)
        dialog.reveal.click()
        self.assertIn("Different digits", dialog.request.text())
        self.assertEqual(dialog.literal.text(), VERIFIED.literal)
        dialog.confirm.click()
        dialog.save.click()
        self.backend.return_value.stop.assert_called_once()
        take, = self.archive.list_takes()
        self.assertEqual(take.revision.review, VERIFIED)
        again = self.Dialog(self.archive, take, "R2")
        self.addCleanup(again.close)
        self.assertIn("v1", again.history.toPlainText())
        self.assertFalse(again.confirm.isEnabled())
        again.reject()

    def test_filters_and_refresh_after_withdrawal(self):
        self.record()
        self.record(day=2, flagged=True)
        self.archive.append(self.archive.list_takes()[0], VERIFIED, confirmed=True)
        window = self.Explorer(self.store, self.plan, 1)
        self.addCleanup(window.close)
        self.assertEqual(window.table.rowCount(), 1)
        window.day.setCurrentIndex(0)
        self.assertEqual(window.table.rowCount(), 2)
        window.flagged.click()
        self.assertEqual(window.table.rowCount(), 1)
        window.different.click()
        self.assertFalse(window.edit.isEnabled())
        window.flagged.click()
        self.assertTrue(window.edit.isEnabled())
        window.search.setText("066")
        self.assertEqual(window.table.rowCount(), 1)
        window.state.setCurrentIndex(1)
        self.assertEqual(window.table.rowCount(), 0)
        self.assertEqual(window.pairs.item(6, 7).text(), "1")
        self.store.withdraw(self.person)
        window._reload()
        self.assertEqual(window.pairs.rowCount(), 0)
        self.assertFalse(window.edit.isEnabled())
        self.backend.assert_not_called()
