"""Synthetic Studio 8.C7 fixtures only. No user recordings, devices or trained models."""
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from speech_processing.data.corpus_archive import ReviewArchive, _has
from speech_processing.data.corpus_capture import CaptureSession
from speech_processing.data.corpus_ledger import SplitLedger
from speech_processing.data.corpus_plan import design
from speech_processing.data.corpus_review import Review
from speech_processing.data.corpus_split import INDEPENDENT, PERSONAL, Source, partition
from speech_processing.data.corpus_store import CorpusStore


def source(i, speaker="a", day=1):
    date = f"2026-01-{day:02} 12:00:00"
    return Source(f"t{i}", speaker, f"plan{speaker}", day, i, f"run{i}", date, date,
                  f"pcm{i}", f"room{i}", f"stamp{i}", "verified", "0123456789", False)


class ProtocolTests(unittest.TestCase):
    def test_complete_design_synthetic_inventory(self):
        plan = design(500, 42)
        rows = []
        for speaker in range(10):
            for day, prompts in enumerate(plan.sessions, 1):
                run = f"run{speaker}/{day}"
                for i, prompt in enumerate(prompts, 1):
                    rows.append(replace(source(len(rows), str(speaker), day), ordinal=i,
                                        run=run, room="room"+run, digits=prompt.digits))
        for mode, key, sizes in ((PERSONAL, "plan0", (300, 100, 100)),
                                 (INDEPENDENT, None, (3000, 1000, 1000))):
            result = partition(rows, mode, key)
            result.check_ready()
            self.assertEqual(tuple(n for _, n, *_ in result.counts()), sizes)
            self.assertEqual(partition(reversed(rows), mode, key).checksum, result.checksum)
            for attr in ("pcm", "run", "room", "speaker"):
                if attr == "speaker" and mode == PERSONAL:
                    continue
                owners = {}
                for row, role in zip(result.rows, result.roles, strict=True):
                    self.assertEqual(owners.setdefault(getattr(row, attr), role), role)

    def test_reproducible_global_membership_across_plans_and_input_order(self):
        rows = [source(i, str(i)) for i in range(10)]
        rows += [replace(source(i+10, str(i)), assignment="other"+str(i)) for i in range(10)]
        result = partition(rows, INDEPENDENT)
        self.assertEqual(list(result.counts()), [
            ("train", 12, 6, 12, 10), ("dev", 4, 2, 4, 10), ("test", 4, 2, 4, 10)])
        for i in range(10):
            self.assertEqual(result.role_for(f"t{i}"), result.role_for(f"t{i+10}"))
        for seed in range(20):
            random.Random(seed).shuffle(rows)
            self.assertEqual(partition(rows, INDEPENDENT).serialize(), result.serialize())

    def test_no_fallback_for_too_few_groups_or_duplicate_identifiers(self):
        a, b, c = [source(i, str(i)) for i in range(3)]
        for group in ([a, b], [a, b, replace(c, pilot=True)], [a, b, c, c],
                      [a, b, c, replace(source(8, "1"), pilot=True)]):
            with self.assertRaises(ValueError):
                partition(group, INDEPENDENT)
        with self.assertRaises(ValueError):
            partition([a], PERSONAL, a.assignment)

    def test_personal_chronology_overlap_and_derivative_inheritance(self):
        rows = [source(i, day=i) for i in range(1, 6)]
        result = partition(rows, PERSONAL, "plana")
        self.assertEqual(result.roles, ("train", "train", "train", "dev", "test"))
        self.assertEqual(result.role_for("t1", "t2"), "train")
        result.require_training("t1", "t2")
        for key in ("t4", "t5", "unknown"):
            with self.assertRaises(ValueError):
                result.require_training(key)
        for parents in ((), ("t1", "absent"), ("t3", "t4"), ("t4", "t5")):
            with self.assertRaises(ValueError):
                result.role_for(*parents)
        for change in (dict(pcm="pcm2"), dict(room="room1"), dict(run="run3"),
                       dict(start=rows[2].start), dict(start=rows[3].start, saved=rows[3].saved)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                partition(rows[:-1]+[replace(rows[-1], **change)], PERSONAL, "plana")
        pilot = replace(source(20, day=1), pilot=True, assignment="pilot")
        with self.assertRaisesRegex(ValueError, "pilot"):
            partition(rows+[pilot], PERSONAL, "plana")

    def test_pilot_exposure_and_duplicate_recordings_under_different_speakers(self):
        rows = [source(i, str(i)) for i in range(4)]
        pilot = replace(source(5, "0"), pilot=True, assignment="pilot")
        result = partition(rows+[pilot], INDEPENDENT)
        self.assertEqual({r.speaker for r in result.rows}, {"1", "2", "3"})
        for other in ("pcm0", "pcm5", "pcm2"):
            with self.assertRaisesRegex(ValueError, "overlap"):
                partition(rows[:-1]+[replace(rows[-1], pcm=other), pilot], INDEPENDENT)

    def test_only_verified_and_no_missing_classes_or_open_reviews_on_seal(self):
        rows = [source(i, str(i)) for i in range(3)]
        for status in ("pending", "draft", "rejected"):
            result = partition(rows+[replace(source(5, "0"), status=status)], INDEPENDENT)
            self.assertEqual(len(result.rows), 3)
            if status == "rejected":
                result.check_ready()
            else:
                with self.assertRaisesRegex(ValueError, "pending"):
                    result.check_ready()
        with self.assertRaisesRegex(ValueError, "ten"):
            partition(rows[:-1]+[replace(rows[-1], digits="0123")], INDEPENDENT).check_ready()


class LedgerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "studio"
        self.store = CorpusStore(root)
        self.n = 0
        self.assignment = self.add_plan()
        self.ledger = SplitLedger(self.store, PERSONAL, self.assignment.id)

    def add_plan(self, days=5, speaker=None):
        speaker = speaker or self.store.enroll(adult=True, consent=True)
        self.store.assign(speaker, design(500, self.n))
        assignment = self.store.assignments(speaker)[-1]
        archive = ReviewArchive(self.store, assignment)
        for day in range(1, days+1):
            self.n += 1
            session = CaptureSession(self.store, assignment, day)
            session.authorize(consent=True)
            session.set_room(np.full(48000, 40+self.n, dtype=np.int16))
            x = np.zeros(16000, dtype=np.int16)
            x[3200:12800] = 3100+self.n
            session.save(x)
            take = archive.list_takes()[-1]
            archive.append(take, Review("verified", "R1", "0123456789", "normal", "no"),
                           confirmed=True)
            date = f"2026-05-{day:02} 12:00:00"
            with self.store._connect() as db:
                db.execute("UPDATE studio_takes_v1 SET saved_utc=? WHERE id=?", (date, take.id))
                db.execute("UPDATE studio_runs_v1 SET authorized_utc=? WHERE id=?", (date, session.run))
        return assignment

    def test_preview_read_only_explicit_seal_and_reopen(self):
        preview = self.ledger.preview()
        with self.assertRaisesRegex(ValueError, "confirmation"):
            self.ledger.seal(preview)
        with self.store._connect() as db:
            self.assertFalse(_has(db, "studio_partitions_v1"))
        expected = self.ledger.seal(preview, confirmed=True)
        other = SplitLedger(CorpusStore(self.store.root), PERSONAL, self.assignment.id)
        self.assertEqual(other.verify().checksum, expected)
        with self.assertRaisesRegex(ValueError, "Already sealed"):
            other.seal(preview, confirmed=True)
        self.assertEqual(other.verify(), preview)

    def test_stale_preview_and_revised_sources(self):
        preview = self.ledger.preview()
        archive = ReviewArchive(self.store, self.assignment)
        review = Review("verified", "R2", "9876543210", "fast", "yes")
        archive.append(archive.list_takes()[0], review, confirmed=True)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.ledger.seal(preview, confirmed=True)
        self.ledger.seal(self.ledger.preview(), confirmed=True)
        archive.append(archive.list_takes()[0], review, confirmed=True)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.ledger.verify()

    def test_corrupt_source_and_changed_header_duplicate(self):
        with self.store._connect() as db:
            wav, = db.execute("SELECT wav FROM studio_takes_v1 WHERE day=1").fetchone()
            changed = wav + b"extra"
            db.execute("UPDATE studio_takes_v1 SET wav=? WHERE day=5", (changed,))
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.ledger.preview()
        with self.store._connect() as db:
            db.execute("UPDATE studio_takes_v1 SET sha256=? WHERE day=5", (sha256(changed).hexdigest(),))
            db.execute("""UPDATE studio_reviews_v1 SET source=? WHERE take IN
                       (SELECT id FROM studio_takes_v1 WHERE day=5)""", (sha256(changed).hexdigest(),))
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.ledger.preview()

    def test_changed_room_and_revocation(self):
        self.ledger.seal(self.ledger.preview(), confirmed=True)
        with self.store._connect() as db:
            db.execute("UPDATE studio_runs_v1 SET room_wav=X'01' WHERE day=2")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.ledger.verify()
        self.store.withdraw(self.assignment.speaker)
        with self.assertRaisesRegex(ValueError, "active"):
            self.ledger.verify()

    def test_manifest_tamper_is_not_silently_replaced(self):
        self.ledger.seal(self.ledger.preview(), confirmed=True)
        with self.store._connect() as db:
            db.execute("UPDATE studio_partitions_v1 SET manifest='{}'")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.ledger.verify()

    def test_another_personal_plan_cannot_reuse_speaker(self):
        self.ledger.seal(self.ledger.preview(), confirmed=True)
        other = self.add_plan(speaker=self.assignment.speaker)
        with self.assertRaisesRegex(ValueError, "reserved"):
            SplitLedger(self.store, PERSONAL, other.id).preview()

    def test_new_recording_invalidates_seal_even_if_not_verified(self):
        self.ledger.seal(self.ledger.preview(), confirmed=True)
        capture = CaptureSession(self.store, self.assignment, 5)
        capture.authorize(consent=True)
        capture.set_room(np.full(48000, 57, dtype=np.int16))
        x = np.zeros(16000, dtype=np.int16)
        x[3200:12800] = 5900
        capture.save(x)
        with self.assertRaisesRegex(ValueError, "pending"):
            self.ledger.verify()

    def test_disjoint_seals_and_global_verification(self):
        self.ledger.seal(self.ledger.preview(), confirmed=True)
        speakers = [self.add_plan(1).speaker for _ in range(3)]
        global_study = SplitLedger(self.store, INDEPENDENT)
        preview = global_study.preview()
        self.assertEqual({r.speaker for r in preview.rows}, set(speakers))
        global_study.seal(preview, confirmed=True)
        self.assertEqual(global_study.verify(), preview)
        self.assertEqual(self.ledger.verify().checksum, self.ledger.preview().checksum)
        self.store.withdraw(speakers[0])
        with self.assertRaises(ValueError):
            global_study.verify()

    def test_offscreen_preview_cancel_and_verify_without_device(self):
        from speech_processing.app.partition_dialog import PartitionDialog, q
        self.app = q.QApplication.instance() or q.QApplication([])
        backend = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        window = PartitionDialog(self.store, self.assignment)
        self.addCleanup(window.close)
        window.show()
        self.app.processEvents()
        self.assertFalse(window.seal.isEnabled())
        window.inspect.click()
        self.assertEqual(window.counts.item(0, 1).text(), "3")
        with patch.object(q.QMessageBox, "question", return_value=q.QMessageBox.StandardButton.No):
            window.seal.click()
        with self.assertRaisesRegex(ValueError, "No sealed"):
            self.ledger.verify()
        with patch.object(q.QMessageBox, "question", return_value=q.QMessageBox.StandardButton.Yes):
            window.seal.click()
        window.verify.click()
        self.assertIn("Verified", window.status.text())
        window.inspect.click()
        self.assertFalse(window.seal.isEnabled())
        self.assertIn("Verified", window.status.text())
        window.mode.setCurrentIndex(1)
        window.inspect.click()
        self.assertFalse(window.seal.isEnabled())
        self.assertEqual(window.counts.rowCount(), 0)
        backend.assert_not_called()
