"""No real participants, device, files from previous experiments or scoring."""
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from speech_processing.data.corpus_plan import MAX_SEED, Prompt, design
from speech_processing.data.corpus_store import CorpusStore


class DesignTests(unittest.TestCase):
    def test_golden_plans_preserve_order_and_do_not_change_global_random(self):
        state = random.getstate()
        for n, digest in [
            (50, "dc8926ec7cbdc26b17aad64f44ad64581a9cb2fe796fb26a61f3a69887821a7f"),
            (500, "6ad54c6c0c3f52f9179d94f6e2123628194dbba612a5142c0e4616382b16171f"),
        ]:
            self.assertEqual(design(n, 42).digest, digest)
            self.assertEqual(design(n, 42), design(n, 42))
            self.assertNotEqual(design(n, 43), design(n, 42))
        self.assertEqual(state, random.getstate())
        self.assertEqual(Prompt("0067", "fast", False, "repeat").words, "cero cero seis siete")
        for args in [(100, 0), (50., 0), (50, False), (50, -1), (500, MAX_SEED + 1)]:
            with self.assertRaises(ValueError):
                design(*args)

    def test_balance_for_each_session(self):
        for seed in (*range(40), MAX_SEED):
            for size, days, block in [(50, 1, 5), (500, 5, 10)]:
                plan = design(size, seed)
                self.assertEqual((len(plan.sessions), plan.size), (days, size))
                seen = set()
                for rows in plan.sessions:
                    self.assertEqual(len(rows), 10 * block)
                    digits = Counter("".join(p.digits for p in rows))
                    self.assertEqual(sorted(digits.values()), [31]*10 if days == 5 else [15]*5+[16]*5)
                    speed = Counter(p.speed for p in rows)
                    self.assertEqual(max(speed.values()) - min(speed.values()), 1)
                    isolated = [p for p in rows if p.kind == "isolated"]
                    self.assertEqual(Counter(p.digits for p in isolated),
                                     dict.fromkeys("0123456789", 4 if days == 5 else 2))
                    self.assertTrue(all(p.pause is None for p in isolated))
                    connected = [p for p in rows if p.kind != "isolated"]
                    self.assertEqual(Counter((p.speed, p.pause) for p in connected),
                                     {(s, b): block for s in ("slow", "normal", "fast")
                                      for b in (False, True)})
                    self.assertEqual(Counter(len(p.digits) for p in rows if p.kind == "connected"),
                                     dict.fromkeys((2, 3, 4, 6, 8), block))
                    for p in connected:
                        self.assertNotIn(p.digits, seen)
                        seen.add(p.digits)
                        repeated = any(a == b for a, b in zip(p.digits, p.digits[1:]))
                        self.assertEqual(repeated, p.kind == "repeat")
                        if repeated:
                            self.assertEqual(len(p.digits), 4)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "private"
        self.store = CorpusStore(self.root)

    def enroll(self):
        return self.store.enroll(adult=True, consent=True)

    def test_explicit_opt_in_and_transactional_assignment(self):
        self.assertEqual(self.store.speakers(), [])
        for adult, consent in [(True, False), (False, True), ("yes", True), (True, 1)]:
            with self.assertRaises(ValueError):
                self.store.enroll(adult=adult, consent=consent)
        self.assertFalse(self.root.exists())
        first, second = self.enroll(), self.enroll()
        self.assertNotEqual(first, second)
        self.assertEqual(self.root.stat().st_mode & 0o077, 0)
        self.assertEqual(self.store.path.stat().st_mode & 0o077, 0)
        plan = design(500, 17)
        key = self.store.assign(first, plan)
        self.assertNotEqual(self.store.assign(second, plan), key)
        for speaker, invalid in [(first, plan), ("missing", plan), (second, replace(plan, seed=42))]:
            with self.assertRaises(ValueError):
                self.store.assign(speaker, invalid)
        self.store.withdraw(first)
        other = CorpusStore(self.root)
        self.assertTrue(other.speakers()[0].withdrawn)
        with self.assertRaises(ValueError):
            other.assign(first, design())
        with self.assertRaises(ValueError):
            other.withdraw(first)
        saved, = other.assignments(first)
        self.assertEqual((saved.id, saved.speaker, saved.plan), (key, first, plan))
        self.assertIsNone(other.speakers()[1].withdrawn)

    def test_mismatched_payload_and_future_schema_fail_closed(self):
        speaker = self.enroll()
        self.store.assign(speaker, design())
        db = sqlite3.connect(self.store.path)
        self.addCleanup(db.close)
        with db:
            db.execute("UPDATE assignments SET payload='{}'")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.store.assignments(speaker)
        db.execute("PRAGMA user_version=2")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self.enroll()
        self.assertEqual(db.execute("SELECT count(*) FROM speakers").fetchone()[0], 1)

    def test_do_not_initialize_foreign_file_or_link(self):
        self.root.mkdir(mode=0o700)
        self.store.path.touch(mode=0o600)
        with self.assertRaises(ValueError):
            self.enroll()
        self.assertEqual(self.store.path.read_bytes(), b"")
        link = self.root.parent / "redirect"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            CorpusStore(link).enroll(adult=True, consent=True)


class StudioTests(unittest.TestCase):
    def test_menu_preview_confirm_reopen_and_withdraw(self):
        from speech_processing.app.window import QApplication, SpeechRecognitionApp
        from speech_processing.app.corpus_dialog import CorpusDialog, q

        root = Path(self.enterContext(TemporaryDirectory())) / "studio"
        self.enterContext(patch("speech_processing.data.corpus_store.DEFAULT_ROOT", root))
        device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        app = QApplication.instance() or QApplication([])
        window = SpeechRecognitionApp()
        self.addCleanup(window.close)
        original = window.session
        page = window.mode_stack.currentWidget()
        menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Corpus")
        menu.actions()[0].trigger()
        app.processEvents()
        dialog = window.findChild(CorpusDialog)
        self.addCleanup(dialog.close)
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.table.rowCount(), 50)
        self.assertFalse(dialog.assign.isEnabled())
        with patch.object(q.QMessageBox, "question", return_value=q.QMessageBox.StandardButton.No):
            dialog.enroll.click()
        self.assertFalse(root.exists())
        with patch.object(q.QMessageBox, "question", return_value=q.QMessageBox.StandardButton.Yes):
            dialog.enroll.click()
            dialog.preset.setCurrentIndex(1)
            dialog.seed.setValue(101)
            dialog.assign.click()
            self.assertFalse(dialog.seed.isEnabled())
            self.assertEqual(dialog.day.count(), 5)
            dialog.day.setCurrentIndex(4)
            self.assertEqual(dialog.table.rowCount(), 100)
            self.assertEqual(dialog.table.item(0, 2).text(), design(500, 101).sessions[4][0].words)
            dialog.speaker.setCurrentIndex(0)
            dialog.seed.setValue(42)
            dialog.speaker.setCurrentIndex(1)
            dialog.saved.setCurrentIndex(1)
            self.assertEqual(dialog.seed.value(), 101)
            dialog.withdraw.click()
            self.assertFalse(dialog.assign.isEnabled())
            self.assertFalse(dialog.withdraw.isEnabled())
            self.assertEqual(dialog.saved.count(), 2)
        self.assertIs(window.session, original)
        self.assertIs(window.mode_stack.currentWidget(), page)
        device.assert_not_called()
