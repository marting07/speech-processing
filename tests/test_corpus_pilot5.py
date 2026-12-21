"""Artificial PCM and throwaway Studio registries only. No hardware or recognizers."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.corpus_exchange import load_package
from experiments.corpus_pilot5 import export, verify
from speech_processing.data import corpus_pilot as pilot
from speech_processing.data.corpus_archive import ReviewArchive
from speech_processing.data.corpus_capture import CaptureSession
from speech_processing.data.corpus_plan import design
from speech_processing.data.corpus_review import Review
from speech_processing.data.corpus_store import CorpusStore

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]


def signal(i):
    x = np.zeros(16000, dtype=np.int16)
    x[3200:12800] = np.tile([3000+i, -3000-i], 4800)
    return x


def record(store, assignment, n, limited=True):
    session = CaptureSession(store, assignment, 1, pilot5=limited)
    session.authorize(consent=True)
    session.set_room(np.full(48000, 40, dtype=np.int16))
    for _ in range(n):
        session.save(signal(session.ordinal))
    return session


def verified_store(root):
    store = CorpusStore(root/"studio")
    speaker = store.enroll(adult=True, consent=True)
    store.assign(speaker, design(50, 42))
    a, = store.assignments(speaker)
    record(store, a, 5)
    archive = ReviewArchive(store, a)
    for t, text in zip(archive.list_takes(), ("cero seis", "007", "3", "77", "8"), strict=True):
        archive.append(t, Review("verified", "R1", text, "normal",
                                 "n/a" if len(text) == 1 else "no"), confirmed=True)
    return store, a


@contextmanager
def rehearsal():
    """Local integration harness. Only temporary test doubles, never a caller's registry."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        store, a = verified_store(root)
        pilot.grant(store, a, pilot.preview(store, a), confirmed=True)
        path = root/"package"
        pin = export(store, a, path, confirmed=True)
        yield store, a, path, pin


def command(store, path, pin):
    return [sys.executable, "-I", "-B", str(ROOT/"scripts/corpus_pilot5.py"),
            "--registry", str(store.root), "--package", str(path), "--package-sha256", pin]


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        self.store, self.a, self.path, self.pin = self.enterContext(rehearsal())
        self.archive = ReviewArchive(self.store, self.a)
        self.meta = self.path/"package.json"

    def change(self, name, edit):
        meta = json.loads(self.meta.read_bytes())
        if name == "package":
            edit(meta)
        else:
            path = self.path/(name+".jsonl")
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            edit(rows)
            data = b"".join(json.dumps(row).encode()+b"\n" for row in rows)
            path.write_bytes(data)
            meta[name+"_sha256"] = sha256(data).hexdigest()
        self.meta.write_bytes(json.dumps(meta).encode())
        return sha256(self.meta.read_bytes()).hexdigest()

    def test_cli_fresh_authority_every_use_and_no_diagnostics_leak(self):
        def run(pin):
            return subprocess.run(command(self.store, self.path, pin), cwd=self.path.parent,
                                  capture_output=True, text=True, timeout=15)

        before = self.store.path.read_bytes()
        result = run(self.pin)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")
        self.assertEqual(json.loads(result.stdout),
                         dict(profile="C-pilot5-v1", package_sha256=self.pin, ok=True))
        self.assertEqual(self.store.path.read_bytes(), before)
        for pin in (self.pin.upper(), "0"*64):
            bad = run(pin)
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(bad.stdout, "")
        pilot.revoke(self.store, self.a)
        bad = run(self.pin)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(bad.stdout, "")
        self.assertNotIn(str(self.path), bad.stderr)
        self.assertNotIn(self.pin, bad.stderr)

    def test_private_originals_isolation_and_independent_line_order(self):
        self.assertEqual(len(list((self.path/"audio").iterdir())), 5)
        self.assertEqual((self.path/"exclusions.jsonl").read_bytes(), b"")
        self.assertTrue(all(not p.stat().st_mode & 0o077 for p in self.path.rglob("*")))
        with self.assertRaises(ValueError):
            load_package(self.path, self.pin)
        self.change("manifest", lambda rows: rows.reverse())
        pin = self.change("references", lambda rows: rows.append(rows.pop(0)))
        batch = verify(self.store, self.path, pin)
        self.assertEqual(batch.role, "dev")
        for t in self.archive.list_takes():
            row = batch.inventory[t.id]
            self.assertNotIn("digits", row)
            self.assertEqual(batch.pcm[t.id], signal(t.ordinal).tobytes())
            self.assertEqual(batch.references[t.id]["requested_digits"],
                             self.a.plan.sessions[0][t.ordinal-1].digits)
        first = self.archive.list_takes()[0]
        self.assertEqual(batch.references[first.id]["digits"], "06")
        self.assertEqual(batch.references[first.id]["requested_digits"], "40316297")
        # Changing the on-disk file cannot change the already validated bytes.
        (self.path/batch.inventory[first.id]["wav"]).write_bytes(b"changed")
        seen = []
        def fake(pcm):
            self.assertFalse(pcm.flags.writeable)
            seen.append(pcm.tobytes())
        batch.decode(lambda: fake)
        self.assertCountEqual(seen, [signal(i).tobytes() for i in range(1, 6)])
        with self.assertRaises(ValueError):
            verify(self.store, self.path, pin)

    def test_untrusted_metadata_even_with_recomputed_pins(self):
        for table, edit in (
            ("manifest", lambda rows: rows.pop()),
            ("manifest", lambda rows: rows.append(rows[0])),
            ("manifest", lambda rows: rows[0].update(session_number=True)),
            ("manifest", lambda rows: rows[0].update(prompt_id=rows[1]["prompt_id"])),
            ("manifest", lambda rows: rows[0].update(role="test")),
            ("manifest", lambda rows: rows[0].update(wav="../other.wav")),
            ("references", lambda rows: rows[0].update(verified=1)),
            ("references", lambda rows: rows[0].update(literal="uno", digits="1")),
            ("references", lambda rows: rows.pop()),
            ("package", lambda meta: meta.update(role="train")),
            ("package", lambda meta: meta.update(protocol="synthetic")),
            ("package", lambda meta: meta.update(authorization_id="another")),
            ("package", lambda meta: meta.update(created_utc="2099-01-01T00:00:00Z")),
            ("package", lambda meta: meta.update(seal_sha256="0"*64)),
        ):
            with self.subTest(table=table):
                original = {p: p.read_bytes() for p in self.path.glob("*.json*")}
                pin = self.change(table, edit)
                with self.assertRaises(ValueError):
                    verify(self.store, self.path, pin)
                for path, raw in original.items():
                    path.write_bytes(raw)

    def test_sixth_is_outside_scope_even_if_fully_verified(self):
        record(self.store, self.a, 1, limited=False)
        sixth = self.archive.list_takes()[5]
        self.archive.append(sixth, Review("verified", "R1", "3", "normal", "n/a"), confirmed=True)
        batch = verify(self.store, self.path, self.pin)
        self.assertNotIn(sixth.id, batch.inventory)
        first = self.archive.list_takes()[0]
        sixth_path = self.path/"audio"/(sixth.id+".wav")
        (self.path/batch.inventory[first.id]["wav"]).rename(sixth_path)
        with self.store._connect(readonly=True) as db:
            wav, = db.execute("SELECT wav FROM studio_takes_v1 WHERE id=?", (sixth.id,)).fetchone()
        sixth_path.write_bytes(wav)
        self.change("manifest", lambda rows: rows[0].update(
            recording_id=sixth.id, wav="audio/"+sixth.id+".wav", wav_sha256=sixth.digest,
            pcm_sha256=sha256(wav[44:]).hexdigest()))
        pin = self.change("references", lambda rows: rows[0].update(recording_id=sixth.id))
        with self.assertRaises(ValueError):
            verify(self.store, self.path, pin)
        self.archive.append(first, Review("rejected", "R1", reason="noise"))
        with self.assertRaises(ValueError):
            pilot.preview(self.store, self.a)

    def test_revision_invalidation_including_reverification_of_same_text(self):
        t = self.archive.list_takes()[0]
        previous = pilot.preview(self.store, self.a)
        self.archive.append(t, t.revision.review, confirmed=True)
        with self.assertRaises(ValueError):
            verify(self.store, self.path, self.pin)
        pilot.revoke(self.store, self.a)
        with self.assertRaises(ValueError):
            pilot.grant(self.store, self.a, previous, confirmed=True)
        pilot.grant(self.store, self.a, pilot.preview(self.store, self.a), confirmed=True)
        with self.assertRaises(ValueError):
            verify(self.store, self.path, self.pin)
        self.archive.append(self.archive.list_takes()[0], Review("draft", "R1"))
        with self.assertRaises(ValueError):
            pilot.preview(self.store, self.a)

    def test_renewal_never_restores_old_package(self):
        pilot.revoke(self.store, self.a)
        pilot.grant(self.store, self.a, pilot.preview(self.store, self.a), confirmed=True)
        fresh = self.path.parent/"renewed"
        before = self.store.path.read_bytes()
        new_pin = export(self.store, self.a, fresh, confirmed=True)
        self.assertEqual(before, self.store.path.read_bytes())
        self.assertNotEqual(new_pin, self.pin)
        self.assertEqual(len(verify(self.store, fresh, new_pin).pcm), 5)
        with self.assertRaises(ValueError):
            verify(self.store, self.path, self.pin)

    def test_origin_corruption_not_just_descriptor_hash(self):
        with self.store._connect() as db:
            db.execute("UPDATE studio_takes_v1 SET wav=zeroblob(300) WHERE ordinal=2")
        with self.assertRaises(ValueError):
            verify(self.store, self.path, self.pin)
        pilot.revoke(self.store, self.a)

    def test_physical_confinement(self):
        source = self.path/"references.jsonl"
        moved = self.path.parent/"other"
        source.rename(moved)
        source.symlink_to(moved)
        with self.assertRaises((ValueError, OSError)):
            verify(self.store, self.path, self.pin)

    def test_withdrawal_and_confirmation_fail_closed(self):
        destination = self.path.parent/"new"
        with self.assertRaises(FileExistsError):
            export(self.store, self.a, self.path, confirmed=True)
        with self.assertRaises(ValueError):
            export(self.store, self.a, destination)
        self.store.withdraw(self.a.speaker)
        with self.assertRaises(ValueError):
            verify(self.store, self.path, self.pin)
        with self.assertRaises(ValueError):
            export(self.store, self.a, destination, confirmed=True)
        self.assertFalse(destination.exists())


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.store = CorpusStore(self.root/"studio")
        self.speaker = self.store.enroll(adult=True, consent=True)
        self.store.assign(self.speaker, design(50, 42))
        self.a, = self.store.assignments(self.speaker)
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))

    def test_resume_at_five_and_keep_regular_capture(self):
        record(self.store, self.a, 4)
        with self.assertRaises(ValueError):
            pilot.preview(self.store, self.a)
        current = record(self.store, self.a, 1)
        self.assertIsNone(current.prompt)
        with self.assertRaises(ValueError):
            current.save(signal(6))
        again = CaptureSession(self.store, self.a, 1, pilot5=True)
        self.assertIsNone(again.prompt)
        self.assertEqual(len(again.rows), 5)
        self.assertEqual(CaptureSession(self.store, self.a, 1).ordinal, 6)
        self.store.assign(self.speaker, design(50, 43))
        with self.assertRaises(ValueError):
            CaptureSession(self.store, self.store.assignments(self.speaker)[1], 1, pilot5=True)
        with self.assertRaises(ValueError):
            pilot.preview(self.store, self.a)
        self.device.assert_not_called()

    def test_ui_limit_and_denied_grant(self):
        from PyQt6.QtWidgets import QApplication
        from speech_processing.app.corpus_dialog import CorpusDialog
        from speech_processing.app.pilot_dialog import PilotDialog
        self.app = QApplication.instance() or QApplication([])
        with patch("speech_processing.data.corpus_store.DEFAULT_ROOT", self.store.root):
            parent = CorpusDialog()
        self.addCleanup(parent.close)
        self.assertFalse(parent.pilot.isEnabled())
        parent.speaker.setCurrentIndex(1)
        parent.saved.setCurrentIndex(1)
        self.assertTrue(parent.pilot.isEnabled())
        panel = PilotDialog(self.store, self.a, parent)
        self.addCleanup(panel.close)
        self.assertTrue(panel.capture.isEnabled())
        record(self.store, self.a, 5)
        panel._progress()
        self.assertFalse(panel.capture.isEnabled())
        archive = ReviewArchive(self.store, self.a)
        for t in archive.list_takes():
            archive.append(t, Review("verified", "R1", "009", "normal", "yes"), confirmed=True)
        with patch.object(panel, "_confirm", return_value=False):
            panel.allow.click()
            panel.export.click()
        with self.assertRaises(ValueError):
            pilot.grant(self.store, self.a, pilot.preview(self.store, self.a))
        with self.assertRaises(ValueError):
            export(self.store, self.a, self.root/"unauthorized", confirmed=True)
        self.assertFalse((self.root/"unauthorized").exists())
        self.assertFalse(list(self.store.root.glob("pilot5-*")))
        with patch.object(panel, "_confirm", return_value=True):
            panel.allow.click()
            self.assertFalse(list(self.store.root.glob("pilot5-*")))
            panel.export.click()
            folder, pin = panel.details.toPlainText().splitlines()
            self.assertEqual(len(verify(self.store, folder, pin).pcm), 5)
            panel.revoke.click()
            with self.assertRaises(ValueError):
                verify(self.store, folder, pin)
        self.device.assert_not_called()
