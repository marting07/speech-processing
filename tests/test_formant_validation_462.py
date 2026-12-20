"""Independent controls for 4.6.2, without opening the development corpus."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.prepare_formant_validation import (FIELDS, KEYS, WORDS, close, prepare,
                                                save, seal, select, verify, write_csv)
from scripts.validate_formants_462 import (METHODS, errors, evaluate, locked, run,
                                         summarize, trajectory)
from scripts.vowel_agreement import Reading, consensus
from signal_lab.vocal_tract import VOWELS, synthesize


class ValidationTests(unittest.TestCase):
    def test_distinct_ids_and_unique_links(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for w in WORDS:
                (root/"clips"/w).mkdir(parents=True)
                for i, speaker in enumerate(("old", "unknown", "same", w)):
                    link = f"{w}/{i}.opus"
                    (root/"clips"/link).touch()
                    rows.append(dict(LINK=link, SPEAKER=speaker, VALID="True", WORD=w))
                rows.extend([dict(rows[-1], LINK=f"{w}/duplicate.opus")]*2)
            write_csv(root/"es_dev.csv", rows)
            prior = [("other", "old", "old", root/"old")]
            a = select(root, prior, count=1)
            self.assertEqual(len({r[1] for r in a}), 10)
            self.assertFalse({"old", "unknown"} & {r[1] for r in a})
            self.assertEqual(a, select(root, prior, count=1))
            with self.assertRaises(ValueError):
                select(root, prior, count=2)

    def test_seal_rejects_identical_and_changed_readings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            blind = root/"blind"
            blind.mkdir()
            for i in range(1, 26):
                (blind/f"sheet{i:02}.png").touch()
            (blind/"blank.csv").touch()
            save(root/"freeze.json", seal(root, "test"))
            rows = [dict(zip(FIELDS, [k, "", "", "", "", "", "unclear"])) for k in KEYS]
            write_csv(root/"a.csv", rows)
            write_csv(root/"b.csv", rows)
            with self.assertRaises(ValueError):
                close(root)
            sheet = root/"b.csv"
            sheet.write_text(sheet.read_text().replace(",,,,,,unclear", ",20,100,450,,,marked", 1))
            close(root)
            self.assertEqual(len(locked(root)[0]), len(KEYS))
            with self.assertRaises(FileExistsError):
                close(root)
            sheet.write_text(sheet.read_text().replace("unclear", "absent", 1))
            with self.assertRaises(ValueError):
                locked(root)
            (blind/"sheet01.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                locked(root)

    def test_consensus_and_full_frame_rule(self):
        a = Reading(10, 70, (350, 1850, 2600))
        b = Reading(20, 80, (450, 2000, 2801))
        ref = consensus(a, b)
        self.assertEqual(ref, Reading(20, 70, (400, 1925, None)))
        times = (119.5+80*np.arange(9))/8000
        y = np.tile([400., 1925., 2700.], (9, 1))
        y[:2] = y[5:] = np.nan
        _, output = errors(times, {"A": y}, ref)
        np.testing.assert_equal(output["A"], [0, 0, np.nan])
        y[2] = np.nan
        self.assertIsNone(errors(times, {"A": y}, ref)[1]["A"])
        self.assertIsNone(errors(times, {"A": y}, None))

    def test_paired_omissions_missing_targets_and_macro(self):
        target = np.array([500., 1000., 2700.])
        hit, miss = np.array([0., 100., 100.]), np.array([0., 101., 0.])
        rows = [None, (target, dict.fromkeys(METHODS)),
                (target, {"4.5": miss, "A": hit, "E": miss, "F": hit}),
                (target, {"4.5": hit, "A": miss, "E": miss, "F": hit}),
                (np.array([500., 1000., np.nan]), dict.fromkeys(METHODS, hit))]
        summary = summarize({("consensus", v): rows for v in "aeiou"})
        first = summary["joint"][1]
        self.assertEqual((first["references"], first["measured"], first["hits"]), (3, 2, 1))
        self.assertEqual((first["gains"], first["losses"]), (1, 1))
        self.assertEqual(summary["macro"][3]["percent"], 66.667)
        self.assertIsNone(summary["macro"][4]["percent"])
        self.assertEqual(summary["metrics"][2]["references"], 3)

    def test_trajectory_excludes_gaps(self):
        y = np.array([[400, 800, 2200], [400, 1150, 2200], [np.nan]*3,
                      [400, 1800, 2400], [400, 1200, 2900]])
        self.assertEqual(trajectory(y), dict(frames=5, detected=4, adjacent=2, jumps=1))

    def test_end_to_end_synthetic(self):
        cases, a, b = [], {}, {}
        for key, w in enumerate(("ciudad", "tres", "vida", "dos", "uno")):
            hz = VOWELS[WORDS[w]]
            audio, _ = synthesize(hz, seconds=.2)
            cases.append((key, w, audio.samples))
            a[key] = Reading(20, 170, hz)
            b[key] = Reading(30, 180, hz)
        result = evaluate(cases, a, b)
        self.assertEqual(len(result["joint"]), 3*6*4)
        self.assertTrue(all(r["percent"] == 100. for r in result["macro"]))
        self.assertTrue(all(r["jumps"] == 0 for r in result["trajectories"]))

    def test_output_protection(self):
        verify()
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                prepare(Path(tmp))
            with self.assertRaises(FileExistsError):
                run(Path(tmp), Path(tmp))
