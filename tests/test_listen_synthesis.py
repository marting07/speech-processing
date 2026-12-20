"""Check the blind listening protocol without using speakers or personal audio."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import listen_synthesis as blind


class ListeningTests(unittest.TestCase):
    def test_six_versions_for_each_vowel_no_playback(self):
        with patch.object(blind.audio, "play_audio") as play:
            items = blind.trials()
            play.assert_not_called()
        self.assertEqual(len(items), 30)
        waves = {(v, name): wave for v, name, wave in items}
        self.assertEqual(len(waves), 30)
        for v in "aeiou":
            np.testing.assert_allclose(waves[v, "original"], waves[v, "residual"], atol=1e-8)
            self.assertEqual(sum(key[0] == v for key in waves), 6)
        self.assertLessEqual(max(np.max(abs(y)) for y in waves.values()), .950001)

    def test_ratings_require_playback_and_do_not_disclose_method(self):
        prompts = []
        answers = iter(["1 2 3", "", "0 2 3", "5 4 3"])

        def ask(message):
            prompts.append(message)
            return next(answers)

        wave = np.zeros(320)
        with patch.object(blind.audio, "play_audio") as play, patch("builtins.print"):
            ratings = blind.collect([("i", "CEP1", wave)], ask)
            play.assert_called_once_with(wave, 8000, blocking=True)
            self.assertNotIn("CEP1", "".join(prompts))
            self.assertEqual(ratings, [(1, "i", "CEP1", 5, 4, 3)])

    def test_preflight_cancellation_and_exclusive_write(self):
        with TemporaryDirectory() as root, patch.object(blind, "trials", return_value=[]), \
                patch.object(blind, "collect") as collect, patch("builtins.print"):
            folder = Path(root)/"ratings"
            blind.run(folder, check=True)
            collect.assert_not_called()
            collect.return_value = []
            blind.run(folder)
            self.assertFalse(folder.exists())
            collect.return_value = [(1, "a", "original", 1, 2, 3)]
            blind.run(folder)
            with (folder/"scores.csv").open() as stream:
                self.assertEqual(list(csv.reader(stream))[1], ["1", "a", "original", "1", "2", "3"])
            with self.assertRaises(FileExistsError):
                blind.run(folder)
