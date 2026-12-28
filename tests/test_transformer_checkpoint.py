"""Synthetic T.10 parity and rejection checks, without corpus or device."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import transformer_checkpoint as cp
from experiments import transformer_development as dev
from scripts.benchmark_transformer_t2 import signals


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)/"test.t10"
        self.waves = list(signals(np.random.default_rng(7021)))
        self.waves.append(np.pad(self.waves[1], (1600, 1600)))

    def trained(self, profile):
        channel, width = cp.CHANNELS[profile]
        rows = [dev.features(w)[channel] for w in self.waves]
        train, queries = rows[:4], rows[4:]
        x, y = dev.normalize(train, queries)
        model = dev.WordEncoder(width, 10, seed=29)
        _, gradients, _ = model.loss_and_gradients(*dev.pack(x), np.arange(4))
        dev.Adam(model.params).step(gradients)
        return cp.Snapshot.from_training(profile, model, train), queries, model.forward(*dev.pack(y))

    def test_exact_roundtrip(self):
        for profile in cp.CHANNELS:
            with self.subTest(profile=profile):
                path = self.path.with_suffix("."+profile)
                original, queries, expected = self.trained(profile)
                pin = cp.save(original, path)
                restored = cp.load(path, profile, pin)
                for key, x in original._arrays().items():
                    self.assertEqual(restored._arrays()[key].tobytes(), x.tobytes())
                for ref, actual in zip(expected, restored.forward(queries), strict=True):
                    np.testing.assert_array_equal(ref, actual)
                for wave in self.waves:
                    self.assertEqual(original.recognize(wave, 8000), restored.recognize(wave, 8000))
                self.assertIn(restored.recognize(self.waves[-1], 8000)[0], dev.LABELS)
                self.assertIsNone(restored.recognize(np.zeros(4000), 8000)[0])
                self.assertEqual(pin, cp.save(restored, path.with_suffix(".copy."+profile)))

    def test_no_overwrite_and_private(self):
        original, _, _ = self.trained("mfcc")
        pin = cp.save(original, self.path)
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        original.model.params["bias"][:] = 99
        with self.assertRaises(FileExistsError):
            cp.save(original, self.path)
        self.assertEqual(sha256(self.path.read_bytes()).hexdigest(), pin)

    def test_pin_schema_and_length(self):
        original, _, _ = self.trained("mfcc")
        pin = cp.save(original, self.path)
        data = self.path.read_bytes()
        with self.assertRaises(ValueError):
            cp.load(self.path, "log_mel", pin)
        for bad in (data[:-1], data+b"x", data.replace(b"cero", b"tres"),
                    data.replace(b"transformer-v1", b"transformer-v2")):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                cp.load(self.path, "mfcc", sha256(bad).hexdigest())
        self.path.write_bytes(data[:-1]+bytes([data[-1]^1]))
        with self.assertRaises(ValueError):
            cp.load(self.path, "mfcc", pin)

    def test_invalid_tensor_even_with_matching_digest(self):
        original, _, _ = self.trained("mfcc")
        cp.save(original, self.path)
        data = self.path.read_bytes()
        header = data.split(b"\n", 1)[0]
        offset = len(header)+1
        for key, shape in json.loads(header)["tensors"]:
            if key in ("classifier", "scale", "mean"):
                bad = bytearray(data)
                bad[offset:offset+8] = np.array([0 if key == "scale" else np.nan], "<f8").tobytes()
                self.path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    cp.load(self.path, "mfcc", sha256(bad).hexdigest())
            offset += int(np.prod(shape))*8

    def test_constant_channels_and_wrong_input(self):
        model = dev.WordEncoder(13, 10)
        snapshot = cp.Snapshot.from_training("mfcc", model, [np.ones((3, 13))])
        np.testing.assert_array_equal(snapshot.scale, np.ones(13))
        for samples, rate in ((self.waves[1], 16000), (np.zeros((5, 2)), 8000), ([np.nan], 8000)):
            with self.assertRaises(ValueError):
                snapshot.recognize(samples, rate)
        with self.assertRaises(ValueError):
            snapshot.forward([np.ones((8, 1))])
        model.heads = 2
        with self.assertRaises(ValueError):
            cp.save(snapshot, self.path)
        self.assertFalse(self.path.exists())
