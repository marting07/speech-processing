"""Exercise the experimental CLI with synthetic PCM and a synthetic checkpoint."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from experiments import cnn_file_acceptance as cli
from experiments.cnn_bundle import (
    ARRAY_NAMES, FORMAT, VERSION, CNNBundle,
)
from experiments.temporal_cnn import TemporalCNN


def write_fixture(bundle, path):
    """Write synthetic numeric NPZ fixtures only; no fitted checkpoint is used."""
    model = bundle.model
    config = dict(format=FORMAT, version=VERSION, labels=list(bundle.labels),
                  feature_config=bundle.feature_config, width=model.width, chunks=model.chunks,
                  hidden=len(model.params[1]), dtype=model.mean.dtype.name, input_dim=len(model.mean))
    arrays = dict(zip(ARRAY_NAMES, (model.mean, model.std, *model.params), strict=True))
    arrays["metadata"] = np.frombuffer(json.dumps(config).encode("utf-8"), dtype=np.uint8)
    np.savez(path, **arrays)


class CNNFileAcceptanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.checkpoint = self.root / "synthetic.npz"
        self.audio = self.root / "synthetic.wav"
        w, c, h = cli.WIDTH, cli.CHUNKS, cli.HIDDEN
        rng = np.random.default_rng(43)
        params = tuple(rng.normal(0, .01, shape).astype(np.float32)
                       for shape in ((15*w, h), (h,), (c*h, 10), (10,)))
        params[-1][7] += 100
        model = TemporalCNN(np.zeros(15, dtype=np.float32), np.ones(15, dtype=np.float32), params, w, c)
        self.bundle = CNNBundle(model, cli.LABELS, cli.PROFILE)
        write_fixture(self.bundle, self.checkpoint)
        self.tone = np.rint(8000 * np.sin(2 * np.pi * 430 * np.arange(2400)/cli.RATE)).astype("<i2")
        self.pcm = np.concatenate((np.zeros(3200, dtype="<i2"), self.tone, np.zeros(3200, dtype="<i2")))
        self.write_wav(self.pcm)

    def write_wav(self, data, rate=8000):
        with wave.open(str(self.audio), "wb") as output:
            output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            output.writeframes(data.tobytes())

    def command_args(self, *, sha=None, audio=None, checkpoint=None):
        return ["--checkpoint", str(checkpoint or self.checkpoint),
                "--checkpoint-sha256", sha or sha256(self.checkpoint.read_bytes()).hexdigest(),
                str(audio or self.audio)]

    def invoke(self, **kwargs):
        buf, err = StringIO(), StringIO()
        with redirect_stdout(buf), redirect_stderr(err):
            status = cli.main(self.command_args(**kwargs))
        return status, json.loads(buf.getvalue()) if buf.getvalue() else None, err.getvalue()

    def run_module(self, **kwargs):
        return subprocess.run(
            [sys.executable, "-B", "-m", "experiments.cnn_file_acceptance", *self.command_args(**kwargs)],
            capture_output=True, text=True, timeout=50,
        )

    def test_full_command_predicts_from_compatible_local_wav(self):
        status, out, err = self.invoke()
        self.assertEqual(status, 0, err)
        self.assertEqual((out["mode"], out["status"], out["digit"], out["label"]),
                         ("experimental_cnn", "prediction", 7, "siete"))
        self.assertGreater(out["feature_frames"], 5)
        np.testing.assert_array_equal(cli.load_pcm(self.audio), self.pcm.astype(float)/32768)
        completed = self.run_module()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), out)

    def test_no_prediction_for_silence_or_multiple_utterances(self):
        self.write_wav(np.zeros_like(self.pcm))
        self.assertEqual(self.invoke()[1]["reason"], "none")
        self.write_wav(np.concatenate((self.pcm, np.zeros(4000, dtype="<i2"), self.pcm)))
        with patch.object(cli, "extract_with_config", side_effect=AssertionError("must not score multiple")):
            self.assertEqual(self.invoke()[1], {
                "mode": "experimental_cnn", "status": "no_prediction", "reason": "multiple",
            })

    def test_cut_preserves_exact_padding_and_refuses_short_even_with_margin(self):
        x = np.arange(3000, dtype=float)
        with patch.object(cli, "detect_segments", return_value=[(800, 1900)]) as detector:
            cut, reason = cli.energy_cut(x)
        detector.assert_called_once_with(x, 8000, method="energy", frame_ms=30., hop_ms=10.,
                                         energy_threshold_ratio=.10)
        self.assertEqual(reason, "accepted")
        np.testing.assert_array_equal(cut, x[160:2540])
        with patch.object(cli, "detect_segments", return_value=[(120, 1079)]):
            self.assertEqual(cli.energy_cut(x), (None, "short"))

    def test_wrong_hash_vocabulary_or_extraction_fails_closed(self):
        status, out, err = self.invoke(sha="0" * 64)
        self.assertEqual((status, out), (2, None))
        self.assertIn("SHA-256", err)
        for bundle in (replace(self.bundle, labels=tuple(reversed(cli.LABELS))),
                       replace(self.bundle, feature_config={"extraction": {"version": 1}})):
            write_fixture(bundle, self.checkpoint)
            status, out, err = self.invoke()
            self.assertEqual((status, out), (2, None))
            self.assertIn("frozen CNN profile", err)

    def test_wrong_sampling_rate_truncated_or_long_wav_rejected(self):
        self.write_wav(self.pcm, rate=16000)
        self.assertIn("8 kHz", self.invoke()[2])
        self.write_wav(self.pcm, rate=8000)
        self.audio.write_bytes(self.audio.read_bytes()[:-8])
        self.assertIn("truncated", self.invoke()[2])
        self.write_wav(np.zeros(cli.MAX_SAMPLES, dtype="<i2"))
        self.assertIn("shorter than 16 seconds", self.invoke()[2])

    @unittest.skipUnless(shutil.which("ffmpeg"), "local FFmpeg unavailable")
    def test_full_command_predicts_from_synthetic_mp3(self):
        mp3 = self.root / "synthetic.mp3"
        try:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(self.audio),
                            "-codec:a", "libmp3lame", str(mp3)],
                           capture_output=True, check=True, timeout=10)
        except subprocess.CalledProcessError as error:
            if b"Unknown encoder" in error.stderr:
                self.skipTest("installed FFmpeg cannot create the synthetic MP3 fixture")
            raise
        status, out, err = self.invoke(audio=mp3)
        self.assertEqual(status, 0, err)
        self.assertEqual(out["label"], "siete")
        completed = self.run_module(audio=mp3)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), out)

    @unittest.skipUnless(shutil.which("ffmpeg"), "local FFmpeg unavailable")
    def test_full_command_predicts_from_synthetic_aac_m4a_with_trailing_header(self):
        m4a = self.root / "synthetic.m4a"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(self.audio),
                        "-ar", "48000", "-c:a", "aac", str(m4a)],
                       capture_output=True, check=True, timeout=10)
        original = m4a.read_bytes()
        self.assertLess(original.index(b"mdat"), original.index(b"moov"))
        pcm_wav = self.root / "converted.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(m4a),
                        "-ac", "1", "-ar", "8000", "-codec:a", "pcm_s16le", str(pcm_wav)],
                       capture_output=True, check=True, timeout=10)
        np.testing.assert_array_equal(cli.load_pcm(m4a), cli.load_pcm(pcm_wav))
        before = sorted(self.root.iterdir())
        status, out, err = self.invoke(audio=m4a)
        self.assertEqual(status, 0, err)
        self.assertEqual(out["label"], "siete")
        self.assertGreater(out["feature_frames"], 5)
        self.assertEqual(self.invoke(audio=pcm_wav), (status, out, err))
        completed = self.run_module(audio=m4a)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), out)
        self.assertEqual(m4a.read_bytes(), original)
        self.assertEqual(sorted(self.root.iterdir()), before)

    @unittest.skipUnless(shutil.which("ffmpeg"), "local FFmpeg unavailable")
    def test_m4a_rejects_over_limit_size_duration_and_invalid_container(self):
        broken = self.root / "invalid.m4a"
        broken.write_bytes(b"not an M4A container")
        self.assertIn("could not decode the local M4A", self.invoke(audio=broken)[2])
        with broken.open("wb") as target:
            target.truncate(cli.MAX_AUDIO_BYTES + 1)
        with patch.object(cli, "_decode_compressed", side_effect=AssertionError("audio exceeds size guard")):
            self.assertIn("4 MiB", self.invoke(audio=broken)[2])
        too_long = self.root / "too-long.m4a"
        self.write_wav(np.concatenate((self.pcm, np.zeros(cli.MAX_SAMPLES, dtype="<i2"))))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(self.audio),
                        "-ar", "48000", "-c:a", "aac", str(too_long)],
                       capture_output=True, check=True, timeout=10)
        with patch.object(cli, "recognize", side_effect=AssertionError("truncated M4A must not reach inference")):
            self.assertIn("shorter than 16 seconds", self.invoke(audio=too_long)[2])


    def test_no_network_or_external_input_accepted(self):
        with patch.object(cli.os, "open", side_effect=AssertionError("no file open on URI")):
            for path in ("https://example.invalid/test.m4a", "file:///test.wav",
                         "pipe:0", "//host/share/recording.wav", chr(92) * 2 + "host/share/recording.wav"):
                with self.subTest(path=path):
                    status, out, error = self.invoke(audio=path, sha="1" * 64)
                    self.assertEqual((status, out), (2, None))
                    self.assertIn("local file path", error)
            status, out, error = self.invoke(checkpoint="https://example.invalid/model.npz", sha="1" * 64)
            self.assertEqual((status, out), (2, None))
            self.assertIn("local file path", error)

    def test_wrong_file_and_digest_never_reach_decoder(self):
        bad = self.root / "broken.wav"
        bad.write_bytes(b"not audio")
        completed = self.run_module(audio=bad)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, "")
        self.assertIn("PCM WAV", completed.stderr)
        self.assertIn("64-character SHA-256", self.invoke(sha="invalid")[2])
        bad_model = self.root / "bad.npz"
        bad_model.write_bytes(b"not a numeric checkpoint")
        with patch.object(cli, "load_pcm", side_effect=AssertionError("no invalid model inference")):
            status, out, error = self.invoke(checkpoint=bad_model, sha=sha256(bad_model.read_bytes()).hexdigest())
            self.assertEqual((status, out), (2, None))
            self.assertIn("Invalid CNN bundle", error)

    @unittest.skipUnless(hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "needs a Unix FIFO")
    def test_rejects_nonregular_source_without_waiting(self):
        fifo = self.root / "not-regular.wav"
        os.mkfifo(fifo)
        completed = self.run_module(audio=fifo)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, "")
        self.assertIn("regular local file", completed.stderr)

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "needs Unix-style symlink support")
    def test_rejects_symlink_audio(self):
        alias = self.root / "alias.wav"
        alias.symlink_to(self.audio)
        status, out, error = self.invoke(audio=alias)
        self.assertEqual((status, out), (2, None))
        self.assertIn("symbolic link", error)

    def test_compressed_decoder_never_receives_a_user_path(self):
        data = b"synthetic placeholder"

        def inspect_call(args, **options):
            form = args[args.index("-f") + 1]
            source = args[args.index("-i") + 1]
            protocols = args[args.index("-protocol_whitelist") + 1]
            if form == "mp3":
                self.assertEqual((source, protocols), ("pipe:0", "pipe"))
                self.assertEqual(options["input"], data)
            else:
                self.assertEqual((form, source, protocols), ("mov", "fd:", "fd,pipe"))
                self.assertEqual(args[args.index("-enable_drefs") + 1], "0")
                self.assertEqual(args[args.index("-use_absolute_path") + 1], "0")
                self.assertEqual(options["stdin"].read(), data)
            self.assertEqual(args[-1], "pipe:1")
            self.assertTrue(options["check"])
            self.assertEqual(options["timeout"], 30)
            return subprocess.CompletedProcess(args, 0, stdout=b"local PCM")

        with patch.object(cli.subprocess, "run", side_effect=inspect_call):
            self.assertEqual(cli._decode_compressed(data, ".mp3"), b"local PCM")
            self.assertEqual(cli._decode_compressed(data, ".m4a"), b"local PCM")
