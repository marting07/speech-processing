"""5.4.5 offline packet, phase, controls and aggregate contracts."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_vocoder_latent as report
from signal_lab import vocoder as v, vocoder_latent as latent, vocoder_paths as paths
from signal_lab.controlled_speech import stimuli
from signal_lab.voicing_onset import encode_variants


def packet(hz, *, level=.25, reflection=-.5, tail=80, magic=latent.MAGIC):
    rows = np.zeros((len(hz), v.FIELDS), dtype="<f8")
    rows[:, 0] = reflection
    rows[:, -2] = hz
    rows[:, -1] = level
    return v.HEADER.pack(magic, (len(hz)-1)*v.HOP+tail) + rows.tobytes()


class LatentPacketTests(unittest.TestCase):
    def test_signed_clock_decodes_without_reference_or_original(self):
        data = packet([-116, 207, 0, -173, 188, 0, -219], tail=17)
        original = packet([116, 207, 0, 173, 188, 0, 219], tail=17, magic=v.MAGIC)
        c = packet([0, 207, 0, 0, 188, 0, 0], tail=17, magic=v.MAGIC)
        expected = paths.paths(original, c)
        self.assertFalse(np.array_equal(expected["011"].output, expected["111"].output))
        with (patch.object(v, "decode", side_effect=AssertionError),
              patch.object(v, "unpack", side_effect=AssertionError),
              patch.object(v, "encode", side_effect=AssertionError),
              patch.object(paths, "paths", side_effect=AssertionError)):
            result = latent.decode(data)
        np.testing.assert_array_equal(result.output, expected["011"].output)
        report.check_packet(data, result, original, c)

    def test_only_latent_candidates_emit_noise_not_tone(self):
        result = latent.decode(packet([-80, 0, -500]))
        silent_clock = latent.decode(packet([0, 0, 0]))
        np.testing.assert_array_equal(result.excitation, silent_clock.excitation)
        np.testing.assert_array_equal(result.output, silent_clock.output)
        self.assertGreater(np.max(abs(result.output)), 0.)

    def test_silence_partial_hops_and_format_isolation(self):
        for length in (1, 79, 80, 81, 213):
            x = np.zeros(length)
            data = latent.encode(x)
            original = v.encode(x)
            self.assertEqual(len(data), len(original))
            np.testing.assert_array_equal(latent.decode(data).output, x)
            with self.assertRaises(ValueError):
                v.decode(data)
            with self.assertRaises(ValueError):
                latent.decode(original)

    def test_invalid_packet_or_illegal_veto(self):
        good = packet([200])
        for bad in (None, bytearray(good), b"", good[:-1], good+b"x",
                    v.HEADER.pack(latent.MAGIC, 0), packet([-0.]), packet([np.nan]),
                    packet([-79]), packet([501]), packet([200, -180]), packet([-200, -180]),
                    packet([-100], level=0), packet([0], level=17), packet([0], level=np.inf),
                    packet([0], reflection=1)):
            with self.assertRaises(ValueError):
                latent.decode(bad)

    def test_gate_is_not_cascaded(self):
        original = packet([120, 120, 0, 120, 120], magic=v.MAGIC)
        with patch.object(v, "encode", return_value=original):
            data = latent.encode(np.zeros(400))
        self.assertEqual(data, packet([-120, 120, 0, -120, 120]))

    def test_actual_encoder_and_mismatch_detection(self):
        _, _, x = next(stimuli())
        data = latent.encode(x)
        frozen = encode_variants(x)
        self.assertEqual(data, latent.encode(x))
        result = latent.decode(data)
        report.check_packet(data, result, frozen["5.4"], frozen["C"])
        result.excitation[0] = np.nextafter(result.excitation[0], np.inf)
        with self.assertRaises(ArithmeticError):
            report.check_packet(data, result, frozen["5.4"], frozen["C"])


class LatentValidationTests(unittest.TestCase):
    def test_frozen_inputs_and_exclusive_destination(self):
        report.verify()
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                report.run(Path(tmp))

    def test_aggregate_contract(self):
        with (report.ROOT/"docs/vocoder_latent_545.csv").open() as f:
            rows = list(csv.DictReader(f))
        report.reconcile(rows, True)
        report.reconcile([r for r in rows if r["panel"] != "dev"], False)
        for row in rows:
            clips, samples = int(row["clips"]), int(row["samples"])
            self.assertEqual(int(row["packet_bytes"]), 8*clips + 112*int(row["blocks"]))
            self.assertEqual(int(row["extra_bytes"]), 0)
            self.assertEqual(float(row["bits_per_second"]), 8*v.FS*int(row["packet_bytes"])/samples)
            self.assertLessEqual(float(row["protected_peak"]), 1.)
            self.assertEqual(int(row["protected_over"]), 0)
            self.assertEqual(int(row["protected_hits"]),
                             int(row["hits"])+int(row["gained"])-int(row["lost"]))
        rows[0]["hits"] = "-1"
        with self.assertRaises(ArithmeticError):
            report.reconcile(rows, True)
