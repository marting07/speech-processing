"""5.5: analytical, direct-transform and synthetic regression checks."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from signal_lab import cepstral as c, transforms as tr
from signal_lab.controlled_speech import stimuli
from scripts import benchmark_cepstral as bench


class CepstralTests(unittest.TestCase):
    def test_centered_frame_against_direct_dft(self):
        x = np.random.default_rng(55).uniform(-.8, .8, 700)
        a = c.analyze(x)
        frame = x[40:280] * tr.window("Hamming", 240)
        direct = tr.idft(np.log(abs(tr.dft(frame)))).real
        np.testing.assert_allclose(a.cepstrum[2], direct, atol=1e-12)
        self.assertAlmostEqual(a.rms[2], np.sqrt(np.mean(frame**2)), places=13)

    def test_minimum_phase_matches_single_pair_and_symmetric_lifter(self):
        coeff = np.zeros((1, 13))
        coeff[0, 0] = -.2
        coeff[0, 4] = .35
        response = c.minimum_phase(coeff)[0]
        omega = 2*np.pi*np.arange(240)/240
        expected = np.exp(-.2 + .7*np.exp(-4j*omega))
        np.testing.assert_allclose(response, expected, atol=1e-13)
        coeff[0] = np.arange(13)/30
        symmetric = np.zeros(240)
        symmetric[:13] = coeff[0]
        symmetric[-12:] = coeff[0, :0:-1]
        np.testing.assert_allclose(np.log(abs(c.minimum_phase(coeff)[0])),
                                   tr.dft(symmetric).real, atol=1e-12)

    def test_boundaries_partial_hops_and_exact_silence(self):
        for n in (1, 79, 80, 81, 239, 240, 241, 1603):
            with self.subTest(length=n):
                x = np.zeros(n)
                silent = c.compare(x)
                for y in (silent.control, silent.lpc, silent.synthetic):
                    np.testing.assert_array_equal(y, x)
                x[0], x[-1] = .5, -.75
                original = x.copy()
                a = c.analyze(x)
                np.testing.assert_allclose(c.reconstruct(a), x, atol=1e-12)
                packet = c.encode(x)
                y = c.decode(packet)
                self.assertEqual(len(y), n)
                self.assertTrue(np.isfinite(y).all())
                np.testing.assert_array_equal(x, original)

    def test_packet_is_independent_of_original_phase_and_decoder_history(self):
        x = .6*np.sin(2*np.pi*200*np.arange(2417)/8000)
        result = c.compare(x)
        packet = c.encode(x)
        p = c.unpack(packet)
        self.assertEqual(result.packet, packet)
        self.assertEqual(len(packet), 8 + 15*8*32)
        self.assertEqual(p.coefficients.shape, (32, 13))
        np.testing.assert_array_equal(p.coefficients, result.analysis.cepstrum[:, :13])
        self.assertFalse(p.coefficients.flags.writeable)
        np.testing.assert_allclose(p.hz[4:-4], 200, atol=5)
        np.testing.assert_allclose(c.reconstruct(c.analyze(-x)), -x, atol=1e-11)
        self.assertEqual(c.encode(-x), packet)
        x.fill(0)
        c.decode(c.encode(x))
        np.testing.assert_array_equal(c.decode(packet), result.synthetic)
        self.assertGreater(np.max(abs(result.synthetic)), .01)

    def test_invalid_samples_and_packets(self):
        for samples in ([], [np.nan], [np.inf], [17], [[1]], [1j], np.zeros(240001)):
            with self.assertRaises(ValueError):
                c.encode(samples)
        data = c.encode(np.ones(501))
        for bad in (None, b"", b"LPC1"+data[4:], data[:-1], data+b"\0",
                    c.HEADER.pack(b"CEP1", 0)+data[8:]):
            with self.assertRaises(ValueError):
                c.decode(bad)
        for column, value in ((0, np.nan), (1, 100.), (13, 501.), (13, -1.), (14, -1.)):
            bad = bytearray(data)
            np.frombuffer(bad, dtype="<f8", offset=8)[column] = value
            with self.assertRaises(ValueError):
                c.decode(bytes(bad))

    def test_benchmark_protocol_and_non_overwrite(self):
        bench.verify()
        condition, _, wave = next(stimuli())
        results = dict(bench.evaluate(wave, condition.pitch))
        self.assertEqual(tuple(results), bench.ROUTES)
        for row in results.values():
            self.assertEqual(row["windows"], 21)
        for name in ("LPC52", "full_phase"):
            self.assertGreaterEqual(results[name]["ser"], 140.)
            self.assertLessEqual(results[name]["jump"], 1e-8)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                bench.run(Path(folder))
