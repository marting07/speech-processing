"""Independent residual, spectrum and band-accounting checks."""
import csv
import unittest

import numpy as np

from scripts.audit_lpc_residual import (BANDS, ROOT, analyze, components, dataset,
                                        periodogram, residual, spectra)
from scripts.benchmark_pitch import mix
from signal_lab.pole_models import burg, prepare
from signal_lab.vocal_tract import FS


class ResidualTests(unittest.TestCase):
    def test_one_sided_bins_and_parseval(self):
        for n in (227,228):
            t = np.arange(n)
            x = 2 + 3*np.cos(2*np.pi*(n//2)*t/n) + 4*np.sin(2*np.pi*7*t/n)
            power = abs(periodogram(x))**2
            self.assertAlmostEqual(power[0],4)
            self.assertAlmostEqual(power[7],8)
            self.assertAlmostEqual(power[-1],4.5 if n%2 else 9)
            self.assertAlmostEqual(power.sum(),x@x/n)

    def test_decomposition_uses_one_gain(self):
        x = np.cos(np.arange(4000)*.31)
        for snr in (None,10,20,30):
            fit, source, alternate, a, b = components(x,snr,139)
            np.testing.assert_array_equal(fit,mix(x,139,snr))
            np.testing.assert_allclose(fit,source+a,atol=1e-14)
            np.testing.assert_allclose(alternate,source+b,atol=1e-14)
            if snr:
                for noise in (a,b):
                    self.assertAlmostEqual(10*np.log10((source@source)/(noise@noise)),snr)
                self.assertFalse(np.array_equal(a,b))
            else:
                self.assertFalse(a.any() or b.any())

    def test_residual_vs_linear_convolution(self):
        _,_,_,signals,_ = next(dataset("new"))
        frames = prepare(signals[0],FS).frames
        coefficients = dict(burg(frames))
        for p in (8,10):
            e = residual(frames,coefficients[p])
            self.assertEqual(e.shape,(48,228))
            for i,frame in enumerate(frames):
                expected = np.convolve(frame,coefficients[p][i])[12:240]
                np.testing.assert_allclose(e[i],expected,atol=1e-13)

    def test_signed_cross_term(self):
        x = np.cos(.4*np.arange(240))[None,:]
        stack = np.stack([2*x,x,0*x,x,-x])
        total, source, noise, cross, other, new_noise, new_cross = spectra(stack,np.ones((1,1)))
        np.testing.assert_allclose(total,4*source)
        np.testing.assert_allclose(noise,new_noise)
        np.testing.assert_allclose(cross,2*source)
        np.testing.assert_allclose(new_cross,-cross)
        self.assertFalse(other.any())

    def test_no_refit_or_reselection_on_alternate_noise(self):
        _,_,_,signals,ref = next(row for row in dataset("new") if row[1]=="20")
        a = analyze(signals,ref)
        swapped = signals.copy()
        swapped[2] = signals[0]
        swapped[4] = signals[3]
        b = analyze(swapped,ref)
        for key in ("order","reduction","near8","near10"):
            np.testing.assert_array_equal(a[key],b[key])
        for width in BANDS:
            np.testing.assert_allclose(a[width][:,:,:4],b[width][:,:,:4])
            np.testing.assert_allclose(b[width][:,:,0],b[width][:,:,4])
            np.testing.assert_allclose(a[width][:,0,0].sum(1),100.)
            np.testing.assert_allclose(100-a[width][:,1,0].sum(1),a["reduction"],atol=1e-10)
        self.assertIsNone(analyze(np.zeros_like(signals),ref))

    def test_reported_energy_and_partitions(self):
        for panel in ("replay","new"):
            with (ROOT/f"docs/lpc_residual_{panel}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            groups = {(r["group"],r["snr"]) for r in rows}
            self.assertEqual(len(groups),8)
            for key in groups:
                bucket = {(r["subset"],int(r["half_hz"])):r for r in rows
                          if (r["group"],r["snr"])==key}
                for width in BANDS:
                    children = ("lost","both","gained","neither")
                    self.assertEqual(int(bucket["chosen10",width]["frames"]),
                                     sum(int(bucket["chosen10_"+k,width]["frames"]) for k in children))
                for (label,width), row in bucket.items():
                    n = int(row["frames"])
                    self.assertLessEqual(int(row["both_tradeoff"]),int(row["total_down_inside_up"]))
                    self.assertLessEqual(int(row["both_tradeoff"]),int(row["transfer_tradeoff"]))
                    if not n:
                        self.assertEqual(row["mix_in"],"")
                        continue
                    def value(name):
                        return float(row[name])
                    self.assertAlmostEqual(value("p8_in")+value("p8_out"),100,places=5)
                    self.assertAlmostEqual(value("below")+value("above"),value("mix_out"),places=5)
                    for band in ("_in","_out"):
                        self.assertAlmostEqual(value("p8"+band)-value("p10"+band),
                                               value("mix"+band),places=5)
                        for total, noise, cross in (("mix","noise","cross"),
                                                    ("transfer","new_noise","new_cross")):
                            self.assertAlmostEqual(value(total+band),value("source"+band)
                                                   +value(noise+band)+value(cross+band),places=5)
                    base = bucket[label,BANDS[0]]
                    self.assertAlmostEqual(value("mix_in")+value("mix_out"),
                                           float(base["mix_in"])+float(base["mix_out"]),places=5)
