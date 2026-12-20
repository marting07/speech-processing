"""No corpus required: stage 4.3 measurement, privacy, and UI tests."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import numpy as np

from scripts.benchmark_vowel_space import (Clip, ROOT, WORDS, aggregate, analyze,
                                            annotated, perturb, select_dev)
from signal_lab.sources import generate, save_wav
from signal_lab.vocal_tract import FS, VOWELS, synthesize
from signal_lab.vowel_space import estimate, nucleus, token


class VowelSpaceTests(unittest.TestCase):
    def test_window_and_regions(self):
        a = synthesize(VOWELS["i"],seconds=.18)[0].samples
        x = np.r_[a, np.zeros(1200), a*.5]
        self.assertIsNone(nucleus(x[:559]))
        self.assertIsNone(nucleus(np.zeros(1600)))
        first, last = nucleus(x,"first"), nucleus(x,"last")
        self.assertLessEqual(first[1],len(a))
        self.assertGreaterEqual(last[0],len(x)-len(a))
        self.assertEqual(first[1]-first[0],560)
        self.assertEqual(nucleus(x),first)
        for fit in estimate(x,first).values():
            self.assertEqual(fit.shape,(5,3))
            self.assertIsNotNone(token(fit))
        with self.assertRaises(ValueError):
            estimate(x,(90,95))

    def test_missing_frames_and_noise(self):
        a = np.arange(15,dtype=float).reshape(5,3)
        a[0,1] = np.nan
        a[1,2] = np.nan
        np.testing.assert_equal(token(a),a[3])
        a[2,0] = np.nan
        self.assertIsNone(token(a))
        x = np.sin(.3*np.arange(3000))
        y = perturb(x,(200,760),20,43)
        z = y[200:760]-x[200:760]
        self.assertAlmostEqual(10*np.log10(np.sum(x[200:760]**2)/(z@z)),20)
        np.testing.assert_equal(y,perturb(x,(200,760),20,43))

    def test_selection_uses_metadata_not_folder_as_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root/"es_dev.csv").open("w",newline="") as stream:
                w = csv.writer(stream)
                w.writerow(["WORD","LINK","VALID","SPEAKER"])
                for word in WORDS:
                    folder = root/"clips"/word
                    folder.mkdir(parents=True)
                    for key in ("shared",word):
                        (folder/(key+".opus")).touch()
                        w.writerow([word,word+"/"+key+".opus","True",key])
            rows = select_dev(root,count=1)
            self.assertEqual(len({s for _,s,_ in rows}),5)
            with self.assertRaises(ValueError):
                select_dev(root,count=2)

    def test_annotated_pcm_and_invalid_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_wav(root/"audio.wav",synthesize(VOWELS["a"],seconds=.4)[0])
            manifest = root/"vowels.csv"
            head = "wav,speaker,vowel,start_ms,end_ms,f1,f2,f3\n"
            row = "audio.wav,subject1,a,100,250,750,1350,2600\n"
            manifest.write_text(head+row)
            rows = list(analyze(annotated(manifest)))
            self.assertEqual(len(rows),18)
            for r in rows:
                self.assertEqual(r["cohort"],"annotated")
                if r["level"]=="original":
                    self.assertEqual(r["joint_100"],1)
                    self.assertLess(r["f3_mae"],100)
            for case in (row+row,row.replace("100,250","100,130"),row.replace("a,100","x,100"),
                         row.replace("2600","nan"),row.replace("audio.wav","../audio.wav")):
                manifest.write_text(head+case)
                with self.assertRaises(ValueError):
                    list(annotated(manifest))

    def test_references_cannot_change_predictions(self):
        x = synthesize(VOWELS["a"],seconds=.18)[0].samples
        def run(target):
            return list(analyze([Clip("hidden","a",x,(0,560),target)]))
        without = run(None)
        fake = run((100.,200.,300.))
        for a,b in zip(without,fake):
            self.assertNotIn("hidden",str(a))
            self.assertEqual(a["joint_100"],"")
            self.assertEqual(b["joint_100"],0)
            for k in ("f1_median","f2_median","f3_median","detected","tokens"):
                self.assertEqual(a[k],b[k])
        with self.assertRaises(ValueError):
            list(analyze([Clip("hidden","i",x,None,None)]*2))

    def test_paired_denominator_and_absences(self):
        p = np.array([500.,1400.,2500.])
        items = [("a",5,4,p,True,p*0,None,p*0),("b",5,5,p,False,None,None,p*.1),
                 ("c",0,0,None,False,None,None,None)]
        r = aggregate("all",20,"Fusion",items)
        self.assertEqual([r[k] for k in ("clips","windows","tokens","paired","paired_fh")],[3,2,2,1,2])
        self.assertEqual(r["f3_shift"],0)
        self.assertEqual(r["f3_shift_fh"],125)

    def test_public_pilot_has_no_accuracy_or_ids(self):
        with (ROOT/"docs/vowel_space_pilot.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),54)
        for r in rows:
            self.assertEqual(r["speakers"],r["clips"])
            self.assertNotIn("speaker",r)
            self.assertEqual(r["joint_100"],"")
            self.assertEqual(r["f1_mae"],"")
            self.assertLessEqual(int(r["paired"]),int(r["common"]))
            self.assertLessEqual(int(r["common"]),int(r["tokens"]))
            self.assertLessEqual(int(r["tokens"]),int(r["windows"]))
            self.assertEqual(int(r["frames"]),5*int(r["windows"]))
            if r["vowel"]=="all":
                self.assertEqual(int(r["clips"]),150)


class VowelSpaceViewTests(unittest.TestCase):
    def test_manual_and_mode_switch(self):
        from PyQt6.QtWidgets import QApplication
        from signal_lab.page import SignalLab
        app = QApplication.instance() or QApplication([])
        page = SignalLab()
        self.addCleanup(page.close)
        page.view.setCurrentText("Vowel space 4.3")
        page.formants.make()
        panel = page.vowel_space
        self.assertFalse(page.frame.isEnabled())
        x = page.result.signal.copy()
        panel.click(SimpleNamespace(inaxes=panel.wave,button=1,xdata=.5))
        self.assertEqual(panel.region.currentData(),"manual")
        self.assertIn("0.465",page.summary.text())
        panel.level.setCurrentIndex(2)
        panel.method.setCurrentIndex(1)
        np.testing.assert_equal(page.result.signal,x)
        self.assertTrue(page.figure.axes[1].xaxis_inverted())
        self.assertTrue(page.figure.axes[1].yaxis_inverted())
        page._replace(generate(seconds=.01),0.)
        self.assertIn("No periodic",page.summary.text())
        page.view.setCurrentText("LPC multi-order 4.2")
        self.assertTrue(panel.isHidden())
        self.assertTrue(page.frame.isEnabled())
        app.processEvents()
