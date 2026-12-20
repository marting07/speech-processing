"""Independent references are used only here, not by the lab kernels."""
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from scipy import fft as reference
from scipy.signal import windows

from signal_lab import transforms as tr
from signal_lab.analysis import analyze
from signal_lab.sources import Audio, KINDS, generate, load_wav, save_wav

close = np.testing.assert_allclose


class Transforms(unittest.TestCase):
    def test_direct_and_fast_complex(self):
        rng = np.random.default_rng(31)
        for n in (1, 2, 7, 15, 127, 240, 256, 257, 441):
            x = rng.normal(size=n)+1j*rng.normal(size=n)
            before = x.copy()
            target = reference.fft(x)
            close(tr.fft(x), target, atol=2e-12)
            close(tr.dft(x), target, atol=2e-12)
            close(tr.idft(target), x, atol=2e-12)
            close(tr.ifft(target), x, atol=2e-12)
            np.testing.assert_array_equal(x, before)

    def test_dct_normalization(self):
        for n in (1, 15, 16, 121, 240):
            a = np.random.default_rng(n).normal(size=(3,n))
            c = reference.dct(a, norm="ortho")
            close(tr.dct(a), c, atol=1e-12)
            close(tr.idct(c), a, atol=1e-12)
            close(tr.dct(a)[:,0], a.sum(1)/np.sqrt(n), atol=1e-12)

    def test_windows(self):
        for n in (1, 239, 240, 320):
            for name, fn in [('Hann', windows.hann), ('Hamming', windows.hamming),
                             ('Blackman', windows.blackman), ('Kaiser', lambda n: windows.kaiser(n,8.6))]:
                close(tr.window(name,n), fn(n), atol=2e-14)
        self.assertGreater(tr.window('Legacy v1',240)[-1],.99)

    def test_stft_boundaries_and_frame_reference(self):
        for n,hop in ((240,80),(221,83),(256,64)):
            for length in (1, n-1, n+1, 777):
                x = np.random.default_rng(length).normal(size=length)
                for kind in tr.WINDOWS:
                    w = tr.window(kind,n)
                    result = tr.stft(x,w,hop)
                    frames = np.pad(x,(n//2,n+hop))
                    expected = [reference.fft(w*frames[i*hop:i*hop+n]) for i in range(len(result.bins))]
                    close(result.bins, expected, atol=1e-12)
                    close(tr.istft(result), x, atol=2e-12)
        with self.assertRaises(ValueError):
            tr.istft(tr.stft(np.ones(350), tr.window('Hann',100),100))

    def test_convolution_and_complex_lags(self):
        x = np.array([1+2j, 4, -2j, 5, 2])
        y = np.array([2, -3, 1j])
        for fast in (True,False):
            close(tr.convolve(x,y,fast=fast), np.convolve(x,y), atol=1e-12)
        close(tr.correlate(x,y), np.correlate(x,y,'full'), atol=1e-12)
        close(tr.correlate(x), np.correlate(x,x,'full'), atol=1e-12)

    def test_haar_energy_odd_and_even(self):
        for n in (7,8,15,240):
            x = np.random.default_rng(n).normal(size=n)
            low, high = tr.haar(x,3)
            close(tr.inverse_haar(low,high), x, atol=1e-12)
            close(low@low + sum(d@d for d in high), x@x, atol=1e-12)
        close(tr.haar([1.,-1.],1)[1][0],[np.sqrt(2)])

    def test_filter_recurrence_and_inverse(self):
        impulse = [1,0,0,0]
        close(tr.filter_signal(impulse,[2],[2,-1]),[1,.5,.25,.125])
        x = generate("Harmonics",seconds=.05).samples
        residual = tr.filter_signal(x,[1.,-.97])
        close(tr.filter_signal(residual,[1.],[1.,-.97]),x,atol=1e-12)
        with self.assertRaises(ValueError):
            tr.filter_signal(x,[1],[0])

    def test_mel(self):
        for fs in (8000,44100,48000):
            weights = tr.mel_bank(round(fs*.02),fs)
            self.assertTrue(np.all((weights>=0)&(weights<=1)))
            self.assertTrue(np.all(np.diff(weights.argmax(1))>0))
            self.assertTrue(np.all(weights.sum(0)<=1+1e-12))

    def test_invalid_transforms(self):
        for bad in ([],[np.nan],[np.inf]):
            with self.assertRaises(ValueError):
                tr.fft(bad)
        with self.assertRaises(ValueError):
            tr.stft([1.],[1.],0)
        with self.assertRaises(ValueError):
            tr.haar([1.],1)


class SourceTests(unittest.TestCase):
    def test_signals(self):
        for kind in KINDS:
            audio = generate(kind, seconds=.25)
            self.assertEqual(len(audio.samples),2000)
            self.assertFalse(audio.samples.flags.writeable)
            self.assertAlmostEqual(abs(audio.samples).max(), 0 if kind=="Silence" else .6)
            self.assertLess(max(analyze(audio).errors.values()), 1e-10)

    def test_snr_after_common_scaling(self):
        x = generate(frequency=500.).samples
        y = generate(frequency=500.,snr_db=5,seed=47).samples
        noise = generate("White noise",seed=47).samples
        noise = noise-noise.mean()
        scale = (x[1]*noise[0])/(y[1]*noise[0]-y[0]*noise[1])
        residual = scale*y-x
        self.assertAlmostEqual(10*np.log10((x@x)/(residual@residual)),5)
        close(y,generate(frequency=500.,snr_db=5,seed=47).samples,rtol=0,atol=0)
        self.assertFalse(np.array_equal(y,generate(frequency=500.,snr_db=5,seed=48).samples))

    def test_normalized_spectrum(self):
        for fs in (8000,16000,44100):
            # Start at the crest even when a quarter period is not an integer.
            a = analyze(generate(frequency=500.,phase=90,amplitude=.5,fs=fs), "Rectangular")
            db = a.magnitude_db[a.frame_index]
            self.assertEqual(a.frequencies[np.argmax(db)],500)
            self.assertAlmostEqual(db.max(),20*np.log10(.5))
        a = analyze(Audio(np.ones(800),8000,"DC"))
        self.assertAlmostEqual(a.magnitude_db[a.frame_index,0],0)

    def test_invalid_frequency(self):
        with self.assertRaises(ValueError):
            generate(frequency=4000.)
        with self.assertRaises(ValueError):
            generate("Chirp",second=8000.)

    def test_pcm_depths_and_stereo(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'in.wav'
            for width in range(1,5):
                half = 2**(width*8-1)
                values = [0,128,255] if width==1 else [-half,0,half-1]
                raw = b''.join(i.to_bytes(width,'little',signed=width!=1) for i in values)
                with wave.open(str(path),'wb') as f:
                    f.setparams((1,width,44100,0,'NONE',''))
                    f.writeframes(raw)
                a = load_wav(path)
                self.assertEqual(a.fs,44100)
                close(a.samples,[-1,0,1-1/half])
            with wave.open(str(path),'wb') as f:
                f.setparams((2,2,16000,0,'NONE',''))
                f.writeframes(struct.pack('<4h',-32767,32767,16384,0))
            close(load_wav(path).samples,[0,.25])

    def test_round_trip_chunks_and_malformed_files(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'out.wav'
            audio = generate('Chirp',fs=16000)
            save_wav(path,audio)
            with self.assertRaises(FileExistsError):
                save_wav(path,audio)
            raw = path.read_bytes()
            padded = raw[:4]+struct.pack('<I',len(raw)+2)+raw[8:12]+b'JUNK\x01\0\0\0Z\0'+raw[12:]
            path.write_bytes(padded)
            close(load_wav(path).samples,audio.samples,atol=1/32768)
            for bad in (b'',raw[:-1],raw[:20]+b'\x03\0'+raw[22:],
                        raw[:32]+b'\x05\0'+raw[34:],raw[:40]+b'\xff'*4+raw[44:]):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    load_wav(path)


class LabIntegration(unittest.TestCase):
    def test_mode_import_and_failed_replacement(self):
        from speech_recognition_app import QApplication, SpeechRecognitionApp
        app = QApplication.instance() or QApplication([])
        owner = SpeechRecognitionApp()
        self.addCleanup(owner.close)
        original = owner.audio_data = np.ones(6000)
        owner.segments = [(10,100)]
        self.assertEqual(owner.mode_stack.count(),5)
        owner._switch_to_signal_lab()
        page = owner.signal_lab
        with TemporaryDirectory() as d, patch('signal_lab.page.q.QMessageBox.warning') as warning:
            path = Path(d)/'in.wav'
            save_wav(path,generate("Two tones",fs=16000))
            with patch('signal_lab.page.q.QFileDialog.getOpenFileName',return_value=(str(path),'')):
                page.open_file()
                keep = page.audio
                self.assertEqual(keep.fs,16000)
                path.write_bytes(b'bad')
                page.open_file()
                self.assertIs(keep,page.audio)
                warning.assert_called_once()
        for i in range(page.view.count()):
            page.view.setCurrentIndex(i)
            app.processEvents()
        self.assertEqual(page.audit.rowCount(),9)
        with patch('audio_io.play_audio') as play, patch('audio_io.stop_playback'):
            page.play()
            play.assert_called_once_with(page.result.signal,16000)
            page.stop()
        owner._switch_to_recognition()
        owner._switch_to_signal_lab()
        self.assertIs(owner.signal_lab,page)
        self.assertIs(owner.audio_data,original)
        self.assertEqual(owner.segments,[(10,100)])
        self.assertEqual(owner.fs,8000)
