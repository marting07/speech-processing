"""Measurements for the lab, independent of the recognizer's extraction profiles."""
from dataclasses import dataclass

import numpy as np

from . import transforms as tr


@dataclass(frozen=True)
class Analysis:
    offset: int
    signal: np.ndarray
    spec: tr.Spectrum
    frequencies: np.ndarray
    magnitude_db: np.ndarray
    frame_index: int
    mel: np.ndarray
    cepstra: np.ndarray
    correlation: np.ndarray
    errors: dict


def _error(a, b):
    return float(np.max(np.abs(a-b)))


def analyze(audio, window_name="Hamming", frame_ms=30, hop_ms=10, offset_s=0.):
    """Audit the frame centered at or immediately before the viewport midpoint."""
    fs = audio.fs
    n, hop = round(fs*frame_ms/1000), round(fs*hop_ms/1000)
    if not 20 <= frame_ms <= 40 or not 5 <= hop_ms <= 15 or offset_s < 0:
        raise ValueError("Expected 20-40 ms frames and 5-15 ms hop.")
    offset = round(offset_s*fs)
    x = audio.samples[offset:offset+2*fs]
    if not len(x):
        raise ValueError("No audio at this offset.")
    w = tr.window(window_name,n)
    spec = tr.stft(x, w, hop)
    k = len(x)//2//hop
    start = k*hop-n//2
    frame = np.zeros(n)
    a, b = max(0,start), min(len(x),start+n)
    frame[a-start:b-start] = x[a:b]
    frame *= w
    bins = spec.bins[:, :n//2+1]
    f = np.arange(bins.shape[1])*fs/n
    amplitude = np.abs(bins)/w.sum()
    amplitude[:,1:1+(n-1)//2] *= 2
    db = 20*np.log10(np.maximum(amplitude,1e-6))
    mel = (np.abs(bins)**2/n) @ tr.mel_bank(n,fs).T
    coeff = tr.dct(np.log(np.maximum(mel,1e-12)))
    low, details = tr.haar(frame,3)
    reference = tr.dft(frame)
    kernel = np.array([1.,-.97])
    correlation = tr.correlate(frame).real
    energy = frame @ frame
    errors = {
        "FFT vs direct DFT": _error(spec.bins[k],reference),
        "DFT / IDFT": _error(tr.idft(reference),frame),
        "FFT / IFFT": _error(tr.ifft(spec.bins[k]),frame),
        "Parseval (energy)": abs(energy - (np.abs(spec.bins[k])**2).sum()/n),
        "STFT / ISTFT (view)": _error(tr.istft(spec),x),
        "DCT / IDCT (log Mel)": _error(tr.idct(coeff),np.log(np.maximum(mel,1e-12))),
        "Haar / inverse (3 levels)": _error(tr.inverse_haar(low, details),frame),
        "Direct vs FFT convolution": _error(tr.convolve(frame,kernel),
                                            tr.convolve(frame,kernel,fast=True)),
        "Autocorrelation R(0)": abs(correlation[n-1]-energy),
    }
    return Analysis(offset,x,spec,f,db,k,mel,coeff,correlation,errors)
