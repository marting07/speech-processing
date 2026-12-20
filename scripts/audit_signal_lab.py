"""Offline, synthetic-only audit. Historic extraction functions are read-only oracles."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speech_dsp as old
from signal_lab import transforms as tr
from signal_lab.analysis import analyze
from signal_lab.sources import generate


def lpc_reconstruction(frames, weights, hop, order=12):
    """Solve the normal equations by reflection coefficients, then invert the residual."""
    length = (len(frames)-1)*hop + len(weights)
    output = np.zeros(length)
    gain = np.zeros(length)
    predictors = []
    for i, frame in enumerate(frames*weights):
        r = tr.correlate(frame).real[len(frame)-1:len(frame)+order]
        error = max(r[0], 1e-12)
        a = np.ones(1)
        for k in range(1,order+1):
            reflection = -(a @ r[k:0:-1])/error
            a = np.append(a,0) + reflection*np.append(0,a[::-1])
            error *= max(1e-12, 1-reflection**2)
        predictors.append(-a[1:])
        residual = tr.filter_signal(frame,a)
        restored = tr.filter_signal(residual,[1.],a)
        region = slice(i*hop, i*hop+len(weights))
        output[region] += restored*weights
        gain[region] += weights**2
    return np.array(predictors), tr.filter_signal(output/(gain+1e-12),[1.],[1.,-.97])


def ricker_energies(frames):
    """Reproduce the legacy centered convolution via linear FFT convolution."""
    n = frames.shape[1]
    energies = []
    for scale in range(6,25):
        radius = 4*scale
        u = np.arange(-radius,radius+1)/scale
        wave = (1-u*u)*np.exp(-.5*u*u)
        wave /= np.sqrt(wave @ wave)+1e-12
        size = 1 << (n+len(wave)-2).bit_length()
        data = np.zeros((len(frames)+1,size))
        data[:-1,:n] = frames
        data[-1,:len(wave)] = wave
        z = tr.fft(data)
        centered = tr.ifft(z[:-1]*z[-1]).real[:,radius:radius+n]
        energies.append(np.log(np.sum(centered**2,axis=1)+1e-12))
    return np.array(energies).T


def historical_mel(n, fs):
    # Match the old extractor's floor((N+1)*Hz/fs) convention, not the lab grid.
    mel = 2595*np.log10(1+np.array([80.,fs/2])/700)
    hz = 700*(10**(np.linspace(*mel,17)/2595)-1)
    edges = np.floor((n+1)*hz/fs)
    k = np.arange(n//2+1)
    rows = []
    for l, m, r in zip(edges,edges[1:],edges[2:]):
        rows.append(np.maximum(0,np.minimum((k-l)/(m-l+1e-12),(r-k)/(r-m+1e-12))))
    return np.array(rows)


def historical_errors(x):
    fs, n, hop = 8000, 240, 80
    v1, v2 = tr.window("Legacy v1",n), tr.window("Hamming",n)
    pre = tr.convolve(x,[1,-.97]).real[:len(x)]
    starts = np.arange(0,len(x)-n+1,hop)
    frames = pre[starts[:,None]+np.arange(n)]
    spectrum = tr.fft(frames*v1)
    mag = np.abs(spectrum[:,:n//2+1])
    f = np.arange(mag.shape[1])*fs/n
    bark = np.stack([np.sum(mag[:,(lo<=f)&(f<hi)]**2,axis=1)
                     for lo,hi in old.BARK_BAND_LIMITS_HZ],axis=1)
    cep = tr.ifft(np.log(np.abs(spectrum)+1e-12)).real
    errors = {}

    def compare(name, current, expected):
        if current.shape != expected.shape:
            raise ValueError("Shape mismatch: "+name)
        errors[name] = float(np.max(np.abs(current-expected)))

    compare("Spectrogram (legacy scaling)", mag/v1.sum(), old.compute_spectrogram(x,fs))
    compare("Bark (legacy bands)", bark, old.compute_bark_band_energies(x,fs))
    compare("Cepstrum (legacy)", cep[:,:160], old.compute_cepstrogram(x,fs))
    compare("Ricker energies", ricker_energies(frames*v1), old.compute_wavelet_features(x,fs))
    bank = historical_mel(n,fs)
    coeffs = []
    for version, w in enumerate([v1,v2],1):
        p = np.abs(tr.fft(frames*w)[:,:n//2+1])**2/n
        e = p @ bank.T
        coeffs.append(tr.dct(np.log(np.where(e==0,1e-12,e))))
        compare(f"MFCC v{version}", coeffs[-1], old.compute_mfcc(x,fs,extraction_version=version))
    synth = old.synthesize_lpc_speech(x,fs)
    predictors, restored = lpc_reconstruction(frames,v1,hop)
    compare("LPC coefficients", predictors, old.compute_lpc_features(x,fs))
    compare("LPC vs independent synthesis", restored, synth)
    compare("LPC reconstruction (covered prefix)", synth, x[:starts[-1]+n])
    print(f"Complete frames: {len(frames)}; historical LPC tail omitted: {len(x)-len(synth)} samples")
    for label,w in (("v1",v1),("v2",v2)):
        print(f"{label}: endpoints {w[0]:.8f}, {w[-1]:.8f}; mirror error {max(abs(w-w[::-1])):.8f}")
    print(f"MFCC v1 vs v2 RMS difference: {np.sqrt(np.mean((coeffs[0]-coeffs[1])**2)):.6g}")
    return errors


def main():
    source = generate("Chirp",frequency=150,second=3200,seconds=1.037,seed=13,snr_db=15)
    print("Synthetic sweep: 8000 Hz, 8296 samples, 150-3200 Hz, 15 dB, seed 13")
    errors = historical_errors(source.samples)
    for name, err in errors.items():
        print(f"{name}: {err:.3e}")
        if not np.isfinite(err) or err > 1e-8:
            raise SystemExit("Historical parity failed")
    results = {}
    runs = 0
    for fs in (8000,16000,44100,48000):
        tone = generate("Two tones",fs=fs,seconds=.103,seed=13,snr_db=20)
        for name in tr.WINDOWS:
            a = analyze(tone,name)
            runs += 1
            for key, err in a.errors.items():
                if not np.isfinite(err) or err > 1e-9:
                    raise SystemExit(f"{key} failed at {fs} Hz, {name}")
                results[key] = max(results.get(key,0.),err)
    print(f"Lab: worst absolute errors across {runs} cases")
    for name, err in results.items():
        print(f"{name}: {err:.3e}")


if __name__ == "__main__":
    main()
