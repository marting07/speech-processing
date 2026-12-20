"""Short-time all-pole estimates. No access to vowel labels or generator targets."""
from dataclasses import dataclass

import numpy as np

from .transforms import fft, window
from .pitch import _curves
from .vocal_tract import FS


def analysis_audio(samples, fs):
    """Windowed sinc interpolation onto the lab's 8 kHz analysis grid."""
    x = np.asarray(samples)
    if (x.ndim != 1 or x.dtype.kind not in "ifu" or not np.isfinite(x).all()
            or not 8000 <= fs <= 48000):
        raise ValueError("Expected finite mono PCM at 8-48 kHz.")
    if fs == FS:
        return x.astype(float,copy=True)
    ratio = fs/FS
    # Filter centered at the output time: no causal delay in the timestamps.
    radius = int(np.ceil(18*ratio))
    offsets = np.arange(-radius,radius+1)
    out = np.empty(int(np.ceil(len(x)/ratio)))
    for first in range(0,len(out),512):
        t = np.arange(first,min(len(out),first+512))*ratio
        index = np.rint(t).astype(int)[:,None]+offsets
        delta = t[:,None]-index
        theta = np.pi*(.94/ratio)*delta
        weights = np.divide(np.sin(theta),theta,out=np.ones_like(theta),where=theta!=0)
        weights *= .5+.5*np.cos(np.pi*delta/(radius+1))
        weights[(index<0)|(index>=len(x))] = 0
        out[first:first+len(t)] = (x[index.clip(0,len(x)-1)]*weights).sum(1)/weights.sum(1)
    return out


def lpc(frame, order):
    """Return the monic denominator [1,a1,...,ap] and residual RMS."""
    if not 1 <= order < len(frame):
        raise ValueError("Invalid LPC order.")
    r = np.array([frame[:len(frame)-k] @ frame[k:] for k in range(order+1)])
    if not np.isfinite(r).all() or r[0] <= 0:
        raise ValueError("No finite energy.")
    error = r[0]*(1+1e-8)
    a = np.ones(1)
    for i in range(1,order+1):
        reflection = -(a @ r[i:0:-1])/error
        if not abs(reflection) < 1:
            raise ValueError("Unstable LPC recursion.")
        a = np.append(a,0.)+reflection*np.append(0.,a[::-1])
        error *= 1-reflection**2
    return a, np.sqrt(error/len(frame))


def _polyval(a, z):
    value = np.ones_like(z)
    for c in a[:,1:].T:
        value = value*z + c[:,None]
    return value


def durand_kerner(coefficients, iterations=96):
    """One real polynomial per row, descending powers. NaNs mark unresolved rows."""
    a = np.asarray(coefficients)
    if (a.ndim != 2 or a.shape[1] < 2 or a.dtype.kind not in 'fiu'
            or not np.isfinite(a).all() or np.any(a[:,0] == 0) or iterations < 1):
        raise ValueError("Expected real polynomials with nonzero leading coefficients.")
    a = a/a[:,:1]
    p = a.shape[1]-1
    initial = 1.1*np.exp((2j*np.pi/p)*(np.arange(p)+.31))
    roots = np.full((len(a),p),np.nan+1j*np.nan)
    active = np.arange(len(a))
    z = np.tile(initial,(len(a),1))
    diag = np.arange(p)
    # Compute every correction from the same previous iterate (Jacobi update).
    for _ in range(iterations):
        if not len(active):
            break
        with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
            differences = z[:,:,None]-z[:,None,:]
            differences[:,diag,diag] = 1.
            step = _polyval(a[active],z)/differences.prod(axis=-1)
            z -= step
            done = ((np.abs(step).max(1) < 1e-9)
                    & (np.abs(_polyval(a[active],z)).max(1) < 1e-8))
        roots[active[done]] = z[done]
        keep = ~done & np.isfinite(z).all(1)
        z,active = z[keep],active[keep]
    return roots


def resonances(roots):
    """Return ordered frequencies and pole bandwidths, or abstain on incomplete sets."""
    positive = roots[(roots.imag>1e-7) & (np.abs(roots)<1.)]
    frequency = FS*np.angle(positive)/(2*np.pi)
    width = -FS*np.log(np.abs(positive))/np.pi
    keep = (frequency>=100) & (frequency<=3750) & (width>=10) & (width<=600)
    indices = np.flatnonzero(keep)
    if len(indices) < 3:
        return np.full((2,3),np.nan)
    # Extra poles from higher-order fits: retain three narrow resonances.
    indices = indices[np.argsort(width[indices])[:3]]
    indices = indices[np.argsort(frequency[indices])]
    if np.min(np.diff(frequency[indices])) < 100:
        return np.full((2,3),np.nan)
    return np.stack((frequency[indices],width[indices]))


def smooth(measured, dt, q=4e9, r=400.):
    """Six states [F1,F2,F3,dF1,dF2,dF3]; three scalar observation updates."""
    if not np.isfinite([dt,q,r]).all() or min(dt,q,r) <= 0:
        raise ValueError("Expected finite positive dt, Q and R.")
    transition = np.eye(6)
    transition[:3,3:] = dt*np.eye(3)
    g = np.vstack((.5*dt*dt*np.eye(3),dt*np.eye(3)))
    process = q*(g @ g.T)
    result = np.full((len(measured),6),np.nan)
    state = None
    for i,obs in enumerate(measured):
        if not np.isfinite(obs).all():
            state = None
            continue
        if state is not None:
            state = transition @ state
            cov = transition @ cov @ transition.T + process
            if np.max(np.abs(obs-state[:3])) > 350:
                state = None
        if state is None:
            state = np.r_[obs,np.zeros(3)]
            cov = np.diag([r]*3+[1e6]*3)
        else:
            for j in range(3):
                gain = cov[:,j]/(cov[j,j]+r)
                state += gain*(obs[j]-state[j])
                h = np.eye(6)
                h[:,j] -= gain
                cov = h @ cov @ h.T + r*gain[:,None]*gain
            if np.any(np.diff(state[:3]) <= 0):
                state = np.r_[obs,np.zeros(3)]
                cov = np.diag([r]*3+[1e6]*3)
        result[i] = state
    return result


@dataclass(frozen=True)
class Formants:
    times: np.ndarray
    measured: np.ndarray
    bandwidth: np.ndarray
    states: np.ndarray
    frames: np.ndarray
    coefficients: np.ndarray
    rms: np.ndarray

    def spectrum(self, i):
        """Pre-emphasized spectrum and fitted envelope, each relative to its own peak."""
        def relative(x):
            return 20*np.log10(np.maximum(x/max(x.max(),1e-15),1e-5))

        size = 1024
        padded = np.zeros((2,size))
        padded[0,:self.frames.shape[1]] = self.frames[i]
        valid = np.isfinite(self.rms[i])
        if valid:
            padded[1,:self.coefficients.shape[1]] = self.coefficients[i]
        mag = np.abs(fft(padded)[:,:size//2+1])
        envelope = relative(self.rms[i]/np.maximum(mag[1],1e-15)) if valid else None
        return np.arange(mag.shape[1])*FS/size, relative(mag[0]), envelope


def analyze_formants(samples, fs, frame_ms=30, hop_ms=10, order=6):
    """Estimate complete triplets only. No interpolation across invalid frames."""
    if not 20 <= frame_ms <= 40 or not 5 <= hop_ms <= 15 or order not in (6,8,10,12):
        raise ValueError("Invalid frame, hop or order.")
    x = analysis_audio(samples,fs)
    n,hop = round(FS*frame_ms/1000),round(FS*hop_ms/1000)
    starts = np.arange(0,len(x)-n+1,hop)
    raw = x[starts[:,None]+np.arange(n)]
    raw -= raw.mean(axis=1,keepdims=True)
    x[1:] -= .97*x[:-1]
    frames = x[starts[:,None]+np.arange(n)]
    frames -= frames.mean(axis=1,keepdims=True)
    frames *= window("Hamming",n)
    coeff = np.full((len(starts),order+1),np.nan)
    rms = np.full(len(starts),np.nan)
    for i in np.flatnonzero(raw.std(axis=1)>1e-5):
        try:
            coeff[i],rms[i] = lpc(frames[i],order)
        except ValueError:
            continue
    valid = np.flatnonzero(np.isfinite(rms))
    measured = np.full((len(starts),3),np.nan)
    bandwidth = np.full_like(measured,np.nan)
    if len(valid):
        # Reject unstructured noise and poles in bands with negligible excitation.
        ac,_ = _curves(raw[valid],min(n//2,100))
        magnitude = np.abs(fft(frames[valid])[:,:n//2+1])
        freq = np.arange(magnitude.shape[1])*FS/n
        for j,(i,poles) in enumerate(zip(valid,durand_kerner(coeff[valid]),strict=True)):
            f,b = resonances(poles)
            if not np.isfinite(f).all() or ac[j,16:].max() < .35:
                continue
            threshold = magnitude[j].max()*10**(-45/20)
            if all(magnitude[j,np.abs(freq-center)<=180].max() >= threshold for center in f):
                measured[i],bandwidth[i] = f,b
    return Formants((starts+(n-1)/2)/FS,measured,bandwidth,
                    smooth(measured,hop/FS),frames,coeff,rms)
