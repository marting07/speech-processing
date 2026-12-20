"""DSP kernels from elementary arithmetic. Time is always the last axis."""
from dataclasses import dataclass
import numpy as np

WINDOWS = ("Hamming", "Hann", "Blackman", "Kaiser", "Rectangular", "Legacy v1")


def _array(x, *, real=False, vector=False):
    a = np.asarray(x)
    if not a.ndim or not a.size or (vector and a.ndim != 1) or not np.isfinite(a).all():
        raise ValueError("Expected nonempty, finite samples.")
    if real and np.iscomplexobj(a):
        raise ValueError("Expected real samples.")
    return a.astype(float if real else complex, copy=False)


def window(name, n, beta=8.6):
    if name not in WINDOWS or not isinstance(n, int) or n < 1 or not 0 <= beta <= 50:
        raise ValueError("Invalid window, length or Kaiser beta.")
    if n == 1 or name == "Rectangular":
        return np.ones(n)
    u = np.arange(n)/(n-1)
    if name == "Legacy v1":
        return .54 - .46*np.cos(np.pi*np.arange(n)/n)
    if name == "Kaiser":
        # I0(x) = sum_k (x^2/4)^k / (k!)^2, including denominator at x=beta.
        z = beta**2 * np.append(u*(1-u), .25)
        term = np.ones_like(z)
        total = term.copy()
        for k in range(1, 101):
            term *= z/(k*k)
            total += term
            if term[-1] <= 1e-16*total[-1]:
                break
        return total[:-1]/total[-1]
    a, b, c = {"Hamming": (.54,.46,0), "Hann": (.5,.5,0),
               "Blackman": (.42,.5,.08)}[name]
    return a-b*np.cos(2*np.pi*u)+c*np.cos(4*np.pi*u)


def dft(x, inverse=False):
    """Direct O(N^2) reference; limit temporary storage to a block of rows."""
    x = _array(x, vector=True)
    n = len(x)
    y = np.empty(n, complex)
    exponent = (2j if inverse else -2j)*np.pi/n
    for start in range(0, n, 32):
        k = np.arange(start, min(start+32, n))
        y[start:start+32] = np.exp(exponent*(k[:,None]*np.arange(n) % n)) @ x
    return y/n if inverse else y


def idft(x):
    return dft(x, inverse=True)


def _radix2(x):
    n = x.shape[-1]
    j = np.arange(n)
    reverse = np.zeros(n, dtype=int)
    for _ in range(n.bit_length()-1):
        reverse = (reverse << 1) | (j & 1)
        j >>= 1
    y = np.ascontiguousarray(x[..., reverse], dtype=complex)
    width = 2
    while width <= n:
        half = width//2
        stage = y.reshape(-1, width)
        left = stage[:, :half].copy()
        right = stage[:, half:] * np.exp((-2j*np.pi/width)*np.arange(half))
        stage[:, :half] = left+right
        stage[:, half:] = left-right
        width *= 2
    return y


def fft(x):
    """Radix-2 butterflies, or Bluestein convolution for other sizes."""
    x = _array(x)
    n = x.shape[-1]
    if not n & (n-1):
        return _radix2(x)
    size = 1 << (2*n-2).bit_length()
    chirp = np.exp((-1j*np.pi/n)*(np.arange(n, dtype=np.int64)**2 % (2*n)))
    a = np.zeros((*x.shape[:-1], size), complex)
    a[..., :n] = x*chirp
    b = np.zeros(size, complex)
    b[:n] = chirp.conj()
    b[1-n:] = chirp[:0:-1].conj()
    product = _radix2(a)*_radix2(b)
    return chirp*_radix2(product.conj())[..., :n].conj()/size


def ifft(x):
    spectrum = _array(x)
    return fft(spectrum.conj()).conj()/spectrum.shape[-1]


def dct(x):
    """Orthonormal type II via a mirrored sequence of length 2N."""
    x = _array(x, real=True)
    n = x.shape[-1]
    y = fft(np.concatenate((x, x[..., ::-1]), axis=-1))[..., :n]
    c = (y*np.exp(-.5j*np.pi*np.arange(n)/n)).real / np.sqrt(2*n)
    c[..., 0] /= np.sqrt(2)
    return c


def idct(c):
    c = _array(c, real=True)
    n = c.shape[-1]
    y = np.zeros((*c.shape[:-1], 2*n), complex)
    y[..., :n] = np.sqrt(2*n)*c*np.exp(.5j*np.pi*np.arange(n)/n)
    y[..., 0] *= np.sqrt(2)
    y[..., n+1:] = y[..., n-1:0:-1].conj()
    return ifft(y)[..., :n].real


@dataclass(frozen=True)
class Spectrum:
    bins: np.ndarray
    weights: np.ndarray
    hop: int
    length: int


def stft(samples, weights, hop):
    """Centered full complex spectrum; include the tail and both boundaries."""
    x = _array(samples, real=True, vector=True)
    w = _array(weights, real=True, vector=True)
    n = len(w)
    if not isinstance(hop, int) or not 1 <= hop <= n:
        raise ValueError("Hop must be between 1 and the frame length.")
    count = 1 + (len(x)-1+hop-1)//hop
    padded = np.zeros((count-1)*hop+n)
    padded[n//2:n//2+len(x)] = x
    bins = np.empty((count,n), complex)
    for start in range(0,count,64):
        offsets = np.arange(start,min(start+64,count))*hop
        frames = padded[offsets[:,None]+np.arange(n)]
        bins[start:start+64] = fft(frames*w)
    return Spectrum(bins, w.copy(), hop, len(x))


def istft(spec):
    w, hop, n = spec.weights, spec.hop, len(spec.weights)
    y = np.zeros((len(spec.bins)-1)*hop+n)
    gain = np.zeros_like(y)
    for start in range(0,len(spec.bins),64):
        frames = ifft(spec.bins[start:start+64]).real*w
        for i, frame in enumerate(frames, start):
            s = slice(i*hop, i*hop+n)
            y[s] += frame
            gain[s] += w*w
    region = slice(n//2,n//2+spec.length)
    if np.min(gain[region]) < 1e-12:
        raise ValueError("Window and hop leave uncovered samples. Reduce hop.")
    return y[region]/gain[region]


def convolve(x, h, *, fast=False):
    x, h = _array(x, vector=True), _array(h, vector=True)
    length = len(x)+len(h)-1
    if fast:
        size = 1 << (length-1).bit_length()
        pair = np.zeros((2,size), complex)
        pair[0,:len(x)], pair[1,:len(h)] = x, h
        a, b = fft(pair)
        return ifft(a*b)[:length]
    out = np.zeros(length, complex)
    for k, weight in enumerate(h):
        out[k:k+len(x)] += weight*x
    return out


def correlate(x, y=None):
    """Full complex cross-correlation, lags -(len(y)-1) through len(x)-1."""
    y = _array(x if y is None else y, vector=True)
    return convolve(x, y[::-1].conj(), fast=True)


def filter_signal(x, numerator, denominator=(1.,)):
    """Direct form I with zero initial conditions and real coefficients."""
    x = _array(x, real=True, vector=True)
    b = _array(numerator, real=True, vector=True)
    a = _array(denominator, real=True, vector=True)
    if a[0] == 0:
        raise ValueError("The first denominator coefficient must be nonzero.")
    y = np.zeros_like(x)
    for i in range(len(x)):
        p, q = min(i+1, len(b)), min(i, len(a)-1)
        value = b[:p] @ x[i+1-p:i+1][::-1]
        if q:
            value -= a[1:q+1] @ y[i-q:i][::-1]
        y[i] = value/a[0]
    if not np.isfinite(y).all():
        raise ValueError("Non-finite filter output.")
    return y


def haar(x, levels):
    """Orthogonal Haar analysis. Carry an unpaired sample in the low band."""
    a = _array(x, real=True, vector=True)
    if not isinstance(levels, int) or levels < 1:
        raise ValueError("Expected a positive number of levels.")
    details = []
    for _ in range(levels):
        if len(a) < 2:
            raise ValueError("Too many Haar levels.")
        left, right = a[:-1:2], a[1::2]
        details.append((left-right)/np.sqrt(2))
        low = (left+right)/np.sqrt(2)
        a = np.append(low,a[-1]) if len(a)%2 else low
    return a, details


def inverse_haar(low, details):
    a = _array(low, real=True, vector=True)
    for d in reversed(details):
        d = _array(d, real=True, vector=True)
        if len(a)-len(d) not in (0,1):
            raise ValueError("Incompatible Haar bands.")
        x = np.empty(len(a)+len(d))
        x[:-1:2] = (a[:len(d)]+d)/np.sqrt(2)
        x[1::2] = (a[:len(d)]-d)/np.sqrt(2)
        if len(a) > len(d):
            x[-1] = a[-1]
        a = x
    return a


def mel_bank(n, fs, bands=15, low=80., high=None):
    """Triangular weights evaluated on the actual frequency grid, not rounded bins."""
    high = fs/2 if high is None else high
    if not 0 <= low < high <= fs/2 or n < 2 or bands < 1:
        raise ValueError("Invalid filter bank.")
    limits = np.log1p(np.array([low, high])/700)
    knots = 700*np.expm1(np.linspace(*limits,bands+2))
    f = np.arange(n//2+1)*fs/n
    l, m, r = knots[:-2,None], knots[1:-1,None], knots[2:,None]
    weights = np.maximum(0, np.minimum((f-l)/(m-l), (r-f)/(r-m)))
    if np.any(weights.sum(axis=1) == 0):
        raise ValueError("Filter narrower than the FFT grid. Increase frame length.")
    return weights
