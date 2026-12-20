"""4.10: experimental LPC coefficients. No references or noise labels in inference."""
import numpy as np

from . import robust_lpc as frozen
from .pole_models import FS, ORDERS, prepare
from .transforms import ifft

CONTROLS = ("Burg", "LPC-B", "LPC-C")
VARIANTS = ("LPC-E", "LPC-F", "LPC-G", "LPC-H")
BANKS = (*CONTROLS, *VARIANTS)
MAX_ORDER = max(ORDERS)


def extend(a, k):
    padded = np.column_stack((a, np.zeros(len(a))))
    return padded + k[:, None]*padded[:, ::-1]


def levinson(lags):
    """Solve all nested autocorrelation systems with relative diagonal loading."""
    r = np.array(lags, dtype=float, copy=True)
    if (r.ndim != 2 or r.shape[1] <= MAX_ORDER or not np.isfinite(r).all()
            or np.any(r[:, 0] <= 0)):
        raise ValueError("Expected finite positive-energy autocorrelations")
    r[:, 0] *= 1.+1e-8
    energy = r[:, 0].copy()
    a = np.ones((len(r), 1))
    result = {}
    for p in range(1, MAX_ORDER+1):
        k = -(a*r[:, p:0:-1]).sum(axis=1)/energy
        if not np.isfinite(k).all() or np.any(abs(k) >= 1):
            raise ArithmeticError("Non-positive autocorrelation system")
        a = extend(a, k)
        energy *= 1.-k*k
        if p in ORDERS:
            result[p] = a
    return result


def adaptive_correlation(power, floor, active):
    """E: bound subtracted power per bin to preserve a positive residual spectrum."""
    q = floor.copy()
    background = np.empty_like(power)
    for i, obs in enumerate(power):
        rate = np.where(obs <= q, .20, .02)
        q += rate*(obs-q)
        background[i] = np.minimum(.95*q, .98*obs)
    observed = ifft(power[active]).real[:, :MAX_ORDER+1]
    noise = ifft(background[active]).real[:, :MAX_ORDER+1]
    return levinson(observed-noise)


def iterative_burg(frames):
    """F: reweight the residual pair after each trial reflection, not its inputs."""
    a = np.ones((len(frames), 1))
    forward = backward = frames
    result = {}
    for p in range(1, MAX_ORDER+1):
        u, v = forward[:, 1:], backward[:, :-1]
        cross, energy = -2*u*v, u*u+v*v
        weights = np.ones_like(u)
        for step in range(4):
            k = (weights*cross).sum(1)/np.maximum((weights*energy).sum(1), 1e-30)
            k = np.clip(k, -.999999, .999999)
            forward, backward = u+k[:, None]*v, v+k[:, None]*u
            if step < 3:
                norm = np.sqrt(forward**2+backward**2)
                cutoff = 1.5*np.maximum(np.median(norm, axis=1, keepdims=True), 1e-15)
                weights = np.minimum(1., cutoff/np.maximum(norm, 1e-15))
        a = extend(a, k)
        if p in ORDERS:
            result[p] = a
    return result


def solve_ldlt(matrix, rhs):
    """Batched LDL-transpose factorization of positive definite normal matrices."""
    n, p = rhs.shape
    if matrix.shape != (n, p, p) or not np.isfinite(rhs).all() or not np.isfinite(matrix).all():
        raise ValueError("Invalid system")
    lower = np.zeros((n, p, p))
    diag = np.empty((n, p))
    x = np.array(rhs, dtype=float, copy=True)
    for j in range(p):
        row = lower[:, j, :j]
        weighted = row*diag[:, :j]
        pivot = matrix[:, j, j]-(row*weighted).sum(1)
        if np.any(pivot <= 0):
            raise ArithmeticError("Non-positive LDL pivot")
        diag[:, j] = pivot
        tail = (lower[:, j+1:, :j]*weighted[:, None, :]).sum(2)
        lower[:, j+1:, j] = (matrix[:, j+1:, j]-tail)/pivot[:, None]
        x[:, j] -= (row*x[:, :j]).sum(1)
    x /= diag
    for j in range(p-1, -1, -1):
        x[:, j] -= (lower[:, j+1:, j]*x[:, j+1:]).sum(1)
    return x


def modified_covariance(frames):
    """G: add forward and reversed Gram matrices before solving each order."""
    result = {}
    for p in ORDERS:
        segments = np.stack([frames[:, j:frames.shape[1]-p+j] for j in range(p+1)], axis=2)
        gram = segments.transpose(0, 2, 1) @ segments
        joint = gram + gram[:, ::-1, ::-1]
        matrix = joint[:, 1:, 1:].copy()
        idx = np.arange(p)
        matrix[:, idx, idx] += .001*matrix[:, idx, idx].mean(1, keepdims=True)
        predictor = solve_ldlt(matrix, -joint[:, 1:, 0])
        result[p] = np.column_stack((np.ones(len(frames)), predictor))
    return result


def spectral_weighting(power, floor):
    """H: minimize the frequency-weighted prediction error via its normal lags."""
    def smooth(x):
        return (np.roll(x, 1, axis=-1)+2*x+np.roll(x, -1, axis=-1))*.25

    observed = smooth(power)
    total = observed+smooth(floor)
    ratio = np.divide(observed, total, out=np.zeros_like(observed), where=total > 0)
    weighted = power*(.05+.95*ratio**2)
    return levinson(ifft(weighted).real[:, :MAX_ORDER+1])


def coefficients(panel):
    active = panel.periodic
    if not active.any():
        return {name: {} for name in BANKS}
    controls, _ = frozen.estimators(panel)
    spectrum, floor = frozen.noise_profile(panel.frames)
    power = abs(spectrum)**2
    frames = panel.frames[active]
    models = {k: controls[k] for k in CONTROLS}
    models["LPC-E"] = adaptive_correlation(power, floor, active)
    models["LPC-F"] = iterative_burg(frames)
    models["LPC-G"] = modified_covariance(frames)
    models["LPC-H"] = spectral_weighting(power[active], floor)
    for bank in models.values():
        for p in ORDERS:
            a = bank[p]
            if a.shape != (len(frames), p+1) or not np.isfinite(a).all() or not (a[:, 0] == 1).all():
                raise ArithmeticError("Invalid LPC coefficients")
    return models


def infer(audio):
    panel = prepare(audio, FS)
    if not len(panel.times):
        raise ValueError("Expected a complete analysis frame")
    models = coefficients(panel)
    return panel.times, {k: frozen.track_bank(panel, v) for k, v in models.items()}
