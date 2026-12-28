"""T.3: frame positions and multi-head self-attention, without a classifier."""
import numpy as np

from experiments.transformer_attention import _check_mask, _finite, _real, scaled_dot_product


def sinusoidal_positions(valid, width):
    """Compact valid-frame positions. Padding consumes no time and adds no signal."""
    mask = np.asarray(valid)
    if mask.ndim != 2 or not mask.size or type(width) is not int or width < 1:
        raise ValueError("Expected a nonempty (batch, time) mask and positive width")
    _check_mask(mask, mask.shape, False)
    positions = np.cumsum(mask, axis=1)-1
    periods = 10000.**(np.arange(0, width, 2)/width)
    angles = positions[..., None]/periods
    result = np.empty((*mask.shape, width))
    result[..., ::2] = np.sin(angles)
    result[..., 1::2] = np.cos(angles[..., :width//2])
    result[~mask] = 0.
    return result


def multi_head_attention(x, wq, wk, wv, wo, valid, *, heads, causal=False):
    """Input already embedded (including positions if desired); weights are B,H,T,T."""
    x = _real(x, 3)
    batch, time, width = x.shape
    valid = _check_mask(valid, (batch, time), causal)
    if type(heads) is not int or heads <= 0 or width % heads:
        raise ValueError("Head count must be a positive divisor of model width")
    matrices = tuple(_real(w, 2) for w in (wq, wk, wv, wo))
    if any(w.shape != (width, width) for w in matrices):
        raise ValueError("Expected square projections matching model width")
    x = np.where(valid[..., None], x, 0.)
    depth = width//heads

    def project(w):
        # Fold heads into the batch so the frozen T.2 kernel scales by sqrt(depth).
        split = _finite(x @ w).reshape(batch, time, heads, depth)
        return split.swapaxes(1, 2).reshape(batch*heads, time, depth)

    with np.errstate(over="ignore", invalid="ignore"):
        q, k, v = map(project, matrices[:3])
        values, weights = scaled_dot_product(q, k, v, np.repeat(valid, heads, axis=0),
                                             causal=causal)
        joined = values.reshape(batch, heads, time, depth).swapaxes(1, 2)
        output = _finite(joined.reshape(batch, time, width) @ matrices[3])
    return output, weights.reshape(batch, heads, time, time)
