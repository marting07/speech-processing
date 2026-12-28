"""T.10 private inference snapshots for the two fixed T.6 frontends."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments import transformer_development as dev
from experiments.transformer_encoder import WordEncoder

CHANNELS = {"log_mel": (0, 24), "mfcc": (1, 13)}
ARCH = dict(width=16, heads=4, hidden=32, layers=2)


def _template(profile):
    if profile not in CHANNELS:
        raise ValueError("Unknown T.6 profile")
    width = CHANNELS[profile][1]
    return WordEncoder(width, len(dev.LABELS), **ARCH)


@dataclass(frozen=True)
class Snapshot:
    profile: str
    model: WordEncoder
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def from_training(cls, profile, model, train):
        """Use only the unnormalized, unpadded accepted training matrices."""
        frames = np.concatenate(train)
        scale = np.where(np.ptp(frames, axis=0) == 0, 1., frames.std(axis=0))
        result = cls(profile, model, frames.mean(axis=0), scale)
        result._arrays()
        return result

    def _arrays(self):
        expected = _template(self.profile)
        if (type(self.model) is not WordEncoder or self.model.heads != expected.heads
                or self.model.layers != expected.layers or self.model.params.keys() != expected.params.keys()):
            raise ValueError("Wrong encoder")
        vector = np.empty(CHANNELS[self.profile][1])
        arrays = dict(mean=self.mean, scale=self.scale, **self.model.params)
        for name, ref in dict(mean=vector, scale=vector, **expected.params).items():
            x = arrays[name]
            if (not isinstance(x, np.ndarray) or x.dtype != np.float64 or x.shape != ref.shape
                    or not np.isfinite(x).all()):
                raise ValueError("Invalid checkpoint tensor")
        if not (self.scale > 0).all():
            raise ValueError("Invalid normalization")
        return arrays

    def forward(self, matrices):
        if not len(matrices) or any(item.ndim != 2 or not len(item) or item.shape[1] != self.mean.size
                                    for item in matrices):
            raise ValueError("Wrong acoustic input")
        x, mask = dev.pack([(item-self.mean)/self.scale for item in matrices])
        return self.model.forward(x, mask)

    def recognize(self, samples, rate):
        x = np.asarray(samples)
        if rate != 8000 or x.ndim != 1 or x.dtype.kind != "f" or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected finite mono floating point audio at 8 kHz")
        cut, reason = dev.corpus.profile.energy_cut(x.astype(np.float64))
        if cut is None:
            return None, reason
        matrix = dev.features(cut)[CHANNELS[self.profile][0]]
        logits, _ = self.forward([matrix])
        return dev.LABELS[int(logits.argmax())], reason


def _header(profile, arrays):
    # Construct locally even on load: the file cannot supply shapes or allocation sizes.
    metadata = dict(format="isolated-transformer-v1", frontend="T6-energy-v1-8000",
                    profile=profile, labels=dev.LABELS, encoder=ARCH, dtype="<f8",
                    normalization="train-frame-population", tensors=[
                        (key, arrays[key].shape) for key in sorted(arrays)])
    return json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("ascii")+b"\n"


def save(snapshot, path):
    """Publish a complete private file without replacing an existing entry."""
    arrays = snapshot._arrays()
    data = _header(snapshot.profile, arrays)+b"".join(
        arrays[k].astype("<f8", copy=False).tobytes() for k in sorted(arrays))
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory)/"snapshot"
        with os.fdopen(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, path)
    return sha256(data).hexdigest()


def load(path, profile, digest):
    """Require a trusted external SHA-256 and exact fixed schema. No pickle."""
    model = _template(profile)
    width = CHANNELS[profile][1]
    result = Snapshot(profile, model, np.zeros(width), np.ones(width))
    arrays = result._arrays()
    header = _header(profile, arrays)
    size = len(header)+sum(x.nbytes for x in arrays.values())
    with Path(path).open("rb") as f:
        data = f.read(size+1)
    if len(data) != size or not data.startswith(header) or sha256(data).hexdigest() != digest:
        raise ValueError("Incompatible or damaged checkpoint")
    offset = len(header)
    for name in sorted(arrays):
        target = arrays[name]
        target.flat[:] = np.frombuffer(data, dtype="<f8", count=target.size, offset=offset)
        offset += target.nbytes
    result._arrays()
    return result
