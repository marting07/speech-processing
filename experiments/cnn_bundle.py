"""Read a bounded, digest-verified numeric inference checkpoint."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from zipfile import BadZipFile, ZipFile

import numpy as np

from experiments.temporal_cnn import TemporalCNN


FORMAT = "speech-temporal-cnn"
VERSION = 1
MAX_BYTES = 16 * 1024 * 1024
MAX_METADATA = 16384
MAX_CHECKPOINT_BYTES = MAX_BYTES + MAX_METADATA + 65536
ARRAY_NAMES = ("mean", "std", "conv_w", "conv_b", "out_w", "out_b")
META_KEYS = {"format", "version", "labels", "feature_config", "width", "chunks", "hidden", "dtype", "input_dim"}
FLOAT_DTYPES = {"float32": np.dtype("<f4"), "float64": np.dtype("<f8")}


@dataclass(frozen=True)
class CNNBundle:
    model: TemporalCNN
    labels: tuple[str, ...]
    feature_config: dict

    def predict_labels(self, rows):
        return tuple(self.labels[i] for i in self.model(rows))


def _positive_int(value, maximum):
    return type(value) is int and 1 <= value <= maximum


def _validate_json(value):
    if isinstance(value, dict):
        if not all(type(k) is str and k for k in value):
            raise ValueError("CNN metadata keys must be nonempty strings")
        for item in value.values():
            _validate_json(item)
    elif isinstance(value, list):
        for item in value:
            _validate_json(item)
    elif type(value) not in (str, int, float, bool, type(None)):
        raise ValueError("CNN preprocessing metadata must use JSON values")
    elif type(value) is float and not np.isfinite(value):
        raise ValueError("CNN metadata must be finite")


def _schema(meta):
    if not isinstance(meta, dict) or set(meta) != META_KEYS or meta["format"] != FORMAT:
        raise ValueError("Invalid CNN bundle metadata")
    if type(meta["version"]) is not int or meta["version"] != VERSION:
        raise ValueError("Unsupported CNN bundle version")
    labels, cfg = meta["labels"], meta["feature_config"]
    if (not isinstance(labels, list) or not 1 < len(labels) <= 1024
            or any(type(label) is not str or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Invalid CNN label map")
    if not isinstance(cfg, dict) or not cfg:
        raise ValueError("Missing CNN preprocessing metadata")
    _validate_json(cfg)
    d, width, chunks, hidden = (meta[k] for k in ("input_dim", "width", "chunks", "hidden"))
    if (not _positive_int(d, 1024) or not _positive_int(width, 63) or width % 2 != 1
            or not _positive_int(chunks, 128) or not _positive_int(hidden, 2048)
            or not isinstance(meta["dtype"], str) or meta["dtype"] not in FLOAT_DTYPES):
        raise ValueError("Invalid CNN architecture")
    dtype = FLOAT_DTYPES[meta["dtype"]]
    c = len(labels)
    shapes = dict(zip(ARRAY_NAMES, ((d,), (d,), (width*d, hidden), (hidden,), (chunks*hidden,c), (c,)), strict=True))
    if sum(np.prod(shape)*dtype.itemsize for shape in shapes.values()) > MAX_BYTES:
        raise ValueError("CNN bundle exceeds size limit")
    return shapes, dtype


def _require_array(name, array, shape, dtype):
    if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
        raise ValueError(f"Invalid CNN array: {name}")
    if name == "std" and np.any(array <= 0):
        raise ValueError("CNN normalization deviations must be positive")


def _read_array(bundle, name, expected_shape, dtype, maximum):
    key = name + ".npy"
    info = bundle.getinfo(key)
    if not 0 < info.file_size <= maximum + 4096:
        raise ValueError(f"CNN array size exceeds bound: {name}")
    with bundle.open(info) as entry:
        if np.lib.format.read_magic(entry) != (1, 0):
            raise ValueError(f"Unsupported array encoding: {name}")
        shape, fortran, stored_dtype = np.lib.format.read_array_header_1_0(entry, max_header_size=4096)
        # Check the declared allocation before accepting the byte payload.
        if expected_shape is None:
            if len(shape) != 1 or not _positive_int(shape[0], MAX_METADATA):
                raise ValueError(f"Invalid CNN metadata dimensions: {name}")
        elif shape != expected_shape:
            raise ValueError(f"Invalid CNN array dimensions: {name}")
        size = int(np.prod(shape)) * dtype.itemsize
        if stored_dtype != dtype or fortran or size > maximum or info.file_size - entry.tell() != size:
            raise ValueError(f"Invalid CNN array encoding: {name}")
        body = entry.read(size)
        if len(body) != size:
            raise ValueError(f"Truncated CNN array: {name}")
    return np.frombuffer(body, dtype=dtype).reshape(shape)


def _unique_json_keys(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError("Duplicate CNN metadata key")
        out[key] = value
    return out


def load_cnn_bundle(payload: bytes, *, expected_sha256: str) -> CNNBundle:
    """Parse a user-provided checkpoint only after checking its known digest."""
    if not 0 < len(payload) <= MAX_CHECKPOINT_BYTES:
        raise ValueError("CNN checkpoint is empty or exceeds the size limit.")
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("CNN checkpoint SHA-256 does not match.")
    try:
        with ZipFile(BytesIO(payload)) as bundle:
            expected = {k + ".npy" for k in (*ARRAY_NAMES, "metadata")}
            names = bundle.namelist()
            if len(names) != len(expected) or set(names) != expected:
                raise ValueError("Unexpected or duplicate entries in CNN bundle")
            metadata = _read_array(bundle, "metadata", None, np.dtype(np.uint8), MAX_METADATA)
            meta = json.loads(metadata.tobytes().decode("utf-8"), object_pairs_hook=_unique_json_keys)
            shapes, dtype = _schema(meta)
            arrays = {}
            for key, shape in shapes.items():
                arrays[key] = _read_array(bundle, key, shape, dtype, int(np.prod(shape))*dtype.itemsize)
                _require_array(key, arrays[key], shape, dtype)
    except (BadZipFile, EOFError, RecursionError, UnicodeError, NotImplementedError, RuntimeError) as exc:
        raise ValueError("Invalid CNN bundle") from exc
    model = TemporalCNN(arrays["mean"], arrays["std"], tuple(arrays[key] for key in ARRAY_NAMES[2:]),
                        meta["width"], meta["chunks"])
    return CNNBundle(model, tuple(meta["labels"]), meta["feature_config"])
