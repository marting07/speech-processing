"""Read-only CV7 development prefix and frozen energy-v1 recognizers for 6.7."""
from collections import Counter
from contextlib import contextmanager
import ctypes
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from experiments import cnn_file_acceptance as profile
from experiments.recognition_benchmark import exact_dtw
from speech_processing.recognition.persisted_hmm import query_persisted_hmm

LABELS = profile.LABELS
MODELS = ("dtw", "hmm_continuous", "cnn")
MANIFEST = "3734dd3a15119fcbe304d6e15251acf3a760158d61e92708e1d24d9bcf40a0ed"
DEVELOPMENT = "bf9d022a55c972f36d1837dee2da5edd8f47fbbe00d9f2933c8fe706fc6bd31b"
KERNEL = "9b96b5d44db39edc638cc3ba1c6d22de2fea2e1c1abe18a41a45c7e616f758ba"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def metadata(root):
    raw = (root/"manifiesto.json").read_bytes()
    require(sha256(raw).hexdigest() == MANIFEST, "Unexpected model manifest")
    meta = json.loads(raw)
    require(tuple(meta["labels"]) == LABELS and meta["mfcc_profile"] == profile.PROFILE["extraction"]
            and meta["crop"] == profile.PROFILE["trim"], "Changed energy profile")
    return meta


def validate_folds(folds):
    require(tuple(folds) == ("train", "validation"), "Development only")
    speakers = []
    for fold, n, ids in (("train", 160, 1108), ("validation", 30, 224)):
        rows = folds[fold]
        require(Counter(r["label"] for r in rows) == {w: n for w in LABELS}, "Unexpected counts")
        require(all(r["split"] == fold and r["speaker"] and r["clip"] and r["pcm_sha256"]
                    and 960 <= r["samples"] <= profile.MAX_SAMPLES for r in rows), "Invalid membership")
        speakers.append({r["speaker"] for r in rows})
        require(len(speakers[-1]) == ids, "Wrong speaker count")
    require(not speakers[0] & speakers[1], "Speaker leakage")
    for key in ("clip", "pcm_sha256"):
        require(len({r[key] for rows in folds.values() for r in rows}) == 1900, "Duplicate clip")
    return folds["validation"]


def development(path, meta):
    prefix = bytearray()
    training = None
    with path.open("rb") as stream:
        for line in stream:
            if line == b'    "test": [\n':
                break
            if line == b'    "validation": [\n':
                training = sha256(prefix).hexdigest()
            prefix.extend(line)
            require(len(prefix) < 1_200_000, "Unexpected development prefix")
        else:
            raise ValueError("Missing development boundary")
    require(sha256(prefix).hexdigest() == DEVELOPMENT and training == meta["training_manifest_sha256"],
            "Development selection or training provenance changed")
    plan = json.loads(prefix.rstrip()[:-1]+b"}}")
    require(plan["archive_sha256"] == meta["source_corpus_sha256"], "Corpus mismatch")
    return validate_folds(plan["subsets"])


def validation_audio(archive, rows):
    # Never extract files or decode anything outside the pinned Spanish validation list.
    wanted = {r["clip"]: r for r in rows}
    found = {}
    with tarfile.open(archive, "r|gz", bufsize=1024*1024) as tar:
        for member in tar:
            parts = Path(member.name).parts
            if parts[-3:-1] != ("es", "clips") or parts[-1] not in wanted:
                continue
            name = parts[-1]
            require(name not in found and member.isfile() and 0 < member.size <= profile.MAX_AUDIO_BYTES,
                    "Invalid or repeated validation member")
            pcm = profile._decode_compressed(tar.extractfile(member).read(), ".mp3")
            row = wanted[name]
            require(len(pcm) == 2*row["samples"] and sha256(pcm).hexdigest() == row["pcm_sha256"],
                    "Validation PCM mismatch")
            found[name] = np.frombuffer(pcm, dtype="<i2").astype(float)/32768
    require(found.keys() == wanted.keys(), "Incomplete validation cohort")
    return [found[r["clip"]] for r in rows]


@contextmanager
def compiled_kernel():
    source = Path(__file__).with_name("recognition_dtw_67.c").read_bytes()
    require(sha256(source).hexdigest() == KERNEL, "Changed DTW kernel")
    with TemporaryDirectory() as tmp:
        library = Path(tmp)/"dtw.so"
        subprocess.run(["cc", "-std=c99", "-O3", "-ffp-contract=off", "-fno-math-errno",
                        "-fPIC", "-shared", "-x", "c", "-", "-o", str(library), "-lm"],
                       input=source, check=True)
        yield library


class ExactDTW:
    def __init__(self, library, frames, lengths, labels):
        self.frames = np.ascontiguousarray(frames, dtype=np.float64)
        self.lengths = np.ascontiguousarray(lengths, dtype=np.int32)
        self.labels = labels
        require(self.lengths.ndim == 1 and 0 < len(labels) == len(lengths) <= 1600
                and np.all((self.lengths > 0) & (self.lengths <= 1600))
                and self.frames.shape == (self.lengths.sum(), 15)
                and np.isfinite(self.frames).all(), "Invalid DTW templates")
        self.refs = np.split(self.frames, np.cumsum(self.lengths)[:-1])
        self.fn = ctypes.CDLL(str(library)).distances
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        self.fn.argtypes = [doubles, ctypes.c_int, doubles, ints, ctypes.c_int, doubles, doubles]
        self.fn.restype = None

    def scores(self, q):
        q = np.ascontiguousarray(q, dtype=np.float64)
        require(q.ndim == 2 and q.shape[1] == 15 and 1 <= len(q) <= 1600
                and np.isfinite(q).all(), "Invalid DTW query")
        out = np.empty(len(self.refs))
        self.fn(q, len(q), self.frames, self.lengths, len(out), np.empty(int(self.lengths.max())+1), out)
        require(np.isfinite(out).all(), "Nonfinite DTW score")
        return out

    def predict(self, q):
        scores = self.scores(q)
        near = np.flatnonzero(np.isclose(scores, scores.min(), rtol=1e-12, atol=1e-12))
        best = near[0] if len(near) == 1 else min(near, key=lambda i: (exact_dtw(q, self.refs[i]), i))
        return int(self.labels[best])


def features(samples):
    x = profile.extract_with_config(samples, profile.RATE, profile.PROFILE["extraction"]).astype(np.float32)
    require(x.ndim == 2 and x.shape[1] == 15 and 5 <= len(x) <= 1600 and np.isfinite(x).all(),
            "Invalid raw features")
    return x


class Recognizers:
    def __init__(self, root, library):
        meta = metadata(root)
        files = meta["artifacts"]

        def arrays(name):
            spec = files[name]
            payload = (root/spec["file"]).read_bytes()
            require(sha256(payload).hexdigest() == spec["sha256"], "Changed model")
            with np.load(BytesIO(payload), allow_pickle=False) as archive:
                return {key: archive[key] for key in archive.files}

        self.dtw = ExactDTW(library, **arrays("dtw"))
        params = arrays("hmm_continuous")
        models = {w: {k: params[f"{k}_{i}"] for k in ("pi", "a", "mu", "var")}
                  for i, w in enumerate(LABELS)}
        self.hmm = dict(version=1, model_type="continuous", feature_type="mfcc", models=models,
                        extraction_config=meta["mfcc_profile"])
        self.cnn = profile.load_candidate(root/files["cnn"]["file"], files["cnn"]["sha256"]).model

    def predict(self, raw):
        q = raw.astype(np.float64)
        q -= q.mean(axis=0)
        winner, _, ranks = query_persisted_hmm(self.hmm, q)
        logits = self.cnn.logits([raw])[0]
        require(len(ranks) == 10 and np.isfinite(logits).all(), "Incomplete ranking")
        return self.dtw.predict(q), LABELS.index(winner), int(logits.argmax())

    def check(self, root):
        expected = metadata(root)["fixture_expected"]
        rng = np.random.default_rng(9413)
        for i, (length, hz) in enumerate(((680, 270), (810, 436), (985, 568))):
            t = np.arange(length)/8000.
            wave = (.4*np.sin(2*np.pi*hz*t)+.12*np.sin(2*np.pi*(hz*2+17)*t)
                    + .015*rng.standard_normal(length))*np.hanning(length)
            raw = features(wave)
            q = raw.astype(np.float64)
            q -= q.mean(axis=0)
            distances = self.dtw.scores(q)
            reference = [exact_dtw(q, ref) for ref in self.dtw.refs]
            require(np.allclose(distances, reference, rtol=1e-12, atol=1e-12), "DTW parity failed")
            for name, label in zip(MODELS, self.predict(raw), strict=True):
                require(LABELS[label] == expected[name][i]["label"], "Failed model fixture")
