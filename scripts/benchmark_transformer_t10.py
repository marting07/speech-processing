"""Aggregate synthetic checkpoint checks. No user inputs or persistent output."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments import transformer_checkpoint as cp
from experiments import transformer_development as dev
from scripts.benchmark_transformer_t2 import signals


def run():
    train = [dev.features(w) for w in signals(np.random.default_rng(7010))]
    waves = [np.pad(w, (800, 800)) for w in signals(np.random.default_rng(7011))]
    queries = [dev.features(w) for w in waves]
    report = []
    with TemporaryDirectory() as directory:
        for profile, (channel, width) in cp.CHANNELS.items():
            raw = [pair[channel] for pair in train]
            test = [pair[channel] for pair in queries]
            x, y = dev.normalize(raw, test)
            for seed in (17, 29, 47):
                model = dev.WordEncoder(width, 10, seed=seed)
                adam = dev.Adam(model.params)
                for batch in dev.batches(len(x), seed)[:4]:
                    _, gradients, _ = model.loss_and_gradients(
                        *dev.pack([x[i] for i in batch]), batch)
                    adam.step(gradients)
                snapshot = cp.Snapshot.from_training(profile, model, raw)
                path = Path(directory)/f"{profile}-{seed}.t10"
                pin = cp.save(snapshot, path)
                loaded = cp.load(path, profile, pin)
                before = model.forward(*dev.pack(y))
                after = loaded.forward(test)
                errors = [float(np.max(np.abs(a-b))) for a, b in zip(before, after, strict=True)]
                decisions = [snapshot.recognize(w, 8000) for w in waves]
                accepted = sum(label is not None for label, _ in decisions)
                if (any(errors) or not 0 < accepted < len(waves)
                        or decisions != [loaded.recognize(w, 8000) for w in waves]):
                    raise ValueError("Synthetic parity failure")
                report.append(dict(profile=profile, seed=seed, accepted=accepted,
                                   rejected=len(waves)-accepted, max_logits=errors[0],
                                   max_embeddings=errors[1]))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
