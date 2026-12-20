"""Bounded CLI comparison of existing isolated-word recognizers."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
import time
import numpy as np
from speech_processing.data.dictionary import load_dictionary
from speech_processing.data.records import extract_entry_feature
from speech_processing.recognition.extraction import validate_extraction_config
from speech_processing.data.mswc import join_metadata, nfc
from experiments.splits import grouped_split, leakage_counts, capped_membership
from speech_processing.recognition.ann import feature_matrix_to_vector, train_ann
from speech_processing.recognition.persisted_hmm import train_persisted_hmm_models, query_persisted_hmm


def exact_dtw(a, b):
    """Existing weighted DTW recurrence evaluated by anti-diagonals."""
    n, m = len(a), len(b)
    if a.shape[1] != b.shape[1] or not n or not m:
        raise ValueError("Incompatible DTW matrices")
    distance = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0
    for diagonal in range(2, n + m + 1):
        i = np.arange(max(1, diagonal - m), min(n, diagonal - 1) + 1)
        j = diagonal - i
        d = distance[i - 1, j - 1]
        dp[i, j] = np.minimum(np.minimum(dp[i - 1, j - 1] + 2*d, dp[i - 1, j] + d), dp[i, j - 1] + d)
    return float(dp[n, m] / (n + m))


def metrics(truth, predicted, labels):
    if len(truth) == 0 or len(truth) != len(predicted):
        raise ValueError("Evaluation requires the same nonzero number of labels and predictions")
    confusion = np.zeros((len(labels), len(labels)), dtype=int)
    ids = {label: i for i, label in enumerate(labels)}
    for a, b in zip(truth, predicted):
        if b not in ids:
            raise ValueError("Classifier returned no valid label")
        confusion[ids[a], ids[b]] += 1
    tp = confusion.diagonal()
    denom = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2*tp, denom, out=np.zeros(len(labels), dtype=float), where=denom > 0)
    return dict(top1=float(tp.sum()/confusion.sum()), macro_f1=float(f1.mean()),
                confusion=confusion.tolist(), support=confusion.sum(axis=1).tolist())


def mfcc_config(entry, matrix):
    """Require recorded MFCC settings; never silently mix feature configurations."""
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite, nonempty MFCC matrix")
    config = {"feature_type": "mfcc", "version": entry.get("extraction_version", 1)}
    for key in ("sampling_rate_hz", "frame_ms", "hop_ms", "pre_emphasis", "window"):
        if key not in entry:
            raise ValueError(f"Missing MFCC setting: {key}")
        config[key] = entry[key]
    metadata = entry.get("mfcc")
    if not isinstance(metadata, dict):
        raise ValueError("Missing MFCC metadata")
    for key in ("num_filters", "fmin_hz", "fmax_hz"):
        if key not in metadata:
            raise ValueError(f"Missing MFCC setting: {key}")
        config[key] = metadata[key]
    config["num_coefficients"] = metadata.get("num_coefficients", matrix.shape[1])
    try:
        config["n_fft"] = (
            metadata["n_fft"] if "n_fft" in metadata
            else int(config["sampling_rate_hz"] * config["frame_ms"] / 1000)
        )
        return validate_extraction_config(config, "mfcc", matrix.shape[1])
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid MFCC extraction configuration: {error}") from error


def write_private(path, data, *, replace=True):
    """Publish complete bytes atomically without following an output-file symlink."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            if replace:
                os.replace(temporary, path)
            else:
                try:
                    os.link(temporary, path)
                except FileExistsError as error:
                    raise ValueError("Use a new output directory for each benchmark run") from error
        finally:
            temporary.unlink(missing_ok=True)


def prepare(dictionary, root, language):
    joined = join_metadata(dictionary, root, language)
    entries = []
    configs = []
    records = []
    matrices = {}
    for entry, row in joined:
        entry = dict(entry, label=nfc(entry["label"]))
        matrix = extract_entry_feature(entry, "mfcc")
        configs.append(mfcc_config(entry, matrix))
        canonical=matrix.astype("<f8")
        canonical[canonical==0]=0.
        duplicate = hashlib.sha256(str(matrix.shape).encode()+canonical.tobytes()).hexdigest()
        source = row["language"] + ":" + Path(row["LINK"]).name
        record_id = hashlib.sha256((nfc(entry["source_utterance"])+duplicate).encode()).hexdigest()
        records.append(dict(id=record_id, label=entry["label"], source=source,
                            speaker=row["SPEAKER"], duplicate=duplicate))
        matrices[record_id] = matrix
        entries.append(entry)
    if not configs or any(item != configs[0] for item in configs[1:]):
        raise ValueError("Pilot requires a single verified MFCC configuration")
    config = configs[0]
    order = np.argsort([r["id"] for r in records])
    return [records[i] for i in order], {r["id"]: e for r,e in zip(records, entries)}, matrices, config


PRIVATE_FILES = ("clip_manifest.json", "speaker_manifest.json", "results.json")


def prepare_output(destination):
    """Reject destinations that would put private files in Git's staging scope."""
    output = Path(destination).expanduser()
    if output.is_symlink():
        raise ValueError("Use a real private output directory, not a symlink")
    output = output.resolve()
    ancestor = next(path for path in (output, *output.parents) if path.is_dir())
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["LC_ALL"] = "C"
    repo = subprocess.run(
        ["git", "-C", str(ancestor), "rev-parse", "--show-toplevel"],
        env=env, capture_output=True, text=True,
    )
    if repo.returncode == 0:
        worktree = Path(repo.stdout.rstrip("\n")).resolve()
        relative = output.relative_to(worktree)
        if not relative.parts or relative.parts[0] != "private_experiments":
            raise ValueError("Write benchmark output outside Git or under private_experiments/")
        for name in PRIVATE_FILES:
            ignored = subprocess.run(
                ["git", "-C", str(worktree), "check-ignore", "--quiet", "--", str(relative / name)],
                env=env, capture_output=True,
            )
            if ignored.returncode != 0:
                raise ValueError("Benchmark output files must be ignored and untracked by Git")
    elif "not a git repository" not in repo.stderr:
        raise ValueError("Could not verify whether the benchmark output is outside Git")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = output.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Use a private output directory owned by you (mode 0700)")
    return output


def run(dictionary_path, root, output, language="es", seed=13):
    if os.name != "posix":
        raise ValueError("Private benchmark output currently requires macOS or Linux")
    output = prepare_output(output)
    if any(os.path.lexists(output / name) for name in PRIVATE_FILES):
        raise ValueError("Use a new output directory for each benchmark run")
    records, entries, matrices, config = prepare(load_dictionary(dictionary_path), root, language)
    labels = sorted({r["label"] for r in records})
    label_id = {label:i for i,label in enumerate(labels)}
    record_map = {r["id"]:r for r in records}
    vector = {i:feature_matrix_to_vector(m) for i,m in matrices.items()}
    reports = {}
    for protocol in ("clip", "speaker"):
        split_start = time.perf_counter()
        splits = grouped_split(records, protocol, seed)
        leakage = leakage_counts(records, splits)
        if any(leakage["source"]) or any(leakage["duplicate"]) or (protocol=="speaker" and any(leakage["speaker"])):
            raise ValueError("Leakage assertion failed")
        selected = capped_membership(records, splits, seed=seed)
        train, val, test = selected
        manifest = dict(version=1, seed=seed, protocol=protocol, records=records,
                        splits=splits, selected=selected, config=config)
        raw = json.dumps(manifest, sort_keys=True, ensure_ascii=True).encode()
        manifest_path=output / (protocol+"_manifest.json")
        write_private(manifest_path, raw, replace=False)
        report = dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), labels=labels,
                      full_counts=list(map(len,splits)), pilot_counts=list(map(len,selected)),
                      leakage=leakage, selected_counts=[dict(clips=len(s),
                      speakers=len({record_map[i]["speaker"] for i in s}),
                      sources=len({record_map[i]["source"] for i in s})) for s in selected],
                      split_seconds=time.perf_counter()-split_start, models={})
        def evaluate(predict, ids):
            prediction, elapsed = [], []
            for i in ids:
                start = time.perf_counter()
                prediction.append(predict(i))
                elapsed.append(time.perf_counter()-start)
            result=metrics([record_map[i]["label"] for i in ids],prediction,labels)
            result.update(query_seconds=float(sum(elapsed)), p50_seconds=float(np.median(elapsed)),
                          p95_seconds=float(np.quantile(elapsed,.95)))
            return result
        for kind in ("dtw", "hmm-discrete", "hmm-continuous", "mlp"):
            candidates = ([{}] if kind=="dtw" else
                          [dict(epochs=e) for e in (30,60)] if kind=="mlp" else
                          [dict(n_states=s,n_iters=2,codebook_size=8) for s in (2,3)])
            best = None
            trials = []
            for params in candidates:
                start = time.perf_counter()
                if kind=="dtw":
                    def predict(i):
                        winner=min(train,key=lambda j:exact_dtw(matrices[i],matrices[j]))
                        return record_map[winner]["label"]
                elif kind=="mlp":
                    model,_=train_ann(np.stack([vector[i] for i in train]),
                        np.array([label_id[record_map[i]["label"]] for i in train]),
                        dict(enumerate(labels)), "mfcc", hidden_dim=16, lr=.03, seed=seed,
                        **params)
                    def predict(i, model=model):
                        return labels[int(model.predict(vector[i].reshape(1,-1))[0])]
                else:
                    bundle=train_persisted_hmm_models([entries[i] for i in train], "mfcc",
                        kind.split("-")[1], **params)
                    if set(bundle["models"]) != set(labels):
                        raise ValueError("Training omitted a class")
                    def predict(i,bundle=bundle):
                        return query_persisted_hmm(bundle,matrices[i])[0]
                fit_seconds = time.perf_counter()-start
                validation=evaluate(predict,val)
                trials.append(dict(params=params,fit_seconds=fit_seconds,validation=validation))
                score=(validation["macro_f1"],validation["top1"])
                if best is None or score>best[0]:
                    best=score,predict,params,fit_seconds
            report["models"][kind]=dict(params=best[2],fit_seconds=best[3],
                validation_trials=trials,test=evaluate(best[1],test))
            print(protocol,kind,"test",round(report["models"][kind]["test"]["top1"],4),flush=True)
        reports[protocol]=report
    write_private(output / "results.json", (json.dumps(reports, indent=2) + "\n").encode(), replace=False)
    return reports


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dictionary",required=True)
    parser.add_argument("--dataset",required=True)
    parser.add_argument("--output",default="private_experiments/es-pilot")
    parser.add_argument("--language",choices=["es","en"],default="es")
    parser.add_argument("--seed",type=int,default=13)
    args=parser.parse_args()
    run(args.dictionary,args.dataset,args.output,args.language,args.seed)


if __name__ == "__main__":
    main()
