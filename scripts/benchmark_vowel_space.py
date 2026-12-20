"""Read-only human-voice pilot and optional annotated PCM evaluation. Aggregate CSV only."""
import argparse
from collections import Counter,defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from signal_lab.formants import analysis_audio
from signal_lab.sources import _noise, load_wav
from signal_lab.vowel_space import METHODS, VOWELS, FS, FRAME, HOP, estimate, nucleus, token

WORDS = {"ciudad":("a","last"), "tres":("e","any"), "vida":("i","first"),
         "dos":("o","any"), "uno":("u","first")}
LEVELS = ("original",20,10)


@dataclass(frozen=True)
class Clip:
    speaker: str
    vowel: str
    samples: np.ndarray
    bounds: tuple | None
    target: tuple | None = None


def select_dev(root, count=30):
    with (root/"es_dev.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    links = Counter(row["LINK"] for row in rows)
    used = set()
    chosen = []
    for word in WORDS:
        pool = [r for r in rows if r["WORD"] == word and r["VALID"]=="True"]
        pool.sort(key=lambda r: sha256(("vowels-43:"+r["LINK"]).encode()).digest())
        accepted = 0
        for row in pool:
            link = Path(row["LINK"])
            speaker = row["SPEAKER"].strip()
            if (not speaker or speaker.lower() in ("unknown","none","nan","n/a","null")
                    or speaker in used or links[row["LINK"]] != 1):
                continue
            path = (root/"clips"/link).resolve()
            if (len(link.parts)!=2 or link.parts[0]!=word or path.suffix!=".opus"
                    or not path.is_relative_to((root/"clips").resolve()) or not path.is_file()):
                raise ValueError("Invalid development clip path.")
            used.add(speaker)
            chosen.append((word,speaker,path))
            accepted += 1
            if accepted==count:
                break
        if accepted != count:
            raise ValueError("Insufficient disjoint speaker IDs.")
    return chosen


def decode(path):
    # The external codec only unpacks Opus. Resampling is the lab's own sinc filter.
    result = subprocess.run(["ffmpeg","-v","error","-nostdin","-f","ogg","-i","pipe:0",
                             "-map","0:a:0","-ac","1","-f","f32le","pipe:1"],
                            input=path.read_bytes(),capture_output=True,timeout=15)
    if result.returncode or not result.stdout:
        raise ValueError("Opus decoding failed.")
    return analysis_audio(np.frombuffer(result.stdout,dtype="<f4"),48000)


def pilot(root):
    for word,speaker,path in select_dev(root):
        x = decode(path)
        vowel,region = WORDS[word]
        yield Clip(speaker,vowel,x,nucleus(x,region))


def annotated(manifest):
    """One independent reference triplet per marked vowel, not a frame trajectory."""
    root = manifest.resolve().parent
    with manifest.open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for row in rows:
        path = (root/row["wav"]).resolve()
        vowel, speaker = row["vowel"], row["speaker"].strip()
        if (not row["wav"] or not path.is_relative_to(root) or path.suffix.lower()!=".wav"
                or not speaker or vowel not in VOWELS):
            raise ValueError("Invalid WAV manifest.")
        audio = load_wav(path)
        x = analysis_audio(audio.samples,audio.fs)
        start,end = (round(float(row[k])*FS/1000) for k in ("start_ms","end_ms"))
        target = tuple(float(row[k]) for k in ("f1","f2","f3"))
        if (not 0 <= start < end <= len(x) or end-start<FRAME+2*HOP
                or not 0 < target[0] < target[1] < target[2] < FS/2):
            raise ValueError("Invalid annotated interval or formants.")
        key = (path,start,end)
        if key in seen:
            raise ValueError("Repeated interval.")
        seen.add(key)
        yield Clip(speaker,vowel,x,(start,end),target)


def perturb(x, bounds, level, seed):
    if level=="original":
        return x
    start,end = bounds
    noise = _noise(len(x),seed)
    noise -= noise[start:end].mean()
    signal = x[start:end]
    draw = noise[start:end]
    scale = np.sqrt((signal@signal)/(draw@draw))*10**(-level/20)
    return x + noise*scale


def analyze(clips):
    groups = defaultdict(list)
    hashes = set()
    annotated_mode = None
    for i,clip in enumerate(clips):
        if annotated_mode is None:
            annotated_mode = clip.target is not None
        if (clip.target is not None) != annotated_mode:
            raise ValueError("Cannot mix reference and exploratory cohorts.")
        digest = (sha256(clip.samples.tobytes()).digest(),clip.bounds if annotated_mode else None)
        if digest in hashes:
            raise ValueError("Duplicate decoded samples.")
        hashes.add(digest)
        baseline = {}
        for level in LEVELS:
            if clip.bounds is None:
                estimates = {m:np.empty((0,3)) for m in METHODS}
            else:
                noisy = perturb(clip.samples,clip.bounds,level,95000007+i*31)
                estimates = estimate(noisy,clip.bounds)
            points = {m:token(estimates[m]) for m in METHODS}
            if level=="original":
                baseline = points
            common = all(v is not None for v in points.values())
            shared = common and all(v is not None for v in baseline.values())
            fh = all(points[m] is not None and baseline[m] is not None
                     for m in ("Fusion","Hybrid"))
            for method,frames in estimates.items():
                point = points[method]
                shift = abs(point-baseline[method]) if shared else None
                pair_shift = abs(point-baseline[method]) if fh and method in ("Fusion","Hybrid") else None
                entry = (clip.speaker,len(frames),int(np.isfinite(frames).all(1).sum()),
                         point,common,shift,clip.target,pair_shift)
                for group in (clip.vowel,"all"):
                    groups[group,level,method].append(entry)
    if not groups:
        raise ValueError("No clips.")
    for (vowel,level,method),items in groups.items():
        yield aggregate(vowel,level,method,items)


def aggregate(vowel,level,method,items):
    speakers,frames,detected,points,common,shifts,targets,fh = zip(*items)
    paired_fh = [d for d in fh if d is not None]
    paired = [p for p,valid in zip(points,common) if valid]
    drift = [d for d in shifts if d is not None]
    valid = [p for p in points if p is not None]
    reference = targets[0] is not None
    errors = [abs(p-t) for p,t in zip(points,targets) if p is not None and reference]
    row = dict(cohort="annotated" if reference else "proxy", vowel=vowel,
               level=level,method=method,clips=len(items),speakers=len(set(speakers)),
               windows=sum(n>0 for n in frames),frames=sum(frames),detected=sum(detected),
               tokens=len(valid),common=len(paired),paired=len(drift),
               paired_fh=len(paired_fh) if method != 8 else "")
    for j in range(3):
        for name,q in (("q25",.25),("median",.5),("q75",.75)):
            row[f"f{j+1}_{name}"] = round(float(np.quantile(np.array(paired)[:,j],q)),2) if paired else ""
        row[f"f{j+1}_shift"] = round(float(np.median(np.array(drift)[:,j])),2) if drift else ""
        row[f"f{j+1}_shift_fh"] = round(float(np.median(np.array(paired_fh)[:,j])),2) if paired_fh else ""
        row[f"f{j+1}_mae"] = round(float(np.mean(np.array(errors)[:,j])),2) if errors else ""
    row["joint_100"] = sum(int(np.all(e<=100)) for e in errors) if reference else ""
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mswc-dev",action="store_true")
    source.add_argument("--annotated",type=Path)
    args = parser.parse_args()
    try:
        clips = pilot(ROOT/"mswc_microset/es") if args.mswc_dev else annotated(args.annotated)
        rows = list(analyze(clips))
    except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError,subprocess.SubprocessError) as exc:
        parser.error(f"Input, metadata or codec check failed ({type(exc).__name__}); no results written.")
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__=="__main__":
    main()
