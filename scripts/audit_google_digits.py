"""Small fixed-seed smoke test on English digit speakers absent from the earlier pilot."""
import argparse
import sys
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import tarfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extraction_config import extract_with_config, default_extraction_config
from speech_ann import train_ann, feature_matrix_to_vector
from speech_hmm_persist import train_persisted_hmm_models, query_persisted_hmm

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path, help="Official speech_commands_v0.02.tar.gz")
parser.add_argument("prior_plan", type=Path, help="Local paired-pilot manifest to exclude from this evaluation")
args = parser.parse_args()
ARCHIVE = args.archive
WORDS = 'zero one two three four five six seven eight nine'.split()
AUDIO = re.compile(r'([a-z]+)/([a-f0-9]+)_nohash_\d+\.wav')
def ident(name): return AUDIO.fullmatch(name)[2]
def rank(name): return hashlib.sha256(('digits-v2-fresh-audit:' + name).encode()).digest()
def nm(m): return m.name.removeprefix('./')

past = json.loads(args.prior_plan.read_text())
excluded = {ident(x) for x in past['base'] + [q[0] for q in past['queries']]}
groups = defaultdict(list)
split = {}
with tarfile.open(ARCHIVE,'r|gz') as t:
    for m in t:
        name = nm(m)
        if name in {'validation_list.txt','testing_list.txt'}:
            split[name] = {ident(s) for s in t.extractfile(m).read().decode().splitlines() if AUDIO.fullmatch(s)}
        elif (g:=AUDIO.fullmatch(name)) and g[1] in WORDS and g[2] not in excluded:
            groups[g[1]].append(name)
assert set(split) == {'validation_list.txt','testing_list.txt'} and not split['testing_list.txt'] & split['validation_list.txt']
blocked = set(excluded)
members = {}
for side, count in (('test',3),('train',8)):
    for word in WORDS:
        pool = sorted(groups[word],key=rank)
        taken = 0
        for name in pool:
            speaker = ident(name)
            eligible = speaker in split['testing_list.txt'] if side == 'test' else all(speaker not in ids for ids in split.values())
            if not eligible or speaker in blocked:
                continue
            members[name] = (side,word)
            blocked.add(speaker)
            taken += 1
            if taken == count:
                break
        assert taken == count
print('Frozen independent manifest:', Counter(side for side, _ in members.values()),flush=True)

cfg = dict(default_extraction_config('mfcc'),version=2)
audio_fp = set()
features = {}
with tarfile.open(ARCHIVE,'r|gz') as t:
    for m in t:
        path = nm(m)
        if path not in members: continue
        assert path not in features and m.isfile() and m.size < 2**20
        fs, wave = wavfile.read(io.BytesIO(t.extractfile(m).read()))
        assert fs == 16000 and wave.ndim == 1 and wave.dtype == np.int16
        pcm = resample_poly(wave.astype(np.float32)/32768,1,2)
        h=hashlib.sha256(pcm.tobytes()).hexdigest()
        assert h not in audio_fp
        audio_fp.add(h)
        f=extract_with_config(pcm,8000,cfg)
        assert f.shape[0] >= 2 and np.isfinite(f).all()
        features[path] = f
assert set(features)==set(members)
train=[(w,features[p]) for p,(side,w) in members.items() if side=='train']
test=[(w,features[p]) for p,(side,w) in members.items() if side=='test']
def dtw(a,b):
    n,m=len(a),len(b)
    d=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    c=np.full((n+1,m+1),np.inf); c[0,0]=0
    for k in range(2,n+m+1):
        i=np.arange(max(1,k-m),min(n,k-1)+1)
        j=k-i; v=d[i-1,j-1]
        c[i,j]=np.minimum(np.minimum(c[i-1,j-1]+2*v,c[i-1,j]+v),c[i,j-1]+v)
    return float(c[n,m]/(n+m))
entries=[{'label': w, 'mfcc': f.tolist(), 'extraction_version': 2} for w,f in train]
labels=dict(enumerate(WORDS))
model, _=train_ann(np.stack([feature_matrix_to_vector(f) for _, f in train]),np.array([WORDS.index(w) for w,_ in train]),labels,'mfcc',epochs=80,extraction_config=cfg)
scores={}
scores['DTW']=sum(w==min((dtw(f,g),i,k) for i,(k,g) in enumerate(train))[2] for w,f in test)
scores['ANN']=sum(w==labels[i] for (w,_),i in zip(test,model.predict(np.stack([feature_matrix_to_vector(f) for _, f in test]))))
for variant in ('discrete','continuous'):
    bundle=train_persisted_hmm_models(entries,'mfcc',variant,n_states=5,codebook_size=32,n_iters=10)
    scores['HMM '+variant]=sum(w==query_persisted_hmm(bundle,f)[0] for w,f in test)
out={'n_train':len(train), 'n_test':len(test), 'classes':len(WORDS),'hits':scores}
print(json.dumps(out, indent=2))
