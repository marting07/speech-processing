# Speech Processing

A PyQt6 desktop application for analyzing, tracking, recognizing and
synthesizing speech. The integrated laboratory lets you inspect algorithms
using synthetic signals and controlled inputs. It is not a second recognizer.

[Desktop guide](docs/desktop.md) · [Recognition algorithms](docs/recognition/README.md) · [Laboratory](docs/signal_laboratory.md) · [Roadmap](ROADMAP.md)

## Quick start

From the repository root, using Python 3.13 as in CI:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m speech_processing
```

The legacy launcher `python speech_recognition_app.py` also works. A microphone,
dictionary, model and dataset are **not** required to try the example.

## Basic Workflow

1. In **Speech Recognition**, click **Example** and **Segment**. With the
   defaults you should see two highlighted regions.
2. Choose **Spectrogram** → **Whole recording**, then return to **Waveform**.
   Try **Cepstrogram** or **Wavelet** in the same panel.
   Open [Voice analysis](docs/desktop.md#voice-analysis) to compare pitch,
   formants and the LPC vocoder on the same interval without saving it.
3. For your own audio, choose **Record** or **Open WAV**, then **Segment**.
   Choose a feature and use **Save Segment** to build a labeled dictionary.
   For a new query, segment it and click **Compare** with the same feature.

**Save Segment** and **Import MSWC** write `speech_dictionary.json` in the
working directory. Keep one writer and a separate dictionary per incompatible
profile. [Dictionary safety](docs/desktop.md#dictionary-safety) · [Saved DSP settings](docs/recognition/extraction_contract.md)

**Corpus > Speech Corpus Studio** opens the [Spanish digit planner](docs/recognition/corpus_studio.md).
Preview 50 or 500 prompts without registering anyone. For a saved plan,
[Guided recording](docs/desktop.md#speech-corpus-studio) adds opt-in
16 kHz capture and room calibration. **Explore and review** lets you listen,
annotate what you heard and check verified digit and pair coverage.
[Partitions](docs/recognition/corpus_partitions.md) previews and seals a
personal or speaker-independent split. Audio, revisions and manifests stay
local. Studio does not train or evaluate models.

[8.C8-v1 B1](docs/recognition/corpus_exchange_b1.md) is a separate synthetic
interoperability check. It never opens Studio, records or evaluates real speech.

## Choose a mode

The [sidebar and compact selector](docs/desktop.md#navigation-by-domain)
group ten modes by task. **Mode** keeps the original names and order.
Recognition and tracking share input and segments at 8 kHz.
To analyze the same recording, open **Signal Laboratory**, choose the whole
recording or a segment and click **Copy to lab**. The [session guide](docs/desktop.md#shared-audio-session)
explains how to use the original WAV rate and keep lab copies independent.

| Domain | Mode | Use it for |
|---|---|---|
| Analysis | [Signal Laboratory](docs/signal_laboratory.md) | Generate signals, import/export WAV, inspect transforms, pitch and formants. |
| Recognition | [Speech Recognition](docs/desktop.md#basic-workflow) | Segmentation, MFCC/Bark/LPC/wavelet, DTW or HMM trained at comparison time. |
| Recognition | [Indexed Proximity Recognition](docs/desktop.md#indexed-proximity-recognition-mode) | Candidate search, DTW ranking, LSH alignments and MSWC import. |
| Recognition | [ANN Recognition](docs/desktop.md#ann-recognition-mode) | Train, test and save a multilayer perceptron. |
| Recognition | [HMM Persisted Recognition](docs/desktop.md#hmm-persisted-recognition-mode) | Train or load discrete and continuous HMM bundles. |
| Tracking | [Kalman Speech Following](docs/desktop.md#kalman-following-mode) | Offline or live energy tracking, not word recognition. |
| Synthesis | [LPC Analysis and Synthesis](docs/lpc_synthesis_52.md) | Compare continuous residual and reconstruction with the input. |
| Synthesis | [Glottal Excitation](docs/glottal_53.md) | Compare impulse, Rosenberg and mixed sources. |
| Synthesis | [LPC Vocoder](docs/vocoder_54.md) | Reconstruct from parameters without transmitting the residual. |
| Research | [Formant validation 4.12](docs/formant_closure_412.md) | Inspect aggregate results for five vowels, read-only. |

The [experimental CNN command](docs/desktop.md#experimental-cnn-recognize-one-local-recording)
is separate from the desktop and requires a trusted local checkpoint.

Open **Synthesis → Cepstral synthesis...** for a [5.5 comparison](docs/cepstral_55.md)
of full cepstrum with original phase, parameter-only CEP1 and LPC with residual.
It starts with synthetic vowels and needs no microphone or dictionary.

**Synthesis → Griffin-Lim phase recovery...** compares six iteration counts
with the three 5.5 references. Inspect the [convergence curve](docs/griffin_lim_56.md)
and listen to the same interval without changing recognition settings.

**Synthesis → PSOLA pitch and duration...** changes pitch and length
independently on a copy. Compare [pitch marks and waveforms](docs/psola_57.md)
on five synthetic vowels or your own selection.

**Synthesis → Voice transformation...** adds a joint formant scale to
pitch and duration. Compare the [7.1 result](docs/transformation_71.md)
with PSOLA at the same pitch and duration. Lowering formants under noise
did not reliably lower the measured F3. The [7.1.1 audit](docs/transformation_f3_711.md)
separates synthesis marks, noise, LPC candidates and tracking errors.

The [7.1.2 comparison](docs/transformation_margins_712.md) measures what
changing the estimator can recover on identical waveforms. None of the
four alternatives met the threshold for replacing the frozen tracker.

The [7.2 paired evaluation](docs/transformation_closure_72.md) compares
pitch, duration and spectral shape without relying on F3 tracking. Run
`python3 -B -m scripts.listen_transformation --check` to prepare its
40 synthetic listening items without playback or file output.

For the [blind synthesis exercise](docs/listening_phase5.md), run
`python3 -B -m scripts.listen_synthesis --check` to prepare 30 synthetic
items without playing audio or saving responses.

**Enhancement → Spectral subtraction...** compares magnitude and power
subtraction on [paired synthetic mixtures](docs/enhancement_61.md) or a
session copy with 400 ms of noise alone at the start. It never changes
the input to recognition.

**Enhancement → Wiener comparison...** compares [local Wiener filtering](docs/wiener_62.md)
with both subtraction rules on one input. Synthetic examples show SNR
change and voice distortion; recordings have no clean reference.

**Enhancement → LMS noise cancellation...** demonstrates [adaptive cancellation](docs/lms_63.md)
on synthetic two-channel signals. Compare a synchronized noise reference
with an unrelated one and inspect adaptation over eight 40 ms blocks.

**Enhancement → NLMS comparison...** compares [normalized and fixed-step LMS](docs/nlms_64.md)
on identical synthetic channels. Inspect SNR change and voice distortion
alongside the blockwise noise reduction.

**Enhancement → RLS comparison...** adds [recursive least squares](docs/rls_65.md)
to the same two-channel experiment. Compare all three filters during
the first 40 ms, then check whether less noise also means less voice error.

**Enhancement → Kalman enhancement...** compares [spectral Kalman](docs/kalman_66.md),
Wiener and both subtraction rules on one channel. Use a synthetic vowel
or a session whose first 400 ms contain noise alone. This is separate
from live energy tracking and never changes recognition input.

The [6.7 recognition benchmark](docs/recognition_67.md) measures what
happens when each filter runs **before** segmentation. It compares
frozen DTW, continuous HMM and temporal CNN on Spanish development
digits. The CLI requires authorized local inputs; the synthetic tests
and aggregate checks do not. No desktop filter is enabled by default.

## Connected Words

[8.1: connected HMMs and exact Viterbi](docs/recognition/connected_hmm_81.md)
decodes discrete symbols or Gaussian feature vectors without word cuts.
The guide includes a synthetic example with repeated words and silence.
Run `python3 -B -m scripts.benchmark_connected_hmm "$(mktemp -d)/audit"`
to check paths and boundaries. This is not a new desktop mode or a
recognition score on recorded speech.

[8.2: sequence evaluation](docs/recognition/connected_metrics_82.md)
reports word and character errors, exact sequences, boundary errors and
false alarms in silence. Run the synthetic evaluation with
`python3 -B -m scripts.benchmark_connected_metrics "$(mktemp -d)/audit"`.

[8.3: joined Spanish digits](docs/recognition/connected_digits_83.md)
compares discrete and Gaussian HMMs on real development recordings with
controlled joins. These are not naturally spoken sequences. Reproduction
requires authorized local inputs; CI uses generated fixtures only.

[8.4: insertion diagnostics](docs/recognition/connected_insertions_84.md)
compares the same Viterbi loop on joined observations and on each take.
The [continuous recognition plan](ROADMAP.md#fase-8-reconocimiento-continuo)
separates CV7 development from future evaluation on naturally spoken sequences.

[8.5: word opening and duration costs](docs/recognition/connected_duration_85.md)
compares three exact segment searches against the unchanged word loop.
The experiment reports both extra and missing words, including repeated digits.

[8.6: acoustic background](docs/recognition/connected_background_86.md)
compares digital silence with a background state learned from training
recordings. The original word loop and 8.5 C remain frozen.

[8.6.1: mixed silence](docs/recognition/connected_mixture_861.md) evaluates
one equal-weight mixture of the two silence emissions, with no additional
states, reference-dependent switching or changes to the desktop.

[8.7: finite-state digit grammars](docs/recognition/connected_grammar_87.md)
compares the free word loop with three length constraints during exact
decoding. The search never receives the target length or word boundaries.

[8.8: naturally spoken digit strings](docs/recognition/natural_digits_88.md)
checks a private split ledger and evaluates complete development WAVs with
frozen models. Natural accuracy is pending an authorized cohort.

[8.8.1: BIOMEX-DB](docs/recognition/biomex_881.md) evaluates paced digit
strings separately. The technical checks use synthetic inputs, not natural
speech or a held-out test set.

[8.8.2: corpus preparation](docs/recognition/biomex_preparation_882.md)
counts session 01 pairs without extracting recordings. Staging requires
a separately reviewed development plan and excludes ambiguous versions.

## Development

[Architecture and compatibility](docs/architecture.md) · [Algorithm audit](docs/algorithm_audit_iv1.md) · [Contributor instructions](AGENTS.md)

[Cross-version checks and device checklist](docs/compatibility_iv5.md)
describe what CI verifies and what requires a real microphone and speakers.

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python -B -m unittest discover -s tests -q
python -B -m scripts.audit_algorithm_overlap
```

The audit compares source structure and deterministic synthetic inputs, not
recognition accuracy. The lab implements its own transforms; the desktop
retains NumPy/SciPy paths for compatibility. Neither is a drop-in substitute
for the other.
