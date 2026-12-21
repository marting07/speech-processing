# Speech Processing | Contributor instructions

One PyQt6 desktop app, with a research laboratory and isolated experiments.
Read [ROADMAP.md](ROADMAP.md) for the current stage and frozen references.

## Git workflow for every stage

1. Start a dedicated `codex/` branch from up-to-date `main`. Preserve local
   work; never commit stage changes directly to `main`.
2. Implement the stage, run the checks below and verify frozen controls.
3. Update `ROADMAP.md` and the affected guides. Distinguish local validation
   from integration into `main`.
4. Review the diff, commit only the intended files and push the stage branch.
5. Open a draft PR against `main` with scope, evidence and limitations.
   Check GitHub Actions for the latest commit and report the PR and status.
6. Wait for explicit user approval before merging. Recheck the reviewed
   commit and CI before merging; never bypass required checks.

## Where to work

- Use `speech_processing/` for desktop code. Root modules are compatibility
  entry points, not alternative implementations. See [architecture](docs/architecture.md).
- `app/workspace.py`: routes and viewport. `app/pages.py`: layouts.
  `app/window.py`: actions and state. Keep DSP independent of Qt and devices.
- `voice.py`: opt-in adapter to fixed laboratory profiles, loaded by
  `app/voice_dialog.py`. Keep it outside recognition and legacy LPC synthesis.
  Verify [profile parity](tests/test_voice_preview.py) on synthetic inputs.
- `signal_lab/cepstral.py`: [5.5](docs/cepstral_55.md), loaded on demand by
  `app/cepstral_dialog.py` via Synthesis, not a Mode route. Keep the full-phase
  control separate from CEP1. Never feed reference phase into its decoder.
- `signal_lab/griffin_lim.py`: [5.6](docs/griffin_lim_56.md) estimates phase
  from linear magnitudes and length only. Load `app/griffin_lim_dialog.py`
  on demand. Keep CEP1 and the other controls outside the iteration loop.
- `signal_lab/psola.py`: [5.7](docs/psola_57.md) changes pitch and duration
  from samples and ratios only. Keep reference F0, LPC and formant scoring
  in the benchmark, not in the transform or `app/psola_dialog.py`.
- `signal_lab/spectral_subtraction.py`: [6.1](docs/enhancement_61.md) accepts
  mixture and noise-only calibration, never clean references. Keep
  `app/subtraction_dialog.py` opt-in and separate from recognition.
  [Blind listening](docs/listening_phase5.md) responses stay private.
- `signal_lab/wiener.py`: [6.2](docs/wiener_62.md) estimates local power
  offline. Keep 6.1 frozen and compare on the same mixture and calibration.
  `app/wiener_dialog.py` uses clean synthetic audio only for scoring and playback.
- `signal_lab/lms.py`: [6.3](docs/lms_63.md) requires a synchronous second
  channel, not a noise-only prefix. Preserve state across blocks, never
  across trials. Keep the synthetic panel and scoring outside the filter.
- `signal_lab/nlms.py`: [6.4](docs/nlms_64.md) normalizes the update by
  reference history energy. Keep LMS and the two-channel panel frozen;
  compare to both LMS and the unfiltered input.
- `signal_lab/rls.py`: [6.5](docs/rls_65.md) predicts before updating.
  Preserve weights, history and inverse correlation across blocks, never
  across trials. Keep normal-equation checks in the synthetic benchmark.
- `signal_lab/kalman_enhancement.py`: [6.6](docs/kalman_66.md) estimates
  complex speech from mixture and noise-only calibration. Replay the
  mixture's innovation weights recursively for scoring, never as a mask.
  Keep `app/kalman_enhancement_dialog.py` separate from energy tracking.
- `scripts/benchmark_recognition_67.py`: [6.7](docs/recognition_67.md)
  uses only the pinned development prefix and explicit energy-v1 models.
  Keep the single-channel and synchronous baselines separate. No training,
  test rows or per-clip output. CI uses synthetic inputs and aggregate tables.
- `signal_lab/voice_transform.py`: [7.1](docs/transformation_71.md) changes
  the scale inside grains, not the frozen 5.7 epoch calendar. Require
  PSOLA parity at formant scale 1. Keep known F0 and formant targets out
  of the transform and `app/transformation_dialog.py`.
- `scripts/audit_transformation_f3.py`: [7.1.1](docs/transformation_f3_711.md)
  uses fixed plans and separated components for synthetic diagnostics only.
  Never route these controls into the desktop transform or 4.5 tracker.
- `scripts/benchmark_transformation_closure.py`: [7.2](docs/transformation_closure_72.md)
  compares paired waveforms against one clean spectral reference per design.
  Keep that reference out of both transforms. Use only `--check` for
  automated listening checks and keep human ratings private.
- `dsp/`: preprocessing, segmentation, features and feature selection.
  `tracking/` and `synthesis/`: energy Kalman and legacy desktop LPC.
- `recognition/`: DTW, online/persisted HMM, proximity, ANN, extraction
  contracts. `data/`: audio, dictionaries, record schema and MSWC.
- `recognition/connected_hmm.py`: [8.1](docs/recognition/connected_hmm_81.md)
  decodes unsegmented observations. Keep explicit word restarts and final
  exits separate from isolated Forward scoring. Preserve the synthetic
  exhaustive path check; never feed expected boundaries into decoding.
- `recognition/sequence_metrics.py`: [8.2](docs/recognition/connected_metrics_82.md)
  aligns each recording before pooling counts. Report pure silence separately.
  Known cuts belong only to the isolated diagnostic, never the decoder.
- [8.3](docs/recognition/connected_digits_83.md): keep joined CV7 development
  clips separate from naturally spoken sequences. Fit only on train, report
  repetition pairs separately and publish aggregate counts only.
- [Speech Corpus Studio](docs/recognition/corpus_studio.md): keep
  `data/corpus_plan.py` deterministic and `data/corpus_store.py` private.
  Never equate prompts with transcripts, assign a split on preview or route
  personal data into 8.8. Require fresh opt-in before device access. Keep
  raw PCM and room controls separate; `dsp/corpus_quality.py` must never
  trim a take. Keep `data/corpus_archive.py` append-only for revisions;
  only the latest verified observation contributes to observed coverage.
  [8.C7](docs/recognition/corpus_partitions.md): preview never writes.
  Verify an existing seal before use. Derivatives inherit parent roles;
  require training membership before fitting. Never use pilot data as test.
  Mock the device and use temporary registries in tests.
- `data/session.py`: read-only native and 8 kHz working audio. Replace
  boundaries as a unit on the working grid; never edit samples or segment
  lists in place. Use [explicit snapshots](docs/desktop.md#shared-audio-session)
  for lab views, not a second conversion or references to mutable UI state.
- `signal_lab/`: laboratory algorithms and views. `experiments/`: benchmarks
  and CNN, not desktop backends. `scripts/`: reproduction and audits.
- Use [desktop workflows](docs/desktop.md), [recognition guides](docs/recognition/README.md)
  and the [IV.1 audit](docs/algorithm_audit_iv1.md) before changing contracts.

## Preserve behavior

- Keep menu, sidebar and compact picker in sync for all ten modes. In
  `app/workspace.py`, preserve `MODES` IDs and menu titles. Use `DOMAINS`
  for presentation order; never derive page IDs from group positions. The five
  main modes share input and segments. Load the five lab pages on demand;
  preserve their independent state and explicit recording snapshots.
- Keep advanced parameters collapsed at startup and preserve all presets.
  Segment selection starts in `manual`; `auto-best` is opt-in. Do not
  silently replace a recording on failed input or persist it on navigation.
- Desktop defaults: 8 kHz, 30/10 ms frame/hop, pre-emphasis 0.97, LPC 12,
  wavelet scales 6–24. See [UI ranges](docs/desktop.md#recommended-ranges-ui-labels).
  Do not infer window coefficients from the string `hamming`: preserve MFCC
  v1 reads and v2 saves/imports. Keep spectrogram, selected matrix and settings.
- Compare uses DTW or online discrete/continuous HMM. Proximity indexes
  filter candidates before DTW. ANN and persisted HMM train from dictionary
  entries by feature, not raw folders. Honor saved profiles and ANN splits.
- Keep Kalman offline source choices and live tracking. Stop capture on
  exit from live mode. Show innovation stability, not a probability.
- Use `data/dictionary.py` for atomic writes. Recover trailing text only
  after a complete array of objects. Never overwrite a truncated dictionary.
  Keep legacy MFCC-only entries readable and avoid concurrent writers.

## Protect research and data

- Implement new mathematical methods from first principles. Do not replace
  existing NumPy/SciPy compatibility paths without explicit parity checks.
- Preserve frozen code, protocols, checksums, results and file paths. Use new
  versioned outputs. Never retune on test data or reuse consumed reserves.
- Use synthetic inputs and temporary storage in tests. Do not publish audio,
  identifiers, `speech_dictionary.json`, `mswc_microset/`, `trained_models/`,
  `proximity_indexes/` or `private_experiments/`. MSWC import writes the
  dictionary without the manual save profile check. Use a compatible or
  separate dictionary and limit languages and counts for authorized runs.

## Verify

From the project root in the project environment:

```bash
python3 -m speech_processing
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 -B -m unittest discover -s tests -q
python3 -B -m scripts.audit_algorithm_overlap
```

For migrations, also run the [cross-version checks](docs/compatibility_iv5.md).
CI compares against the pinned pre-modular revision, not a moving branch.
Keep the lab scope notes in `app.workspace.LAB_SCOPE` separate from session status.
Distinguish synthetic parity from recognition accuracy, listening quality
and physical device tests.
