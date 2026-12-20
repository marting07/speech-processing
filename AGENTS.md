# Speech Processing AGENTS

## Purpose

PyQt6 desktop app for speech recording, segmentation, feature extraction, and isolated-word recognition with multiple backends: DTW, online HMM, indexed proximity search, ANN, persisted HMM, plus Kalman speech-following mode.

## File Map

- Canonical package: `speech_processing/`. Root modules are compatibility
  entry points; use the owning module for changes. See `docs/architecture.md`.
- UI, mode routing and layouts: `speech_processing/app/`
- Preprocessing, segmentation and features: `speech_processing/dsp/`
- DTW, online and persisted HMM, proximity, ANN and saved profiles: `speech_processing/recognition/`
- Tracking and synthesis: `speech_processing/tracking/`, `speech_processing/synthesis/`
- Audio, dictionary persistence/schema and MSWC import: `speech_processing/data/`
- Benchmarks and CNN: `experiments/`. Keep frozen `signal_lab/` and `scripts/` paths intact.
- Dictionary data: `speech_dictionary.json`
- Local dataset root: `mswc_microset/`
- Recognition system docs: `docs/recognition/`

## Run

- `python3 -m speech_processing` or `python3 speech_recognition_app.py`
- `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 -B -m unittest discover -s tests -q`

## Current Workflow Decisions

- Mode switch is menu-driven:
  - `Speech Recognition`
  - `Kalman Speech Following`
  - `Indexed Proximity Recognition`
  - `ANN Recognition`
  - `HMM Persisted Recognition`
- Recognition backends supported in UI:
  - `dtw`
  - `hmm-discrete`
  - `hmm-continuous`
- Indexed proximity mode uses candidate filtering via chosen index (`bktree`, `fqt`, `fixed_height_fqt`, `permutation`, `lsh`) and DTW for final ranking.
- `Import MSWC -> Dictionary (MFCC)` expects dataset under `mswc_microset/`; use language/per-label/language caps for controlled ingest.
- ANN and Persisted HMM training buttons operate on dictionary entries (filtered by selected feature type), not directly on raw dataset folders.
- Segment selection strategy is explicit:
  - `manual`
  - `auto-best` (default for save/compare automation flows)
- Advanced DSP parameters are shown in a collapsible panel; keep compact startup behavior.
- Presets are part of the normal flow (`Quiet Room`, `Noisy Room`, `Fast Speech`, `Custom`).

## Defaults And Ranges

- Sampling rate: `8000 Hz`
- Frame length: `30 ms` (recommended range `20-40 ms`)
- Hop length: `10 ms` (recommended range `5-15 ms`)
- Pre-emphasis: `0.97` (recommended range `0.95-0.98`)
- Threshold ratios (`energy`, `zcr`, `entropy`): typical `0.05-0.20`
- LPC order: `12` at `8 kHz` (recommended `10-14`)
- Wavelet scales: `6-24`

## Kalman Mode Notes

- Supports offline source modes (`auto-best segment`, `manual segment`, `whole recording`) and live microphone tracking.
- Live mode confidence is based on rolling innovation stability; keep this metric visible in UI updates.

## Data Compatibility Notes

- Keep backward compatibility with existing entries in `speech_dictionary.json` (including legacy MFCC-only records).
- New saves should continue to include extraction settings and selected feature matrices alongside spectrogram metadata.
- `dictionary_store.py` now recovers gracefully from partially written JSON tails to reduce import/training interruptions after interrupted writes.
