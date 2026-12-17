# Speech Processing Demo (PyQt6)

Desktop app for recording speech, segmenting isolated words, extracting features, and doing template-based recognition with DTW.

## Features

- Mode menu to switch between:
  - `Speech Recognition`
  - `Kalman Speech Following`
  - `Indexed Proximity Recognition`
  - `ANN Recognition`
  - `HMM Persisted Recognition`
- Record audio from microphone.
- Segment speech with short-time methods (`energy`, `zcr`, `energy_zcr`, `entropy`).
- Segmentation uses adaptive robust thresholds + feature smoothing + hysteresis/hangover + post-merge/min-duration cleanup.
- Fricative onsets are handled with high-band energy cues plus onset pre-roll to better keep starts like Spanish `s` (`seis`, `siete`).
- Choose feature mode per operation: `mfcc`, `bark`, `lpc`, or `wavelet`.
- Choose segment selection strategy: `manual` or `auto-best`.
- Save labeled segments to a JSON dictionary.
- Extract and store:
  - Spectrogram frames
  - One selected feature matrix (`mfcc`/`bark`/`lpc`/`wavelet`) per entry
- Compare selected segmented utterances against dictionary entries using Dynamic Time Warping (DTW).
- Compare using selectable backends:
  - `dtw`
  - `hmm-discrete` (with clustering + vector codebook quantization)
  - `hmm-continuous` (Gaussian emissions)
  - Note: HMM models are trained on-the-fly at compare time from current dictionary entries (not persisted pre-trained models).
- Indexed recognition with DTW re-ranking over proximity structures:
  - `bktree`
  - `fqt`
  - `fixed_height_fqt`
  - `permutation` (pivot-permutation index)
  - `lsh` (with alignment constellation visualization)
- Import `MSWC` utterances into dictionary as MFCC entries (language/filter caps in UI).
- ANN recognition mode (from-scratch MLP): preprocessing, feature extraction, train/test, save/load, segment classification.
- Persisted HMM mode: train/save/load pre-trained HMM bundles and classify new segments.
- Visualize **Spectrogram** and **Cepstrogram** from recorded audio/segments.
- Visualize **Wavelet Scalogram** (frame-scale energy diagram).
- Run **LPC Speech Synthesis** (analyze/resynthesize) and playback.
- Run **Kalman speech-following demo** (short-time energy tracking).
- Tune DSP parameters from UI (frame/hop, thresholds, pre-emphasis, LPC order, wavelet scales) with recommended ranges.
- Apply ready presets: `Quiet Room`, `Noisy Room`, `Fast Speech`.

## Architecture

- `speech_recognition_app.py`: PyQt6 UI and user interaction flow only.
- `speech_dsp.py`: digital signal processing and feature extraction logic.
- `speech_hmm.py`: HMM recognition backends (discrete and continuous).
- `speech_proximity.py`: proximity index abstractions, persistence, and DTW-based indexed query.
- `dataset_tools.py`: MSWC ingestion and audio loading/resampling utilities.
- `speech_ann.py`: from-scratch ANN (MLP) training/evaluation/inference.
- `speech_hmm_persist.py`: persisted HMM bundle training/save/load/query.

## Recognition Docs

- Reimplementation guides per recognition system:
  - `docs/recognition/README.md`
  - `docs/recognition/dtw_baseline.md`
  - `docs/recognition/hmm_online.md`
  - `docs/recognition/proximity_indexes.md`
  - `docs/recognition/ann_recognition.md`
  - `docs/recognition/hmm_persisted.md`
- `dictionary_store.py`: dictionary schema creation, persistence, and lookup helpers.
- `audio_io.py`: audio capture/playback adapter over `sounddevice`.

## Processing Defaults

The current implementation is configured with:

- Sampling rate: `8000 Hz`
- Frame size: `30 ms`
- Hop size: `10 ms`
- Window: `Hamming`
- Pre-emphasis: `0.97`
- MFCC: `15` Mel filters/coefficients, `fmin=80 Hz`, `fmax=4000 Hz`
- LPC order: `12` (common recommendation for `8 kHz`)
- Wavelet scales: `6..24`
- HMM states: `5`
- Discrete HMM codebook size: `32`
- HMM training iterations: `10`

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python3 speech_recognition_app.py
```

## Basic Workflow

1. Click **Record**.
2. Click **Segment** (select segmentation method if needed).
3. Use **Clear Segments** to remove segmentation markers and re-run if needed.
4. Optionally inspect **Show Spectrogram** / **Show Cepstrogram**.
5. Optionally inspect **Show Wavelet**.
6. Optionally run **Synthesize LPC** then **Play LPC**.
7. Choose **Features** (`mfcc`/`bark`/`lpc`/`wavelet`) and **Segment pick** (`manual` or `auto-best`), then click **Save Segment** and enter a label.
8. Repeat to build dictionary entries.
9. Select **Recognition backend** (`dtw`, `hmm-discrete`, `hmm-continuous`).
10. Use the same **Features** mode and click **Compare** to match a segment against dictionary entries.

## Kalman Following Mode

1. Open menu **Mode → Kalman Speech Following**.
2. Choose source (`auto-best segment`, `manual segment`, or `whole recording`).
3. Set Kalman parameters:
   - Process noise `Q` (recommended `1e-5` to `1e-2`)
   - Measurement noise `R` (recommended `1e-3` to `1e-1`)
4. Click **Run Kalman Demo** for offline analysis of selected audio.
5. Or click **Start Live** to track microphone energy in real time, then **Stop Live**.
6. In live mode, confidence is shown as a percentage based on the rolling innovation stability.
7. Optional: **Play Source**.

## Indexed Proximity Recognition Mode

1. Open menu **Mode -> Indexed Proximity Recognition**.
2. Select **Feature type** (`mfcc`, `bark`, `lpc`, `wavelet`).
3. Select **Index type** (`bktree`, `fqt`, `fixed_height_fqt`, `permutation`, `lsh`).
4. Build index data:
   - **Init Empty Index** then **Add Dictionary Entry** repeatedly (one-by-one indexing), or
   - **Build Full Index** to ingest all matching dictionary entries at once.
5. Save/load optimized compressed index snapshots with **Save Index** / **Load Index**.
6. Record + segment an utterance in recognition mode, then click **Query Indexed Recognition**.
7. Distances are always computed with **DTW** on candidate matches.
8. For `lsh`, the plot renders an alignment constellation image by feature row.
9. Use **Index Stats** panel to monitor indexed items/labels, feature dimensions, estimated memory, and latest build/load/query timings.

### MSWC Import (Inside Proximity Mode)

1. Ensure dataset folder exists at `mswc_microset/` in project root.
2. Select language (`es`, `en`, `es+en`).
3. Set `MSWC max per label` (`0` means all per label).
4. Set `MSWC max/language` (`0` means no language cap).
5. Click **Import MSWC -> Dictionary (MFCC)**.

Note: the microset can be very large; keep caps for practical imports and gradually increase.

## ANN Recognition Mode

1. Open menu **Mode -> ANN Recognition**.
2. Select feature type and ANN hyperparameters (hidden units, epochs, learning rate, test ratio).
3. Click **Train ANN** (trained from dictionary entries of selected feature type).
4. Click **Test ANN** to evaluate on held-out split.
5. Use **Save ANN Model** / **Load ANN Model** for persistence.
6. Record + segment a new utterance and click **Classify Selected Segment**.

## HMM Persisted Recognition Mode

1. Open menu **Mode -> HMM Persisted Recognition**.
2. Select feature type and HMM type (`discrete` or `continuous`) plus training parameters.
3. Click **Train Persisted HMM** to build per-label models from dictionary.
4. Save/load bundles with **Save HMM Bundle** / **Load HMM Bundle**.
5. Record + segment a new utterance and click **Classify Selected Segment**.

## Recommended Ranges (UI Labels)

- Frame length: `20-40 ms` (default `30`)
- Hop length: `5-15 ms` (default `10`)
- Pre-emphasis: `0.95-0.98` (default `0.97`)
- Energy/ZCR/Entropy threshold ratios: `0.05-0.20`
- Onset pre-roll: `30-80 ms` (default `50 ms`)
- Fricative band low cutoff at `8 kHz`: `1400-2400 Hz` (default `1800 Hz`)
- LPC order at `8 kHz`: `10-14` (default `12`)
- Wavelet scales: `6-24`
- HMM states: `4-8`
- Discrete codebook size: `16-64`
- HMM iterations: `5-15`

## Dictionary File

The app writes `speech_dictionary.json` in its working directory (the project
root if launched there).

- If the file does not exist, it is created on first save.
- **Save Segment** only appends if the new entry's extraction settings match
  the existing entries of the same feature type. If changing settings or moving
  from legacy MFCC v1 to v2, run the app from a different working directory to
  use a separate dictionary.
- Recognition supports current entries and older legacy MFCC-only entries.

Each entry stores metadata, `feature_type`, spectrogram, selected feature matrix, and extraction settings (including pre-emphasis).

## Experimental CNN: recognize one local recording

This opt-in command is separate from the desktop app. It accepts one isolated
Spanish digit, from `cero` to `nueve`, and requires a compatible energy-cut
CNN checkpoint you already trust. The repository does not ship any checkpoint,
recordings, or training data. Pass the checkpoint's expected SHA-256 from a
trusted source; a digest checks file identity, not who produced it.

```bash
python3 -B -m experiments.cnn_file_acceptance \
  --checkpoint ./model.npz --checkpoint-sha256 "$CHECKPOINT_SHA256" ./digit.wav
```

The input must be a regular local file, under 16 seconds and no larger than
4 MiB. WAV requires 8 kHz mono signed 16-bit PCM. MP3 and M4A require a local
FFmpeg installation; M4A also needs seekable descriptor (`fd`) support and
was checked with synthetic AAC. If your FFmpeg build lacks it, use a compatible
WAV instead. The command does not accept URLs or network shares, passes only
bytes or an inherited descriptor to FFmpeg, and does not write into the input
file or its folder. Its temporary M4A input is removed after conversion.
The checkpoint reader accepts only bounded numeric arrays and JSON, not pickle.

The command prints a JSON prediction or `no_prediction` if the energy detector
does not find exactly one valid segment. It does not fit a model or report
calibrated confidence. The file-format tests do not measure digit accuracy,
microphone behavior, or recognition of continuous speech.
