# Speech Processing Demo (PyQt6)

Desktop app for speech analysis and synthesis, Kalman tracking and isolated-word recognition.
See the [consolidation roadmap](ROADMAP.md), [Signal Laboratory](docs/signal_laboratory.md)
and [recognition guides](docs/recognition/README.md).

## Features

- Mode menu to switch between:
  - `Speech Recognition`
  - `Kalman Speech Following`
  - `Indexed Proximity Recognition`
  - `ANN Recognition`
  - `HMM Persisted Recognition`
  - [`Signal Laboratory`](docs/signal_laboratory.md): synthetic signals, PCM WAV import/export, interactive transform views and numerical checks. Independent of recognition inputs and models.
  - [`Formant validation 4.12`](docs/formant_closure_412.md): read-only comparison of fixed and adaptive tracking over five vowels. Uses aggregate development results, not a microphone or a local speech corpus.
  - [`LPC Analysis and Synthesis`](docs/lpc_synthesis_52.md): compare and play the original, continuous residual and reconstruction on one time axis. Try a generated vowel, PCM WAV or recording snapshot. Toggle 16-bit residual and click **Apply settings** to inspect quantization error. Separate from **Synthesize LPC**.
  - [`Glottal Excitation`](docs/glottal_53.md): compare the residual, fractional impulse train, Rosenberg pulse and mixed source through the same LPC filters. Adjust target pitch and noise, then listen to each excitation or its filtered output.
  - [`LPC Vocoder`](docs/vocoder_54.md): estimate pitch, voicing and energy from a synthetic example, PCM WAV or recording snapshot. Compare the input and parameter-only reconstruction before and after adaptive level control. No residual is sent to the decoder.
- Record audio from the microphone, open a PCM WAV or generate a synthetic example.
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

The [module map and migration checks](docs/architecture.md) describe the
new import paths and the compatibility entry points retained at the root.

- [app](speech_processing/app/): Qt layouts, actions and mode routing.
- [dsp](speech_processing/dsp/): preprocessing, segmentation and features.
- [data](speech_processing/data/): audio I/O, MSWC, dictionary I/O and schemas.
- [recognition](speech_processing/recognition/): extraction contracts, DTW, HMM, ANN and indexes.
- [tracking](speech_processing/tracking/) and [synthesis](speech_processing/synthesis/): Kalman and desktop LPC.
- [experiments](experiments/): isolated benchmarks and CNN. Frozen laboratory
  modules and reproduction scripts retain their original paths.

## Recognition Docs

- Reimplementation guides per recognition system:
  - `docs/recognition/README.md`
  - `docs/recognition/dtw_baseline.md`
  - `docs/recognition/hmm_online.md`
  - `docs/recognition/proximity_indexes.md`
  - `docs/recognition/ann_recognition.md`
  - `docs/recognition/hmm_persisted.md`
  - `docs/recognition/extraction_contract.md`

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

From the project root, use either entry point with the same working directory:

```bash
python3 -m speech_processing
# Equivalent legacy command:
python3 speech_recognition_app.py
```

## Basic Workflow

Choose a mode from the sidebar, the compact selector in a narrow window, or
the **Mode** menu. Recognition, Kalman, proximity, ANN and persisted HMM
share the input and segment boundaries. The five laboratory pages retain
their own controls and don't replace that input.

**Try it without a microphone:** in **Speech Recognition**, click **Example**,
then **Segment** with the default settings. Expect two highlighted regions.
Choose **Spectrogram** and select **Whole recording**. Switch between
**Cepstrogram**, **Wavelet** and **Waveform** in the same pane. This is
synthetic audio for testing the interface, not a recognition benchmark.

1. Click **Record** or **Open WAV**. WAV accepts mono/stereo integer PCM,
   8–48 kHz, up to 30 seconds and 12 MB. Audio is converted to mono at 8 kHz.
   Successful replacement clears segments and previous LPC synthesis. No
   dictionary entry is created automatically.
2. Choose **Segmentation** and click **Segment**. To retry, use **Clear Segments**;
   **Show Advanced Parameters** exposes presets and DSP settings.
3. Optionally run **Synthesize LPC** then **Play LPC**.
4. Choose **Feature** (`mfcc`/`bark`/`lpc`/`wavelet`) and **Segment selection**
   (`manual` or `auto-best`), then click **Save Segment** and enter a label.
5. Repeat to build dictionary entries.
6. Record or import a query and segment it. Choose the same **Feature**, select
   **Backend** (`dtw`, `hmm-discrete`, `hmm-continuous`) and click **Compare**.

## Kalman Following Mode

1. Open menu **Mode → Kalman Speech Following**.
2. Choose source (`auto-best segment`, `manual segment`, or `whole recording`).
3. Set Kalman parameters:
   - Process noise `Q` (recommended `1e-5` to `1e-2`)
   - Measurement noise `R` (recommended `1e-3` to `1e-1`)
4. Click **Run Kalman Demo** for offline analysis of selected audio.
5. Or click **Start Live** to track microphone energy in real time, then **Stop Live**.
6. **Innovation stability** summarizes recent tracking residuals, not a probability of correct recognition. Leaving this mode stops live capture.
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
9. Open **Index statistics** to monitor indexed items/labels, feature dimensions, estimated memory, and latest build/load/query timings.

### MSWC Import (Inside Proximity Mode)

1. Ensure the dataset folder exists at `mswc_microset/` in the project root and expand **MSWC import settings**.
2. Select language (`es`, `en`, `es+en`).
3. Set `MSWC max per label` (`0` means all per label).
4. Set `MSWC max/language` (`0` means no language cap).
5. Click **Import MSWC -> Dictionary (MFCC)**.

Note: the microset can be very large; keep caps for practical imports and gradually increase.

## ANN Recognition Mode

1. Open menu **Mode -> ANN Recognition**.
2. Select feature type and ANN hyperparameters (hidden units, epochs, learning rate, test ratio).
3. Click **Train ANN** to train on dictionary entries of the selected feature type. With complete `speaker_id` metadata, the split holds out whole speakers. Otherwise it stratifies by label and groups exact duplicate records; speakers may overlap. Both paths retain every label in training. Test metrics show `n/a` if no examples can be held out.
4. Click **Test ANN** to reuse the exact saved held-out records and label mapping, never a new split. Changing the test-ratio control only affects future training. Dictionary reordering is safe, but adding/removing/changing usable records of the model's feature type requires restoring the experiment snapshot or retraining. See [persisted experiment details](docs/recognition/ann_recognition.md#persisted-experiment-identity).
5. Use **Save ANN Model** / **Load ANN Model** to persist weights, normalization, vocabulary, split fingerprints, and DSP extraction settings. Models without split metadata must be retrained to enable **Test ANN**. Keep a copy of the experiment dictionary; its feature data is not embedded in the model.
6. Record + segment a new utterance and click **Classify Selected Segment**.

## HMM Persisted Recognition Mode

1. Open menu **Mode -> HMM Persisted Recognition**.
2. Select feature type and HMM type (`discrete` or `continuous`) plus training parameters.
3. Click **Train Persisted HMM** to build per-label models from dictionary.
4. Save/load bundles with **Save HMM Bundle** / **Load HMM Bundle**.
5. Record + segment a new utterance and click **Classify Selected Segment**.

### Saved DSP Settings (ANN And Persisted HMM)

Both trainers reject mixed extraction profiles and save the dictionary-derived sampling rate, frame/hop lengths, pre-emphasis, window, and feature-specific parameters. The **Model DSP** label shows these settings after training/loading. Live classification uses them even if you change DSP controls afterward; sampling-rate mismatches are rejected rather than silently resampled. Segmentation still uses its normal UI settings.

Incomplete legacy dictionary metadata requires confirmation before training with documented assumptions, which remain visible in saved models. Models with no saved extraction profile remain loadable but require explicit consent to use current DSP settings for each live query. Retrain from verified metadata to remove this uncertainty. See [the extraction contract and migration rules](docs/recognition/extraction_contract.md).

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

### Dictionary Safety

- Saves write a temporary file in the dictionary's directory, flush and sync it, then atomically replace the destination. Failed writes leave the previous dictionary unchanged.
- Existing file permissions and legacy MFCC entries are preserved.
- A missing file is treated as a new dictionary. An empty, truncated, non-UTF-8, or invalid file raises `DictionaryCorruptionError`; saving and importing will not overwrite it. The UI displays an error instead of reporting success.
- Recovery accepts a complete JSON array of entry objects followed by stray trailing text. It does not guess missing brackets or salvage incomplete arrays. Back up damaged files before repairing them or restoring a known-good copy.
- A hard process exit can leave a hidden `.speech_dictionary.json.*.tmp` file. It is never loaded as the dictionary; ordinary failure paths remove their temporary files.
- Atomic replacement prevents partially published JSON; it does not coordinate concurrent writers. Run only one dictionary-writing app/import process at a time.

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

## Regression Tests

With the project dependencies installed, run:

```bash
QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -v
```

These tests use temporary dictionaries and synthetic audio, not your real dictionary or MSWC folder. They cover corruption handling, serialization/write/sync/replace failures, process exit during a write, legacy compatibility, MSWC ingestion, and UI error handling.

ANN regression tests cover complete-vocabulary output sizing, class-preserving splits, singleton and duplicate handling, persisted held-out membership and label encoding, save/load metric reproduction, dictionary reordering/change detection, legacy models, and UI reporting when test samples are unavailable. No machine-learning libraries are used for the splitter or ANN.

Extraction-contract tests cover MFCC/Bark/LPC/wavelet profile recovery, custom feature parameters, mixed-profile rejection, sampling-rate and width checks, legacy assumptions, model persistence, and model-owned UI query extraction.

Continuous-HMM regression tests also check pooled posterior-weighted variance, zero occupancy, large-offset numerical stability, online recognition, and persisted model round-trips. Existing continuous bundles must be retrained and saved to use the corrected variance calculation; their file format and stored features are unchanged. See [the HMM training guide](docs/recognition/hmm_online.md#continuous-gaussian-updates-from-scratch).

Continuous-HMM likelihoods and training posteriors are now calculated directly in log space using handwritten log-sum-exp. Regression tests compare them with independent state-path enumeration and cover underflowing emissions and long 15-dimensional queries. Loaded bundles immediately use the corrected scorer; retrain and save models to replace parameters learned by the earlier trainer. See [the log-domain implementation guide](docs/recognition/hmm_online.md#continuous-likelihood-and-posteriors-in-log-space).
