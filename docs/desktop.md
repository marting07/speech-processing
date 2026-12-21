# Desktop guide

[Quick start](../README.md) · [Recognition algorithms](recognition/README.md) · [Signal Laboratory](signal_laboratory.md)

## Navigation by domain

The sidebar and the compact selector group the same ten views by task.
The **Mode** menu keeps its original names and order. The initial page is
**Speech Recognition**, labeled **DTW / Online HMM** in the sidebar.

| Domain | Sidebar entries | Input |
|---|---|---|
| Analysis | Signal laboratory | Generator, WAV or explicit session copy |
| Recognition | DTW / Online HMM, Proximity index, Neural network, Saved HMM | Shared recording and segments |
| Tracking | Kalman energy | Shared recording or live microphone |
| Synthesis | LPC synthesis, Glottal excitation, LPC vocoder | Independent sources or explicit session copies |
| Research | Formant validation | Read-only results, no audio transfer |

In a narrow window, focus the selector and press **Space** to open the
grouped menu. **Escape** dismisses it without switching. With the selector
closed, **Up/Down** follow the sidebar order and **Home/End** go to the first
or last view. Leaving live Kalman stops capture. Resizing alone does not
change mode, record audio or replace a laboratory copy.

## Speech Corpus Studio

Open **Corpus > Speech Corpus Studio**. This is a dialog, not an eleventh
mode. It stops live Kalman capture and leaves the shared recording intact.
Select the pilot or full design and a seed. Switch **Session** to inspect
the complete Spanish prompts. **Preview only** needs no speaker or writes.

**Add speaker** requires adult and voluntary registration confirmation.
**Save plan** binds the entire design to the selected speaker. Reopen it
under **Plan**; choose **New design** for a separate assignment. **Withdraw**
blocks future assignments, captures and reviews without deleting prior records.

1. Select a saved plan and session. Click **Guided recording** and confirm
   separate permission for local storage of voice and background audio.
2. Click **Calibrate (3 s)**. Stay quiet; repeat if the room changes.
   Use a microphone that supports 16 kHz mono. No device opens on preview.
3. Click **Record** and follow the entire Spanish prompt at the requested
   pace. Leave quiet margins, then **Stop**. Capture ends at 12 seconds.
4. **Listen**, review warnings, then **Discard take** to retry or **Save
   and next** to commit. Saving the first take also saves the room recording.
   Close discards unsaved audio. Reopen the same plan and session to resume
   with new permission and calibration. Do not run multiple recorders.

For a saved plan, choose **Explore and review**. Set the session or
**All sessions**, select **Pending**, then **Review selected**. Listen and type
what was said, including any repeated digits. Use a local reviewer code such
as `R1`. Choose the observed speed and internal pause (N/A for a single
digit). **Compare with prompt** reveals the instructions without filling the
transcript. Save a draft, reject with a reason, or confirm after listening
and save a verified revision. Reopen a take to correct it without overwriting
earlier revisions.

**Verified coverage** uses the last revision per take for the selected
speaker, plan and session scope, not the recordings queue filters.

**Partitions** opens a separate audit. Choose **Personal** for the whole
selected five-session plan or **Independent** for the global eligible
registry. **Preview** reads recordings and reports counts without saving.
Use **Seal** only after the collection and human review are final. A seal
cannot be replaced. **Verify seal** checks sources again without running
recognition. See [split rules and exclusions](recognition/corpus_partitions.md).
See [private storage and protocol](recognition/corpus_studio.md).

## Which settings affect recognition?

The five laboratory pages show their scope below the active view. Changing
an experimental tracker in **Signal Laboratory** does not change **Compare**,
the dictionary profile or **Voice analysis**. **Formant validation** reads
published tables, not your session. The three synthesis pages have their own
inputs and outputs; their playback controls do not train a recognizer.

Use [Voice analysis](#voice-analysis) for the fixed comparison and
[Signal Laboratory](signal_laboratory.md) to vary parameters. The experimental
CNN remains a separate command. For manual microphone and playback checks,
see the [device checklist](compatibility_iv5.md#dispositivos-físicos).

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
2. Choose **Segmentation** (`energy`, `zcr`, `energy_zcr`, `entropy`) and click **Segment**. To retry, use **Clear Segments**;
   **Show Advanced Parameters** exposes DSP settings and the Quiet Room, Noisy Room, Fast Speech and Custom presets.
   Adaptive thresholds, smoothing, hysteresis, hangover and gap merging
   affect boundaries. High-band energy and onset pre-roll help preserve
   initial fricatives such as /s/ in *seis* and *siete*.
3. Optionally run **Synthesize LPC** then **Play LPC**.
4. Choose **Feature** (`mfcc`/`bark`/`lpc`/`wavelet`) and **Segment selection**
   (`manual` or `auto-best`), then click **Save Segment** and enter a label.
5. Repeat to build dictionary entries.
6. Record or import a query and segment it. Choose the same **Feature**, select
   **Backend** (`dtw`, `hmm-discrete`, `hmm-continuous`) and click **Compare**.

## Voice analysis

1. In **Speech Recognition**, click **Example** and optionally **Segment**.
   **Voice analysis...** opens a comparison on a copy. Choose the recording
   or a numbered segment; the selection here is independent of **auto-best**
   and **Copy to lab**. No microphone, dictionary or model is required.
2. Check the interval above the plots. All four share the session time axis
   and use the first two seconds of the selected 8 kHz signal, starting at
   its actual boundary. A selection shorter than 40 ms clears the plots and
   disables playback. Choose a longer interval to continue.
3. Compare the original waveform, [pitch](pitch_tracking.md) (F0),
   [formants](formant_tracking_45.md) (F1–F3) and [LPC1 output](vocoder_54.md).
   Gaps mean no supported estimate, not zero Hz. Counts measure coverage,
   not accuracy or confidence. F0 and formants use complete 30 ms frames;
   LPC1 independently estimates pitch over padded 40 ms windows.
4. **Play original** and **Play vocoder** use the same gain, attenuating
   both if needed for playback only. **Stop**, switching intervals or
   closing the window stops this preview. Nothing plays automatically.

This offline comparison uses fixed profiles, not the recognition preset.
It does not replace **Synthesize LPC**, change the current lab pages or
save audio, features or packets. Use the laboratory for adjustable settings.

## Cepstral synthesis

Open **Synthesis → Cepstral synthesis...** without switching modes. This
offline experiment stops live tracking. Pick a synthetic vowel or a copy
of the current recording or segment (8 kHz, 40 ms minimum, first 2 s).
For a WAV, import it in the main workspace first.

Compare **CEP1 / synthetic source** with **Full cepstrum + phase** and
**LPC 5.2 + residual**. The slider inspects the input spectrum and CEP1
envelope, regardless of the waveform selected. Playback uses a shared
gain; metrics use the unattenuated signals. Closing the dialog does not
save a packet or change the session. See the [method and results](cepstral_55.md).

## Griffin-Lim phase recovery

Open **Synthesis → Griffin-Lim phase recovery...**. Choose a synthetic vowel
or a working-rate session copy as in [5.5](#cepstral-synthesis). Opening
this offline comparison stops live tracking. No playback starts automatically.

Choose GL0 (noise phase), GL1, GL4, GL8, GL16 or GL32. The curve measures
the magnitude error after reanalyzing each reconstruction. Selecting CEP1,
full cepstrum with phase or LPC 5.2 adds that reference as a dashed line.
The RMS error compares waveforms, not spectrograms. Use **Play original**
and **Play selection** at the same gain. **Stop**, changing either selector
or closing stops playback. [Algorithm, validation and limits](griffin_lim_56.md).

## PSOLA pitch and duration

Open **Synthesis → PSOLA pitch and duration...**. The offline preview
stops live tracking. Start with a synthetic vowel or the first two seconds
of a copied 8 kHz recording or segment (minimum 40 ms). Both plots use
milliseconds from the selection start and a shared amplitude scale.

1. Leave **Duration** at 1.00 and set **Pitch** to 1.25. The lower waveform
   should have more closely spaced voiced marks, not a shorter time axis.
2. Set **Pitch** to 1.00 and **Duration** to 0.80. Check the output length.
   Both factors allow 0.80 to 1.25. If no voiced marks are found, only
   duration changes. **Reset to 1.00** restores both factors.
3. Compare **Play original** with **Play PSOLA** at a shared gain. Changing
   a control, changing the selection or closing stops playback. Nothing
   is saved or sent to recognition. See [results and limits](psola_57.md).

For the separate offline comparison across synthesis methods, see
[blind listening](listening_phase5.md). It is not run by the desktop.

## Voice transformation

Open **Synthesis → Voice transformation...**. Start with a synthetic
vowel. For a recording or segment, the preview takes up to two seconds
of the 8 kHz snapshot (minimum 40 ms). It stops live capture and never
replaces the original, edits segments or feeds the recognizer.

1. Keep **Pitch** and **Duration** at 1.00. Set **Formants** to 1.10.
   This shortens the waveform inside voiced grains to move the spectral
   envelope upward. It does not set each formant individually.
2. Compare **Play PSOLA** with **Play result**. Both use the same pitch
   and duration. The lower plot compares their mean spectra on one dB
   scale. Peaks are not tracked F1, F2 or F3 values. The two waveforms
   compare original and result on shared time and amplitude scales.
3. Try **Pitch** 0.80, **Duration** 1.25 and **Formants** 0.90. In noise,
   estimated F3 may not move down as requested. Without voiced marks,
   only duration changes. **Reset to 1.00** restores all three controls.

Playback uses a shared gain and stops when changing a setting, switching
sources or closing the preview. See [validation and limits](transformation_71.md).

## Spectral subtraction

Open **Enhancement → Spectral subtraction...**. This stops live tracking
without changing mode. Choose a synthetic vowel, white or colored noise,
0/10/20 dB and magnitude or power subtraction. Read the alignment of the
mixture and filtered waveforms above the time-frequency gain map. Dark
means more suppression. The SNR change uses the known synthetic reference.

For **Session / noise first**, first record or import a clip that starts
with **400 ms of noise only**, then at least 40 ms of speech. The preview
uses a copy of the first 2 s after calibration, not the selected segment.
There is no automatic speech detector: speech in the calibration may
suppress speech in the output. No clean playback or SNR score is available
on real recordings. A silent calibration leaves the input unchanged.

Playback uses the same attenuation across both rules and the corresponding
inputs. Switching source, noise, level or rule stops playback. Closing
does not save or replace audio, segments, features or recognition defaults.
See [method and evidence](enhancement_61.md).

## Wiener comparison

Open **Enhancement → Wiener comparison...**. This optional offline view
uses the same [sources and calibration](#spectral-subtraction) as 6.1.
Choose **Wiener**, **Magnitude** or **Power** under **Rule**. Switching
rules reuses all three results, the amplitude scale and playback gain.
The gain map shows what the selected method retains, not input energy.

For a synthetic vowel, compare **SNR change** (higher is better) and
**Voice error** (lower is better). The latter measures how much the
estimated mask changes the clean component. For a session, the first
400 ms must contain noise only. There is no clean reference, so neither
metric is available. No filter is applied to the recognizer or saved
recording. See [paired results and limitations](wiener_62.md).

## LMS noise cancellation

Open **Enhancement → LMS noise cancellation...**. This stops live tracking
and runs a synthetic two-channel example without reading your recording.
Unlike the 400 ms calibration in 6.1 and 6.2, LMS needs a noise reference
throughout the signal.

1. Choose a vowel, noise type and input SNR. **Synchronous** uses the noise
   source before a simulated propagation delay and filter. **Independent**
   supplies unrelated noise of the same type. Switching the reference
   preserves the primary mixture, waveform scale and playback gain.
2. Compare the mixture and LMS output. The bottom plot shows both references:
   each point is the noise reduction over a 40 ms block without resetting LMS.
   The heavier line indicates the selected reference.
3. Try **Colored** at **20 dB**. Noise reduction alone does not measure
   signal fidelity. Check **SNR change** and **Voice error** as well.
   The clean signal is used for diagnostics and optional playback only.

Nothing plays automatically or is saved. Changing any selector or closing
stops playback. See [results, limitations and reproduction](lms_63.md).

## NLMS comparison

Open **Enhancement → NLMS comparison...**. This uses the same synthetic
[two-channel setup](#lms-noise-cancellation) as LMS, not a recording.
Both filters start at zero. Their outputs share time and amplitude axes.
The lower plot compares noise reduction over eight successive 40 ms
blocks. A higher curve does not necessarily mean less speech distortion.

Try **Colored** at **20 dB** with **Synchronous**, then switch to
**Independent**. Compare both **SNR change** values against zero (the
unfiltered mixture) and check **Voice error**. Switching the reference
keeps the mixture and playback gain fixed. **Play LMS** and **Play NLMS**
use the selected reference. Nothing is saved or applied to recognition.
See [paired results and limitations](nlms_64.md).

## RLS comparison

Open **Enhancement → RLS comparison...**. Select a vowel, **Colored**,
**20 dB** and **Synchronous**. The three waveforms share a scale. The
first point on each curve measures the first 40 ms, including startup.
Check **SNR change** against the unfiltered mixture (higher is better)
and **Voice error** against the synthetic voice (lower is better).
The curves measure noise alone, not the total error.

Switch to **Independent** without changing the mixture. Use the LMS,
NLMS and RLS buttons to compare outputs at the same playback gain.
The dialog stops live capture if active, uses only synthetic examples
and never replaces the recording or segments. See the
[paired evaluation](rls_65.md) for all five vowels and both noise types.

## Kalman enhancement

Open **Enhancement → Kalman enhancement...**. Start with a synthetic
vowel, **Colored** and **10 dB**. Use **Rule** to switch between Kalman,
Wiener, Magnitude and Power without changing the mixture, calibration,
waveform scale or playback gain. Compare **SNR change** (higher is
better) and **Voice error** (lower is better).

The Kalman map shows the observation weight K by time and frequency.
Dark cells favor the predicted spectrum; light cells favor the current
measurement. This is neither a confidence score nor attenuation in dB.
The other three rules show amplitude masks in dB.

For **Session / noise first**, the first 400 ms must contain only noise.
The preview uses the next 40 ms to 2 s. Without a clean reference, SNR
is unknown and voice error is unavailable. Opening this dialog stops
live capture. No recording, segment or recognition input is changed.
See [results and reproduction](kalman_66.md).

## Shared audio session

1. In a main mode use **Example**, **Record** or **Open WAV**. The header
   shows the source revision, rate, duration and segment count. Use
   **Segment** if you want to send just one region.
2. Open **Signal Laboratory**, **LPC Analysis and Synthesis**, **Glottal
   Excitation** or **LPC Vocoder**. The session controls appear in the header
   only when there is input. **Formant validation 4.12** remains read-only.
3. Select **Whole recording** or a numbered interval. Use **8000 Hz** to
   match the desktop samples, or **Original** for a WAV at a different
   rate. Original means decoded mono before resampling, not the stereo file.
   The vocoder always uses the working signal at 8 kHz.
4. Click **Copy to lab** to replace this view's input. Inspect the session
   number and interval in its title. Switching modes or selecting another
   interval does not itself update a copy. The older **Use current recording**
   controls still take the whole working signal regardless of these choices.

The lab keeps its own analysis settings and limits: the signal view displays
up to two seconds at a time; glottal excitation and the vocoder need at least
40 ms and use at most the first two seconds of the copy. No features, labels
or synthetic reference values are transferred. A lab edit never changes the
recording or another view's copy.

Replacing the input starts a new in-memory revision and clears segments,
desktop LPC synthesis and previous query results. Changing segment boundaries
also invalidates dependent results. Cancelled or failed input leaves the
session intact. Models, indexes, dictionary entries and lab copies are not
replaced. Closing the application ends the session; nothing is auto-saved.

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
6. Record or import an utterance and segment it, then click **Query Indexed Recognition**.
7. Distances are always computed with **DTW** on candidate matches.
8. For `lsh`, the plot renders an alignment constellation image by feature row.
9. Open **Index statistics** to monitor indexed items/labels, feature dimensions, estimated memory, and latest build/load/query timings.

### MSWC Import (Inside Proximity Mode)

1. Ensure the dataset folder exists at `mswc_microset/` in the project root and expand **MSWC import settings**.
2. Select language (`es`, `en`, `es+en`).
3. Set **Max per label** (`0` means all per label).
4. Set **Max per language** (`0` means no language cap).
5. Click **Import MSWC -> Dictionary (MFCC)**.

Start small. Defaults: 20 per label and 2,000 per language. Opus requires
FFmpeg on the system path. The importer extracts MFCC v2 from whole clips
using the current frame, hop and pre-emphasis settings; it does not run
desktop segmentation. It skips previously imported source keys. This writes
the dictionary, not the index. Use a separate dictionary when profiles differ:
bulk import does not enforce the per-feature check used by **Save Segment**.

## ANN Recognition Mode

1. Open menu **Mode -> ANN Recognition**.
2. Select feature type and ANN hyperparameters (hidden units, epochs, learning rate, test ratio).
3. Click **Train ANN** to train on dictionary entries of the selected feature type. With complete `speaker_id` metadata, the split holds out whole speakers. Otherwise it stratifies by label and groups exact duplicate records; speakers may overlap. Both paths retain every label in training. Test metrics show `n/a` if no examples can be held out.
4. Click **Test ANN** to reuse the exact saved held-out records and label mapping, never a new split. Changing the test-ratio control only affects future training. Dictionary reordering is safe, but adding/removing/changing usable records of the model's feature type requires restoring the experiment snapshot or retraining. See [persisted experiment details](recognition/ann_recognition.md#persisted-experiment-identity).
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

Incomplete legacy dictionary metadata requires confirmation before training with documented assumptions, which remain visible in saved models. Models with no saved extraction profile remain loadable but require explicit consent to use current DSP settings for each live query. Retrain from verified metadata to remove this uncertainty. See [the extraction contract and migration rules](recognition/extraction_contract.md).

## Processing Defaults

At 8 kHz, a 30 ms frame contains 240 samples and a 10 ms hop contains 80.
Pre-emphasis is 0.97. MFCC uses 15 filters and 15 coefficients, 80–4,000 Hz.
Desktop HMM defaults are 5 states, 32 discrete centroids and 10 iterations.
Online HMM trains at comparison time. Discrete HMM quantizes vectors;
continuous HMM uses Gaussian emissions. See the [online HMM guide](recognition/hmm_online.md).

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

Each new manual entry stores metadata, `feature_type`, spectrogram, selected feature matrix, and extraction settings (including pre-emphasis).

MFCC v1 and v2 use different windows despite the shared `hamming` label.
New manual MFCC entries and MSWC imports use v2. The accompanying spectrogram
uses the historical window. The laboratory also uses different frame boundaries
and Mel weights; do not substitute its output for saved features.
See the [algorithm audit](algorithm_audit_iv1.md).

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


## Continuous HMM compatibility

Continuous-HMM regression tests also check pooled posterior-weighted variance, zero occupancy, large-offset numerical stability, online recognition, and persisted model round-trips. Existing continuous bundles must be retrained and saved to use the corrected variance calculation; their file format and stored features are unchanged. See [the HMM training guide](recognition/hmm_online.md#continuous-gaussian-updates-from-scratch).

Continuous-HMM likelihoods and training posteriors are now calculated directly in log space using handwritten log-sum-exp. Regression tests compare them with independent state-path enumeration and cover underflowing emissions and long 15-dimensional queries. Loaded bundles immediately use the corrected scorer; retrain and save models to replace parameters learned by the earlier trainer. See [the log-domain implementation guide](recognition/hmm_online.md#continuous-likelihood-and-posteriors-in-log-space).
