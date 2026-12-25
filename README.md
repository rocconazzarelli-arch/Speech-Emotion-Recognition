<picture><source media="(prefers-color-scheme: dark)" srcset="docs/cover-dark.svg"><img src="docs/cover-light.svg" alt="The waveform of a 32-second monologue scrolls by while the model names the emotion it hears at each moment" width="100%"></picture>

# Speech Emotion Recognition

It listens to a voice and names the emotion **while the person is still speaking**, from the microphone or from
recordings. The default model was trained and tested on 32,285 clips in English, Italian and German.

The animation replays a real run: the sample monologue in this repository, as the live recogniser hears it, with the
colour of every slice decided at that moment.

```bash
python -m ser stream examples/demo_dataset/recordings/monologue_P022.wav --realtime
```

This is what happens inside one sentence of it:

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/live-dark.svg"><img src="docs/live-light.svg" alt="The model hears a sentence from its first word up to now and updates seven probabilities: after one second it is unsure, at the end it says happy, 73 percent" width="100%"></picture>

- **Live recognition:** the microphone is streamed to a local model, and the audio never leaves the computer (§6.1).
- **One standardised dataset:** six public corpora merged into 7 shared emotions (§3).
- **Five models compared:** from handcrafted features to a pretrained speech encoder (§4).
- **An application:** command line, web page and macOS app. Recordings in, a table of predictions out (§6.2).

> This is a research tool trained mostly on **acted** speech. It is not a medical device. The
> `negative_affect` score is a screening-style proxy, not a clinical measure of anxiety or depression.

---

## 1. Headline results

The default model is a pretrained **WavLM Base+** encoder (frozen) with a small classifier head,
trained on the **combined dataset** (6 corpora, 32,285 clips, 24 h) with noise augmentation.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg"><img src="docs/results-light.svg" alt="Recognition on six corpora: on new speakers it goes from 100 percent on EmoDB to 29 percent on MELD; when the whole corpus is left out of training it drops by 15 to 34 points, 10 on MELD" width="100%"></picture>

| Test speakers never seen in training | Test UAR | Same corpus left out of training |
|---|---|---|
| EmoDB (German, acted; only 87 test clips) | 1.000 | 0.853 |
| TESS (English, acted, single words) | 0.926 | 0.660 |
| RAVDESS (English, acted) | 0.818 | 0.631 |
| **Emozionalmente (Italian, 431 speakers)** | **0.748** (human listeners: 0.66) | 0.453 |
| CREMA-D (English, acted) | 0.744 | 0.407 |
| MELD (English, TV dialogue) | 0.293 | 0.197 |

The metric is UAR (unweighted average recall, i.e. balanced accuracy), computed over the emotions
present in each corpus. Chance is 1/7 to 1/6.

What this means for real recordings (e.g. patients):
1. **Pretrained speech encoders beat models trained from scratch by a wide margin.** On RAVDESS
   (6-fold cross-validation), the WavLM head scores 0.79 ± 0.05, against 0.64 for the CNN and 0.52 for
   the SVM.
2. **On the Italian corpus the model is above the human benchmark** (0.66). It is trained on all
   corpora and tested on unseen Italian speakers.
3. **A new data source costs 15 to 34 UAR points** (10 on MELD, which starts lower). These are the hollow
   dots and the right-hand column above. Patient
   recordings will be a new source, so expect numbers closer to that column until the head is
   fine-tuned on some labelled patient data. The app's `--label-column` measures this directly.
4. **Spontaneous speech is hard.** MELD, from TV dialogue, reaches only ~0.30, which is in line
   with published audio-only results. MELD is also the corpus closest to natural conversation.
5. **Noise augmentation makes the model robust.** On RAVDESS test speakers at an SNR of 10 dB, UAR
   rises from 0.52 to 0.79. The mean UAR on clean audio changes by only 0.002
   (see §5.3).

---

## 2. Quick start

```bash
pip install -r requirements.txt
python -m ser predict examples/demo_dataset/patients.csv -o predictions.csv \
       --segments timeline.csv --label-column true_emotion       # uses the default model
python -m ser ui                                                  # web interface (Live, Upload, Dataset)
python -m ser stream examples/demo_dataset/recordings/monologue_P022.wav --realtime   # live recogniser, simulated
python scripts/eval_live.py --variants all                        # accuracy of the live recogniser
zsh scripts/install_desktop_app.sh                                # desktop app on ~/Desktop
```

The trained models are in `models/`, so `predict`, `ui` and the desktop app work without retraining.
The first run downloads the WavLM encoder from Hugging Face (~380 MB) into the local cache.

Full reproduction (several hours on an Apple M3):

```bash
python -m ser download                                  # RAVDESS
python scripts/download_corpora.py tess emodb meld      # + CREMA-D, Emozionalmente: see §3
python -m ser build-combined                            # -> data/combined/
python -m ser multicorpus wavlm                         # per-corpus, leave-one-corpus-out, noise
python -m ser multicorpus wavlm --noise-aug             # noise-augmented head (becomes default if better)
python -m ser multicorpus cnn --epochs 25               # CNN from scratch on the combined dataset
python -m ser kfold --models svm cnn wavlm wav2vec2     # 6-fold CV on RAVDESS
python -m ser train                                     # original RAVDESS-only SVM + CNN
python scripts/make_figures.py                          # figures -> reports/figures/
```

---

## 3. The combined dataset

### Corpora

| Corpus | Language | Speakers | Clips used | Type | Access | Status |
|---|---|---|---|---|---|---|
| RAVDESS | en | 24 | 1 440 | acted | CC BY-NC-SA 4.0, Zenodo | ✅ used |
| CREMA-D | en | 91 | 7 442 | acted | ODbL, [GitHub](https://github.com/CheyneyComputerScience/CREMA-D) | ✅ used |
| TESS | en | 2 | 2 800 | acted, single words | CC BY-NC 4.0, U. Toronto Dataverse | ✅ used |
| EmoDB | de | 10 | 454 | acted | free for research | ✅ used (boredom excluded) |
| MELD | en | 303 | 13 247 | TV dialogue (*Friends*) | GPL-3.0 | ✅ used (audio extracted from video) |
| **Emozionalmente** | **it** | **431** | 6 902 | crowdsourced, acted | CC BY 4.0, [Zenodo](https://zenodo.org/records/12616095) | ✅ used, added for Italian |
| IEMOCAP | en | 10 | — | dyadic, improvised | licence from USC SAIL | ⏳ loader ready |
| MSP-Podcast | en | 1000s | — | natural podcasts | licence from UT Dallas | ⏳ loader ready |
| SAVEE | en | 4 | — | acted | registration, U. Surrey | ⏳ loader ready |

IEMOCAP, MSP-Podcast and SAVEE cannot be downloaded without the owners' licence, and unofficial
mirrors were deliberately not used. To add one, request access, place the files in
`data/raw/<corpus>/` (the layouts are in `ser/corpora.py`) and re-run `python -m ser build-combined`.
The build is incremental.

### Unified emotion classes (7)

`neutral, happy, sad, angry, fearful, disgust, surprised`: the six basic emotions plus neutral, the
only classes shared by almost every corpus.

- **Mapped:** RAVDESS calm → neutral, TESS pleasant surprise → surprised, joy → happy,
  IEMOCAP excited → happy.
- **Excluded (no counterpart):** EmoDB boredom, IEMOCAP frustration/other, MSP-Podcast contempt/other.

### Standard input

Every sample, whatever its source, is converted to the following format (`ser/combined.py`):

- **WAV, PCM 16-bit, mono, 16 kHz**
- leading and trailing silence trimmed (30 dB below peak), then peak-normalised
- excluded if shorter than 0.5 s or longer than 30 s (segmentation errors)

### Output

`data/combined/` contains:

- `audio/<corpus>/<sample_id>.wav`
- `metadata.csv`, one row per sample:
  `sample_id, file, corpus, language, speaker_id, gender, emotion, label, original_label,
  elicitation, duration_s, split, source_path`
- `DATASHEET.md`, with tables per corpus, emotion and split
- `summary.json`

| | neutral | happy | sad | angry | fearful | disgust | surprised | total |
|---|---|---|---|---|---|---|---|---|
| all corpora | 9 063 | 5 132 | 3 897 | 4 525 | 3 268 | 3 252 | 3 148 | **32,285** (24.1 h) |

### Splits

Splits are **speaker-independent** wherever the corpus allows it (train 22 094 / dev 3 545 / test 6 646).

- **Official splits:** Emozionalmente and MELD.
- **RAVDESS:** actors 21–24 are the test set and 19–20 the dev set, as in all earlier experiments.
- **TESS:** the younger speaker is the test set.
- **CREMA-D and EmoDB:** speakers are assigned about 70/15/15, gender-balanced.
- **MELD:** the official split is by dialogue, so its main cast appears in every split. MELD test
  results are therefore *not* speaker-independent.

---

## 4. Models

| Model | Input | Trained on | File |
|---|---|---|---|
| **WavLM Base+ (frozen) + layer-weighted MLP head, noise-augmented**, the default | raw waveform | combined dataset | `models/wavlm_combined.pt` |
| WavLM head trained on clean audio only | raw waveform | combined dataset | `models/wavlm_combined_clean.pt` |
| CNN from scratch, 1.18 M parameters | log-mel 64×301 | combined dataset | `models/cnn_combined.pt` |
| CNN v2 (8 RAVDESS emotions, noise-augmented) | log-mel | RAVDESS | `models/cnn.pt` |
| RBF-SVM on 206 handcrafted features | features | RAVDESS | `models/classical.joblib` |

How the WavLM head works:

1. The 13 hidden layers of WavLM (the CNN front-end plus 12 transformer layers) are averaged over
   time.
2. They are combined with **learned softmax layer weights** (Figure 14).
3. The result goes through an MLP with 7 outputs.
4. During training, samples are drawn **balanced across corpora**, so MELD's 13 k clips don't dominate.
5. With noise augmentation, 50 % of the train and dev clips get an extra noisy copy (white or pink
   noise, random SNR 5–35 dB).

The CNN is explained in detail in [`docs/CNN_explained.md`](docs/CNN_explained.md) and
[`docs/cnn_math_walkthrough.html`](docs/cnn_math_walkthrough.html).

---

## 5. Detailed results

### 5.1 Combined dataset: per-corpus test UAR (unseen speakers)

| Corpus | WavLM, noise-aug (default) | WavLM, clean head | CNN from scratch |
|---|---|---|---|
| EmoDB (German, acted) | 1.000 | 0.987 | 0.828 |
| TESS (English, acted, single words) | 0.926 | 0.920 | 0.659 |
| RAVDESS (English, acted) | 0.818 | 0.838 | 0.717 |
| **Emozionalmente (Italian, 431 speakers)** | 0.748 | 0.756 | 0.551 |
| CREMA-D (English, acted) | 0.744 | 0.740 | 0.548 |
| MELD (English, TV dialogue) | 0.293 | 0.303 | 0.202 |
| **mean over corpora** | **0.755** | 0.757 | 0.584 |
| pooled test set (6 646 clips) | 0.683 | 0.687 | 0.537 |

![Per-corpus and leave-one-corpus-out](reports/figures/fig13_multicorpus.png)

### 5.2 Generalisation to a corpus never seen in training (leave-one-corpus-out)

| Held-out corpus | WavLM noise-aug | WavLM clean |
|---|---|---|
| EmoDB (German, acted) | 0.853 | 0.760 |
| TESS (English, acted, single words) | 0.660 | 0.682 |
| RAVDESS (English, acted) | 0.631 | 0.625 |
| **Emozionalmente (Italian, 431 speakers)** | 0.453 | 0.445 |
| CREMA-D (English, acted) | 0.407 | 0.406 |
| MELD (English, TV dialogue) | 0.197 | 0.195 |

### 5.3 Robustness to background noise

UAR on the same noisy test clips (white noise at a fixed SNR):

| Test speakers | Model | clean | 30 dB | 20 dB | 10 dB |
|---|---|---|---|---|---|
| RAVDESS (English) | WavLM, clean head | 0.838 | 0.762 | 0.640 | 0.521 |
| RAVDESS (English) | **WavLM, noise-aug (default)** | 0.818 | 0.818 | 0.796 | 0.786 |
| RAVDESS (English) | CNN from scratch | 0.717 | 0.725 | 0.714 | 0.635 |
| Emozionalmente (Italian) | WavLM, clean head | 0.756 | 0.691 | 0.598 | 0.454 |
| Emozionalmente (Italian) | **WavLM, noise-aug (default)** | 0.748 | 0.726 | 0.704 | 0.625 |
| Emozionalmente (Italian) | CNN from scratch | 0.551 | 0.542 | 0.532 | 0.458 |

![Noise robustness, combined models](reports/figures/fig15_noise_combined.png)

### 5.4 RAVDESS, 6-fold leave-4-speakers-out cross-validation (8 emotions)

| Model | UAR mean ± std (sample std over folds) | per-fold UAR |
|---|---|---|
| **WavLM Base+ + head** | **0.785 ± 0.052** | 0.83 0.87 0.74 0.75 0.75 0.77 |
| wav2vec 2.0 Base + head | 0.764 ± 0.069 | 0.81 0.86 0.70 0.68 0.76 0.77 |
| CNN from scratch (v2) | 0.640 ± 0.077 | 0.72 0.71 0.53 0.57 0.65 0.66 |
| SVM, handcrafted features | 0.521 ± 0.057 | 0.59 0.58 0.45 0.47 0.52 0.52 |

The fold-to-fold spread (std 0.05–0.08) shows that a single 4-speaker test split can be misleading by
several points.

![k-fold](reports/figures/fig12_kfold.png)

### 5.5 First experiments (RAVDESS only, single split)

| Model | UAR clean | UAR at 10 dB SNR |
|---|---|---|
| SVM on handcrafted features | 0.520 | 0.125 (collapses to "fearful") |
| CNN v1 (no noise augmentation) | 0.719 | 0.289 |
| CNN v2 (noise augmentation) | 0.629 | 0.621 |

These experiments showed that clean-audio accuracy overstates real-world performance. CNN v1
learned that silence is a perfect −80 dB floor, and faint hiss broke it. Noise augmentation fixed
this, and the same lesson was then applied to the WavLM head (§5.3).

---

## 6. The application

### 6.1 Live recognition (microphone → emotion of this instant)

The **Live** section of the web UI (first tab) listens to the microphone and shows the emotion **while the person
is speaking**:

- the browser captures the microphone (no echo cancellation / noise suppression / auto-gain, to keep the prosody)
  and streams 16-bit PCM in 100 ms chunks over a WebSocket to a local model server (`ser/streaming.py`,
  bound to 127.0.0.1: the audio never leaves the computer);
- every **0.25 s** the server classifies **the sentence being spoken, from its first word up to now** (at most the
  last 4 s), so each output describes the current instant (processing takes ~40–150 ms with WavLM on an Apple M3);
- a voice-activity detector with an adaptive noise floor finds where sentences start and end: a pause of 0.4 s
  or more starts a new sentence, and pauses are shown as *silence* instead of forcing an emotion onto background
  noise. The first emotion of a sentence appears after 0.8 s of it (before that: "hearing a new sentence…");
- if the model is slower than the stream, it skips to the latest audio, so the output never falls behind.

**Why per sentence.** The model was trained on whole sentences. A fixed sliding window mixes the end of the
previous sentence (and the pause) into the current one, and smoothing carries the previous emotion over.
`scripts/eval_live.py` measures this: held-out test sentences (speakers never seen in training) are played back
to back as a quiet 44.1 kHz microphone stream with faint room noise, and every live output is scored against the
sentence being spoken at that moment (UAR, mean over RAVDESS, CREMA-D, TESS, Emozionalmente, MELD; 8 sentences
per emotion and corpus):

| Live configuration | every live output | per sentence (averaged) |
|---|---|---|
| reference: offline, one prediction per whole sentence | — | 0.70 |
| fixed 2 s window + smoothing 0.4 (first version) | 0.50 | 0.55 |
| fixed 3 s window + smoothing 0.4 | 0.34 | 0.36 |
| **current sentence, no smoothing (default)** | **0.64** | **0.67** |
| current sentence + smoothing 0.4 | 0.62 | 0.64 |

Results: `reports/live/eval_live.json` (the 3 s row comes from `python scripts/eval_live.py --variants all`). The remaining gap to offline comes mostly from the first second of each
sentence, when little of it has been heard. Spontaneous speech stays hard either way (MELD ≈ 0.30 live and offline).

On screen: the current emotion with its confidence, the probability of every emotion, a scrolling 30 s timeline,
and, at the end, a session summary with the share of each emotion, plus downloads of the event timeline (CSV)
and the recording (WAV). Under *Live settings*: what the model hears (the current sentence, or a fixed 2–3 s
window), the update rate (0.1–1 s) and optional smoothing.

**Compact widget.** The same live recognition is also available as a single bar: the incoming microphone signal
scrolls by (each slice coloured with the emotion heard at that moment, light grey while it is still being
classified) and next to it the emotion of this instant is written live, with its confidence and a thin strip of
all probabilities. Open it with **Open widget** in the Live tab (a small pop-up window), at
`http://localhost:8501/?view=widget` (`&model=cnn_combined`, `&autostart=1` are optional), or with the
**Speech Emotion Widget** desktop app (below). Live tab and widget share one engine, `app/live_client.js`.

The same recogniser works without a browser: `python -m ser stream FILE [--realtime] [-o events.csv]` plays a
recording through it chunk by chunk, as if it came from a microphone.

### 6.2 Dataset in → dataset out

**Input** can be any of the following:

- a **folder** of recordings (wav, flac, ogg, mp3, m4a; searched recursively);
- a **CSV / Excel table** with one row per recording and a column holding the audio path. The
  column is auto-detected, or set with `--path-column`. Relative paths are resolved against the
  table's folder. **All other columns (patient ID, visit, date …) are carried through** to the output;
- a single audio file.

**Output** is `.csv`, `.xlsx` or `.json`, chosen by the file extension. It contains the input rows
plus the following columns:

| Column | Meaning |
|---|---|
| `predicted_emotion`, `confidence` | most likely emotion and its probability |
| `prob_<emotion>` | full probability distribution (7 emotions for the combined models) |
| `negative_affect` | p(sad) + p(fearful) + p(angry) + p(disgust) |
| `duration_s`, `n_segments` | length of the recording and number of analysed windows |
| `status`, `error` | unreadable or corrupt files are flagged instead of stopping the batch |

**Long, free speech** is cut into 3 s windows with a 1.5 s hop. Silent windows are skipped, and the
probabilities are averaged per recording. `--segments timeline.csv` writes the per-window **emotion
timeline**, which includes every input column and `input_row`.

**Scoring** works as follows. `--label-column <col>` compares the predictions with the true labels
and writes `<output>.metrics.json` (accuracy, UAR, macro-F1, confusion matrix). Synonyms such as
`calm` → neutral or `joy` → happy are normalised automatically.

**Choosing a model:** `--model wavlm | cnn_combined | cnn | ensemble | classical`. The default is
`wavlm`.

### Web UI and desktop app

- `python -m ser ui` starts the Streamlit interface at `http://localhost:8501`. From it you can:
  - recognise emotions live from the microphone (*Live*, §6.1; the browser asks for microphone access once);
  - upload recordings or point it at a dataset on disk;
  - choose a model;
  - view the emotion distribution and per-recording timelines;
  - download the results as CSV or Excel;
  - inspect model performance.
- `zsh scripts/install_desktop_app.sh` creates two apps on the Desktop:
  - **`Speech Emotion Widget.app`** opens only the live widget in a small Chrome app window (no tabs or address
    bar) and starts listening at once. It uses its own Chrome profile, so the microphone permission is asked only
    the first time. Without Chrome it opens the widget in the default browser. Quitting it closes the widget window.
  - **`Speech Emotion Recognition.app`**, the full web app, described below. The two apps share one server:
    whichever starts it stops it when quit.
  - Double-click it: it starts the server, which listens on this computer only (127.0.0.1), and
    opens the UI in the browser.
  - **Quit the app** (Cmd-Q or Dock → Quit) to stop the server.
  - If the project folder moves, the app asks you to locate it.
  - Log: `~/Library/Logs/SpeechEmotionRecognition.log`.

---

## 7. Project structure

```
ser/
  config.py audio.py features.py      paths, audio I/O + standardisation, handcrafted / log-mel features
  data.py corpora.py combined.py      RAVDESS · loaders for 9 corpora · build of the combined dataset
  models/ pretrained.py               SVM/MLP, CNN · WavLM / wav2vec 2.0 encoders + layer-weighted head
  train.py kfold.py multicorpus.py    RAVDESS training · 6-fold CV · combined-dataset experiments
  evaluate.py predict.py app.py       metrics · model registry + inference · dataset-in/dataset-out
  streaming.py                        live recogniser (sliding window + VAD) and its local WebSocket server
  __main__.py                         CLI: download, train, predict, stream, kfold, build-combined, multicorpus, ui
app/                streamlit_app.py (web UI) · live_component.html (Live tab) · live_widget.html (compact widget) ·
                    live_client.js (shared microphone → model client) · desktop_launcher.applescript (both desktop apps)
scripts/            download_corpora.py · install_desktop_app.sh · make_figures.py · make_app_icon.py ·
                    make_demo_dataset.py · extract_embeddings.py
models/             trained models (see §4)
reports/            kfold/ · multicorpus/ (JSON results) · figures/ · training logs
data/               raw/ (original corpora) · combined/ (standardised dataset) · cache/ (embeddings, safe to delete)
docs/               CNN guide + math walkthrough
examples/           demo dataset (held-out speakers, a noisy monologue, a corrupt file) and outputs
```

---

## 8. Limitations and next steps

- **Domain gap.** The corpora are mostly acted; patient recordings will be spontaneous Italian
  speech, possibly over the phone. The leave-one-corpus-out column is the realistic expectation.
  Collect a small labelled patient set, measure it with `--label-column`, and fine-tune the head on it.
- **Licensed corpora.** IEMOCAP and especially MSP-Podcast (natural speech) would help most with the
  gap. Their loaders are ready.
- **MELD** is not speaker-independent, and its labels partly rely on video and text.
- **Realistic noise.** Augmentation and testing use white and pink noise. Real noise such as babble,
  music, reverberation and phone codecs (e.g. MUSAN, RIRs) should be added.
- **Fine-tuning the encoder.** The encoder is frozen. Fine-tuning its top layers, or using a larger or
  multilingual encoder (WavLM Large, XLS-R), usually adds a few points.
- **Label granularity.** For clinical use, valence/arousal regression or a reduced label set (e.g.
  neutral / positive / negative-low-arousal / negative-high-arousal) may be more reliable than 7
  acted categories.

## Data licences

| Corpus | Licence |
|---|---|
| RAVDESS | CC BY-NC-SA 4.0 (Livingstone & Russo, 2018) |
| CREMA-D | ODbL 1.0 (Cao et al., 2014) |
| TESS | CC BY-NC 4.0 (Dupuis & Pichora-Fuller) |
| EmoDB | free for research (Burkhardt et al., 2005) |
| MELD | GPL-3.0 (Poria et al., 2019) |
| Emozionalmente | CC BY 4.0 (Catania et al.) |

WavLM Base+ (Microsoft) and wav2vec 2.0 (Meta) are used under their respective licences.

## Previous version (course project)

The first version of this repository, developed for the *Numerical Analysis for Machine Learning*
course (MFCC features, ANN with first-order optimisers and an LSTM on TESS), is preserved in
[`legacy/`](legacy/) with its original code, figures and report.
