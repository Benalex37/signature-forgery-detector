# Signature Forgery Detector

Upload one or more **genuine reference** signatures and a **questioned** signature. The app says
**GENUINE** or **FORGED** and shows a confidence score, a short explanation, and pictures of where
the two signatures differ.

Skills shown:
- **Image processing** (OpenCV): cleaning phone photos and scans.
- **Classic machine learning**: a HOG + SVM baseline.
- **Deep learning**: a Siamese CNN in PyTorch.
- **Honest evaluation**: real signatures from people the models never saw.

> **Research demo only.** Do not use it for legal, banking or any other real decision (see [Limitations](#limitations)).

![The app: a demo forgery from an unseen writer is flagged as FORGED](docs/app_verdict.png)

## Results at a glance

All numbers come from real signatures of **people the models never saw during training**. They are for
the default model ("Combined", the average of the SVM and the CNN) at the threshold chosen on the validation writers.

| Test | Writers | Accuracy | ROC-AUC | EER |
|---|---|---|---|---|
| CEDAR test writers, 1 reference | 8 | 0.763 (95% CI 0.667–0.864) | 0.866 | 0.228 |
| CEDAR test writers, 3 references ¹ | 8 | 0.852 | 0.931 | 0.151 |
| CEDAR 5-fold cross-validation, 1 reference | all 55 | 0.763 ± 0.023 | 0.853 ± 0.031 | 0.240 ± 0.023 |
| BHSig-Bengali, a different dataset, 1 reference | 65 | 0.689 | 0.786 | 0.296 |

¹ From the multi-reference test (each of 384 questioned signatures compared with *k* references, see below).
In that same test, 1 reference gives 0.784.

In plain words:
- **One reference:** with one genuine reference the detector is right about **3 times out of 4**.
- **More references:** with 3–5 references it is right about **85%** of the time.
- **Main weakness, skilled forgeries:** with one reference it accepts about **30%** of forgeries; with five, about 22%.
- **Different data:** on another dataset (Bengali script, other scanner) it gets clearly worse.
- **The deep model is not better:** on CEDAR the Siamese CNN alone does **not** beat the simpler HOG + SVM
  (cross-validation accuracy 0.705 against 0.762). Averaging both matches the SVM with one reference and is the
  best with several references (details below).

## Data

### CEDAR: training and main test (real signatures)

CEDAR has 55 people (writers). Each wrote 24 genuine signatures, and other people made 24 skilled forgeries
of each writer's signature: 2,640 scanned images in total.

- **Where it comes from.** The official CEDAR page (cedar.buffalo.edu) serves an expired TLS certificate. So
  [`data/prepare_real_data.py`](data/prepare_real_data.py) downloads the same archive from a public Hugging Face copy
  ([SignatureDetectionGroups/signature-verification-data](https://huggingface.co/datasets/SignatureDetectionGroups/signature-verification-data)).
  - The SHA-256 checksum is pinned (`fb8e5c65…4dcf`), so a changed file is refused.
  - File names are checked against the official layout (55 writers × 24 genuine + 24 forged).
  - If you have the official archive, pass `--folder` instead.
- **Split by writer.** 39 writers for training, 8 for validation (thresholds, calibration, model choice) and 8 for
  the test. Nobody appears in two splits.
- **Licence.** CEDAR is free for research use. Its images, including the 6 demo images, are not stored in this
  repository: the script downloads them. Please cite
  Kalera, Srihari & Xu, *"Offline signature verification and identification using distance statistics"*,
  IJPRAI 18(7), 2004.

### ⚠️ A trap in CEDAR: the scanner gives the answer away

While checking the data I found that CEDAR's genuine signatures and its forgeries were **scanned differently**:

- **Genuine scans** have a grey background: brightness 235–244 (median 239) in a sample of 330 images.
- **Forgery scans** have a white background: 249–255 (median 254) in a sample of 330 images.
- The two ranges do not even overlap.

A tiny classifier looks at **one image on its own** (no reference at all) and only at its brightness. It still
separates genuine from forged with **100% accuracy** on unseen writers. So a model trained on raw CEDAR images can
score highly by learning *the scanner* instead of *the handwriting*. Treat very high scores on raw CEDAR images
with suspicion.

What this project does about it:
- **Preprocessing removes the clue.** It turns every image into clean black-and-white ink on an empty
  background before any model sees it.
- **The clue mostly disappears.** A one-image classifier trained on the preprocessed images (HOG features + amount
  of ink) only reaches **61% accuracy (ROC-AUC 0.66)**, where chance is 50%.
- **The rest cannot be fully separated.** Some leftover signal may be real (forgers write slowly and carefully)
  and some may be leftover scan differences.
- **Cross-dataset check.** That is why the models are also tested on a different dataset (below).

Re-run this check with `python -m src.shortcut_check` (writes `results/shortcut_check.md`).

### BHSig260-Bengali: cross-dataset test only

BHSig260 has signatures in Bengali script: different people, a different script, a different scanner. The
Hugging Face copy is **partial**:
- 65 of the 100 Bengali writers;
- 24 genuine and 30 forged signatures per writer (one writer has only 3 genuine);
- already binarised and shrunk to 128×128 pixels.

It is used **only for testing**; the models never train on it. Please cite Pal, Alaei, Pal & Blumenstein,
*"Performance of an off-line signature verification method based on texture features on a large Indic-script
signature dataset"*, DAS 2016.

### Synthetic data (old version)

The first version of this project used made-up signatures from
[`data/generate_synthetic.py`](data/generate_synthetic.py), because CEDAR could not be downloaded at first. Those old
results are kept in [`results/synthetic_v2/`](results/synthetic_v2/) for reference only. **Every number in this
README comes from real signatures.**

## How it works

```
 reference(s) ─┐   load (EXIF rotation, transparency, 16-bit, huge photos)
               ├─> grayscale > remove shadows > blur > Otsu threshold > invert
 questioned  ──┘   > remove ruled lines, scanner borders and specks > crop to ink
                   > resize + pad to 128x128 > scale to 0-1
                                    │
          ┌─────────────────────────┴──────────────────────────┐
          ▼                                                    ▼
  HOG features of each image                     shared CNN encoder -> 128-d embedding
  |HOG_ref - HOG_q|  -> RBF SVM                  |emb_ref - emb_q|  -> small FC head
  (Platt-calibrated)                             (Platt-calibrated)
          └──────────────► average = "Combined" ◄──────────────┘
                                    │
              several references: average over all references
                                    ▼
          GENUINE if probability >= threshold, else FORGED
          (threshold = equal-error-rate point on the validation writers)
```

- **Preprocessing** ([`src/preprocess.py`](src/preprocess.py)):
  - Handles real photos and scans: shadows, ruled paper, scanner borders, specks, white ink on a dark background,
    phone photos stored rotated (EXIF), transparent PNGs and very large images.
  - Blank or unreadable uploads get a friendly message instead of a crash.
  - An underline that is part of the signature is kept. Only straight lines running from one edge of the image to
    the other are removed.
- **SVM baseline** ([`src/baseline.py`](src/baseline.py)):
  - HOG: 16-pixel cells, 9 orientation bins, 1,764 numbers per image. It is written in NumPy, because OpenCV 5 no
    longer ships `HOGDescriptor`.
  - The absolute difference of the two HOG vectors goes to an RBF-kernel SVM.
  - `C` is chosen on the validation writers.
- **Siamese CNN** ([`src/model.py`](src/model.py), [`src/train.py`](src/train.py)):
  - Architecture: 4 conv blocks (Conv → BatchNorm → ReLU → MaxPool; 16/32/64/64 channels), 4×4 average pooling,
    dropout and a 128-d embedding, about 200k parameters.
  - Head: the absolute difference of the two embeddings goes to a small fully connected head, trained with
    binary cross-entropy.
  - Training: Adam with a cosine learning-rate schedule and light augmentation (rotation ±5°, scale ±8%,
    shift ±6 px).
  - Fresh random pairs every epoch; early stopping on validation ROC-AUC; the best model is saved to `models/best.pt`.
  - Training takes about 10 minutes on a laptop CPU. Random seeds are fixed.
- **Honest probabilities.** Both models are **Platt-calibrated** on the validation writers, so "70% genuine" should
  be right about 70% of the time. This is checked with the expected calibration error (ECE) and reliability plots.
- **Combined model.** It averages the two calibrated probabilities. The SVM and the CNN make partly different
  mistakes. With one reference the Combined model is as accurate as the SVM and ranks pairs slightly better; with
  several references it is clearly the best.
- **Borderline warning.** If the probability is within 0.10 of the threshold, the app says the verdict is
  uncertain. On the CEDAR test writers such verdicts were right only 55% of the time, against 81% for the rest.
- **Explanations.** The app shows:
  - an overlay of the two signatures;
  - a CNN difference map (an occlusion test: which parts of the questioned signature look least like the reference);
  - simple measurements: proportions, ink density, stroke thickness, slant and number of pen strokes;
  - a plain-English summary.

## Setup

```bash
cd signature-forgery-detector
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.15 (CPU), OpenCV 5.1, scikit-learn 1.9 and Streamlit 1.68 on Windows 11.

## How to run

```bash
# 1. Data: downloads and checks the real datasets
python data/prepare_real_data.py cedar            # ~250 MB -> data/raw/ (55 writers) + data/demo/
python data/prepare_real_data.py bhsig-bengali    # optional, ~5 MB -> data/bhsig_bengali/

# 2. Train (CPU is fine)
python -m src.baseline                            # HOG + SVM, ~3-4 min
python -m src.train                               # Siamese CNN, ~10 min (options: --epochs 20 --patience 5)

# 3. Evaluate on writers the models never saw
python -m src.evaluate                                                              # CEDAR test writers
python -m src.evaluate --data data/bhsig_bengali --all-writers --tag bhsig_bengali  # other dataset
python -m src.crossval                            # optional: 5-fold cross-validation by writer, ~50 min
python -m src.shortcut_check                      # optional: the CEDAR scanner check

# 4. App and tests
streamlit run app.py
python -m pytest
```

Both training scripts save their validation threshold, so the app works as soon as both have run. Results can
differ very slightly on another machine, because the number of CPU threads changes floating-point rounding.

## Deploy the app (Streamlit Community Cloud)

The trained models (`models/svm.joblib`, `models/best.pt`, `models/thresholds.json`) are committed, so the app can
run without training.

1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app**.
3. Pick the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings** choose **Python 3.11**, then click **Deploy**.

Notes:
- The demo images are real CEDAR signatures and are not stored in the repository, so a deployed app shows
  **Upload my own** only. Locally, `python data/prepare_real_data.py cedar` adds the demo mode.
- `requirements.txt` installs the CPU build of PyTorch and headless OpenCV, which keeps the install small.
- The free tier has about 1 GB of memory. If the app runs out of memory, host it on Hugging Face Spaces instead.

## Detailed results

Positive class = genuine. **FAR** = share of forgeries accepted, **FRR** = share of genuine signatures rejected,
**EER** = the point where both are equal, **ECE** = calibration error (0 = probabilities are perfectly honest).
Thresholds always come from the validation writers, never from the test data.

### CEDAR test writers (8 writers, 640 balanced pairs, 1 reference)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FAR | FRR | EER | ECE |
|---|---|---|---|---|---|---|---|---|---|
| Siamese CNN | 0.734 | 0.712 | 0.788 | 0.748 | 0.802 | 0.319 | 0.213 | 0.273 | 0.039 |
| SVM (HOG) | 0.763 | 0.728 | 0.838 | 0.779 | 0.865 | 0.313 | 0.163 | 0.231 | 0.063 |
| Combined | 0.763 | 0.735 | 0.822 | 0.776 | 0.866 | 0.297 | 0.178 | 0.228 | 0.063 |

95% confidence intervals (bootstrap: the 8 test writers resampled 1,000 times):

| Model | Accuracy | ROC-AUC | EER |
|---|---|---|---|
| Siamese CNN | 0.620–0.850 | 0.674–0.915 | 0.147–0.381 |
| SVM (HOG) | 0.678–0.852 | 0.761–0.949 | 0.131–0.308 |
| Combined | 0.667–0.864 | 0.748–0.952 | 0.128–0.331 |

With only 8 test writers these ranges are wide, so the cross-validation below is the more reliable estimate.
At the validation threshold the test writers' forgeries are accepted more often (FAR 0.30) than their genuine
signatures are rejected (FRR 0.18). If missing a forgery is worse for you, move the threshold slider up.

![ROC curves, CEDAR test writers](results/cedar_test_roc_curve.png)
![Calibration, CEDAR test writers](results/cedar_test_calibration.png)

### Several references (CEDAR test writers)

Each of the 384 questioned signatures (24 genuine + 24 forged per test writer) is compared with *k* genuine
references of the same writer, and the probabilities are averaged:

| Model | Accuracy k=1 / 3 / 5 | ROC-AUC k=1 / 3 / 5 | EER k=1 / 3 / 5 |
|---|---|---|---|
| Siamese CNN | 0.742 / 0.810 / 0.807 | 0.827 / 0.885 / 0.885 | 0.245 / 0.180 / 0.206 |
| SVM (HOG) | 0.773 / 0.815 / 0.820 | 0.863 / 0.918 / 0.929 | 0.247 / 0.180 / 0.175 |
| Combined | 0.784 / 0.852 / 0.852 | 0.878 / 0.931 / 0.933 | 0.211 / 0.151 / 0.156 |

More references help every model (+4 to +7 accuracy points from 1 to 3 references; 5 adds little more).
The Combined model is the best at every *k*; with 5 references its FAR is 0.22 and its FRR 0.08.

### 5-fold cross-validation by writer (all 55 CEDAR writers)

Every writer is in the test set exactly once. Both models are retrained from scratch for each fold (10 trainings,
about 47 minutes on a CPU). The table shows mean ± standard deviation over the 5 folds
([`results/crossval_summary.md`](results/crossval_summary.md); per-fold numbers in `results/crossval_folds.csv`):

| Model | Accuracy | F1 | ROC-AUC | FAR | FRR | EER | ECE |
|---|---|---|---|---|---|---|---|
| Siamese CNN | 0.705 ± 0.031 | 0.703 ± 0.035 | 0.766 ± 0.043 | 0.290 ± 0.046 | 0.300 ± 0.057 | 0.298 ± 0.028 | 0.058 ± 0.012 |
| SVM (HOG) | 0.762 ± 0.028 | 0.759 ± 0.035 | 0.842 ± 0.021 | 0.228 ± 0.035 | 0.248 ± 0.062 | 0.240 ± 0.024 | 0.045 ± 0.010 |
| Combined | 0.763 ± 0.023 | 0.762 ± 0.028 | 0.853 ± 0.031 | 0.236 ± 0.035 | 0.237 ± 0.054 | 0.240 ± 0.023 | 0.062 ± 0.015 |

This agrees with the single test split (Combined accuracy 0.763 in both). Over all 55 writers:
- **CNN vs SVM:** the CNN alone is clearly behind the SVM (ROC-AUC 0.77 against 0.84).
- **Combined vs SVM:** the Combined model has the same accuracy as the SVM. It ranks pairs a little better (higher
  ROC-AUC in 4 of 5 folds).
- **Calibration:** the probabilities stay honest on unseen CEDAR writers (ECE 0.05–0.06).

### Cross-dataset: BHSig-Bengali (65 writers, 5,126 pairs, never used for training)

| Model | Accuracy | ROC-AUC | FAR | FRR | EER | ECE |
|---|---|---|---|---|---|---|
| Siamese CNN | 0.697 | 0.745 | 0.361 | 0.245 | 0.313 | 0.063 |
| SVM (HOG) | 0.529 | 0.719 | 0.908 | 0.035 | 0.345 | 0.202 |
| Combined | 0.689 | 0.786 | 0.532 | 0.090 | 0.296 | 0.115 |

With 5 references: CNN accuracy 0.748 (AUC 0.797), Combined accuracy 0.677 (AUC 0.842).

What this shows:
- **Everything gets worse on new data.** The models still rank pairs better than chance (AUC 0.72–0.79).
- **The SVM's scores shift.** Its CEDAR threshold no longer fits: it accepts **91% of the forgeries**, and its
  probabilities stop being honest (ECE 0.20).
- **The CNN transfers best.** On this dataset it is the most accurate model and stays reasonably calibrated.
- **New data needs new thresholds.** A new kind of data (another script, scanner or population) needs its own
  validation signatures to re-tune the threshold.

### Preprocessing robustness (before vs after)

30 real CEDAR signatures were damaged in typical ways. The score is the overlap between the model input made from
the damaged image and the one made from the clean scan (1.000 = identical). Full table:
[`results/robustness_before_after.md`](results/robustness_before_after.md).

| Damage | First version | Now |
|---|---|---|
| Shadow across the page | 0.282 | 0.981 |
| Ruled lines | 0.357 | 0.946 |
| Ruled lines tilted 1° | 0.334 | 0.927 |
| Specks / dust | 0.638 | 0.980 |
| Huge photo (4× size) | 0.722 | 0.999 |
| Phone photo stored rotated (EXIF) | 0.099 | 1.000 |
| JPEG quality 20, blue ink on yellow paper, white ink on black | 1.000 | 0.999–1.000 |
| Blank paper (no signature) | accepted (wrong) | rejected with a message |

### What was tried to make the CNN better

All variants were compared on the **validation** writers only (ROC-AUC, higher is better; same split, CPU).

| Variant | Validation ROC-AUC | Result |
|---|---|---|
| First CEDAR CNN (8×8 pooling, light augmentation) | 0.809 | starting point |
| + strong augmentation (shear, separate x/y scaling, gamma) | 0.778 | worse (peaked at epoch 5 of 10) |
| + strong augmentation + forgeries from *other* writers as extra negatives | 0.741 | worse (peaked at epoch 6 of 10) |
| Light augmentation + other-writer negatives | 0.829 | better, but 16 min to train |
| ImageNet-pretrained ResNet-18 encoder | 0.705 after 5 epochs | stopped: about 3× slower per batch and learning more slowly |
| **Smaller head: 4×4 pooling, about 200k parameters** | **0.828** | **chosen: as good, 10 instead of 16 min** |
| (SVM baseline, for comparison) | 0.875 | |

The final training run with the chosen settings reached a validation ROC-AUC of 0.831.

The CNN still trails the SVM on CEDAR. With only 39 training writers, hand-made HOG features are hard to beat for a
small CNN trained from scratch. On the other dataset the CNN generalises better than the SVM, and the two together
give the best ranking.

## Screenshots

Correct verdict on a demo forgery from an unseen writer (top of page), then the explanation:

![Where do they differ: overlay, CNN difference map and measurements](docs/app_explanation.png)

Every preprocessing step for both images. Note how step 3 removes CEDAR's grey scanner background:

![Preprocessing steps](docs/app_preprocessing.png)

An honest mistake: with three genuine references, this skilled forgery of a test writer is still accepted by all
three models.

![A skilled forgery wrongly accepted](docs/app_mistake_false_accept.png)

A file that is not an image gets a friendly message instead of a crash:

![Friendly message for a bad upload](docs/app_bad_upload.png)

## Project structure

```
app.py                     Streamlit app
src/preprocess.py          image cleaning (OpenCV) + intermediate steps for the app
src/pairs.py               balanced pairs, split by writer, k-fold by writer
src/baseline.py            HOG + SVM baseline (+ calibration)
src/model.py               Siamese CNN
src/train.py               CNN training (early stopping, calibration)
src/combined.py            Combined model (average of SVM and CNN)
src/metrics.py             accuracy, F1, ROC-AUC, FAR, FRR, EER, ECE, thresholds
src/evaluate.py            test report, confidence intervals, borderline check, plots
src/crossval.py            5-fold cross-validation by writer
src/shortcut_check.py      the CEDAR scanner check
src/predict.py             inference + explanations used by the app
data/prepare_real_data.py  download + convert CEDAR / BHSig (checksum-pinned)
data/generate_synthetic.py old synthetic data generator
data/demo/                 6 CEDAR images from two TEST writers for the app's demo mode (made by step 1)
models/                    trained models + validation thresholds (committed so the app can be deployed)
results/                   metrics, tables and plots from the commands above
docs/                      screenshots
tests/                     pytest suite
```

## Tests

`python -m pytest` runs 27 tests:
- **Preprocessing:** output shape and range; blank and non-image files are rejected.
- **Robustness:** shadows, ruled and tilted lines, specks, low-quality JPEG, white ink on black, huge photos,
  rotated phone photos and transparent PNGs must all give the same model input as the clean image. A real
  underline must be kept.
- **Splits and pairs:** no writer leaks between train, validation and test; cross-validation tests every writer
  once; pairs are balanced.
- **Model:** forward-pass shape, save/load and calibration.
- **App logic:** the borderline rule and an end-to-end prediction with several references.
- **App:** the whole Streamlit app runs in demo mode (Streamlit's `AppTest`), and moving the threshold next to the
  score shows the borderline warning.
- The last three need trained models and are skipped until you have run the training.

The app was also tested in a real browser (driven with Playwright). Checks: the demo mode, uploading three
references, a non-image file, a blank page, the threshold slider, the borderline warning and switching models.
There were no console errors.

## Limitations

- **Skilled forgeries get through.** At the default threshold about 30% of forgeries are accepted with one
  reference, and about 22% with five. A forger who practised the signature can fool it.
- **Small data.** CEDAR has only 55 writers. The 8-writer test set gives wide confidence intervals, and a CNN
  trained from scratch has too little data to beat HOG + SVM.
- **CEDAR's scanner difference.** Preprocessing removes most of it (100% → 61% for a one-image classifier), but
  maybe not all. Some of the CEDAR scores may still come from capture differences.
- **New kinds of data.** On BHSig-Bengali accuracy drops to about 70%, and the SVM's threshold and probabilities
  no longer fit. Using it on new data needs new validation data to re-tune the thresholds.
- **Images only.** A scanned or photographed signature has no pen speed, pressure or stroke order, which are the
  strongest clues against skilled forgers. This cannot be fixed with images; it needs a signature tablet
  ("online" verification).
- **Preprocessing edge cases.**
  - Stamps, printed text or other handwriting near the signature are not removed.
  - In a very tightly cropped image, an underline that runs from edge to edge would be removed.
  - Very faint pencil may be rejected as blank.
- **Not for real decisions** (legal, banking, identity). It is a learning and portfolio project.

## Future work

- Train on several datasets (GPDS, MCYT-75, the full BHSig260) so the models generalise across scripts and scanners.
- Per-writer thresholds, or adapting to a writer from their references (few-shot learning).
- Contrastive or triplet loss and a pretrained backbone, trained on a GPU at a higher resolution.
- Score normalisation per dataset, to fix the threshold shift seen on BHSig.
- Automatic signature detection in a photo of a whole document, plus stamp and text removal.
