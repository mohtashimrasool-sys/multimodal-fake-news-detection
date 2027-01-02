# Multimodal Fake News Detection

Classify a headline and its photograph together, inspect the six category scores, and see which words and image regions influenced the prediction. The application runs locally using **PyTorch**, **FastAPI** and **SQLite**, with a browser interface built in HTML, CSS and JavaScript.

**85.56% accuracy** on 900 Fakeddit posts · **85.53% macro F1** · **83.89% accuracy** on a separate balanced test

[Download model weights (766 MB)](https://github.com/mohtashimrasool-sys/multimodal-fake-news-detection/releases/download/v1.0.0/fnd-weights-v1.0.0.zip) · [Live checks](#search-published-sources) · [Features](#features) · [Architecture](#architecture) · [Model performance](#model-performance) · [Installation](#installation) · [Screenshots](#screenshots) · [Evaluation](#evaluation-and-training)

## Latest evaluation and system audit

The calibrated model matched **9 of 12 reference labels (75%)** on two new headline and image pairs per category. We fixed the inputs and labels before prediction and kept all three errors. The [per-case results](docs/fresh_audit.csv) include confidence and warning status. The demonstration images and headlines remain outside this repository.

| Reference class | Correct | Error |
|---|---:|---|
| True | 2/2 | None |
| Satire/Parody | 2/2 | None |
| Misleading Content | 2/2 | None |
| Imposter Content | 1/2 | Case 08 predicted Misleading Content at 43.33% |
| False Connection | 1/2 | Case 10 predicted Manipulated Content at 94.97% |
| Manipulated Content | 1/2 | Case 12 predicted False Connection at 35.04% |

Four scores fell below 65%, including two errors. The model got seven of the eight higher-confidence predictions right. Case 10 shows why checking the date and original context still matters, even at high confidence.

We checked 10,754 local records, 11,953 image hashes and 12,920 cached feature rows for overlap. Candidates with image similarity above 0.94 or text similarity above 0.96 were excluded. The checks cannot establish what the pretrained encoders saw. The publishers were familiar to the model. We derived the labels from NASA, The Beaverton, Factly and Soch Fact Check without independent six-class review. One prediction changes this sample's score by 8.33 percentage points. The 85% goal on independent real-world news remains open.

### System checks and fixes

- All 19 unit tests passed. The isolated API recorded all 12 predictions in history and analytics. Smoke tests exercised authentication, account isolation, invalid uploads, explanations, warnings and deletion.
- History now reads the image format from the stored file. A regression test confirmed that PNG data uploaded with a JPG filename returns `image/png`.
- Browser checks covered prediction, source comparison, a 375-pixel review panel and warnings. The corrected outage test simulates both a publisher timeout and an empty local lookup. One live query returned eight related links with no reported outages. We did not grade their relevance.
- The verified package replayed 16 held-out cases. The **85.56%** benchmark comes from the earlier full 900-post replay. This audit changed no model weights. It did not cover a laptop reboot, load testing or a comprehensive security assessment.

From the repository root, run the following with the project environment active. The optional browser test requires Playwright and Chrome and can query public publishers.

```sh
python -m unittest discover -s backend -p "test_*.py"
python backend/smoke_test.py
python training/check_browser.py
```

## Calibrated news classifier

The repository includes [calibrated_news.pt](backend/models/clip_ensemble/calibrated_news.pt). Check `/health` for `calibrated_news=true`. Set FND_CALIBRATED_NEWS=0 before startup to use the previous classifier. The original model files are unchanged. Older evaluation sections below describe the earlier models.

A domain score controls interpolation with three linear classifiers trained on 1,032 frozen CLIP text and image feature pairs. Training used dropout, mixup, label smoothing, grouped five-fold validation, early stopping and temperature scaling. We used 102 earlier examples for tuning and excluded them from external totals.

| Evaluation | Earlier | Updated |
|---|---:|---:|
| Fakeddit replay | 770/900 | 770/900 |
| Balanced | 302/360 | 302/360 |
| New publisher examples | 48/77 | 55/77 |
| External including those 77 and earlier tests | 186/303 | 211/303 |
| Manual kit | 44/60 | 42/60 |
| Binary NewsCLIPpings | 533/1000 | 531/1000 |

The 77 new pairs came from Soch Fact Check, Factly, The Beaverton and NASA. Six-way labels were derived from publisher evidence and captions without independent six-way review. Familiar publishers, image selection and small samples limit generalization. The 85% real-world goal remains open.

On these 77 pairs, mistakes at confidence of at least 65% fell from 14 of 54 to 11 of 50. Warnings increased from 23 to 27. Ten-bin expected calibration error fell from 13.33 to 8.74 percentage points. On the updated 900 replay, 169 warnings included 79 errors.

On 625 shared examples, training accuracy fell from 98.24% to 94.56% and grouped validation fell from 84.00% to 80.64%. The gap narrowed only slightly. Overfitting remains a concern and stronger regularization may have reduced learning on some classes.

In the audit CSVs current means earlier and candidate means updated. The new split is the 77 examples, previous is tuning, fresh is the older 76, documents is 66, kit is 60 and additional is 24. Training scripts require the local training caches, original images and routing helpers. Run historical comparisons with FND_CALIBRATED_NEWS=0.

## Category mapping

The original Fakeddit classifier reports dataset IDs. The application converts its scores to the API order before combining them with news classifiers. Existing history keeps the labels shown at prediction time. Reanalyze earlier items to get the corrected categories.

| Fakeddit ID | Category | API ID |
|---|---|---|
| 0 | True | 0 |
| 1 | Satire/Parody | 1 |
| 2 | False Connection | 4 |
| 3 | Imposter Content | 3 |
| 4 | Manipulated Content | 5 |
| 5 | Misleading Content | 2 |

The numeric Fakeddit benchmark remains 770/900 with consistent label conversion. On 120 supplemental posts, category-name agreement rose from 55 to 96. On 258 previously reviewed external cases the score increased from 174 to 179. These are development results. Earlier external scores below describe the versions tested at the time.

## Search published sources

After analysis, review the suggested headline, remove private details and click **Search sources**. **All sources** combines the following results, or you can select one publisher.

- Live reviews from [Soch Fact Check](https://www.sochfactcheck.com/), [Factly](https://factly.in/), [FactCheck.org](https://www.factcheck.org/) and [Science Feedback](https://science.feedback.org/).
- A local index of article URLs from Soch Fact Check, Factly, [NASA](https://www.nasa.gov/), [NASA Science](https://science.nasa.gov/) and [The Beaverton](https://www.thebeaverton.com/). NASA is a primary source. The Beaverton publishes satire. Indexed titles are inferred from URLs. Open the original article to check its meaning.
- [NASA Images](https://images.nasa.gov/) metadata for space-related searches when NASA or all sources are selected.

The authenticated `POST /fact-check` endpoint selects up to four public keywords using word frequency and capitalization. Only those terms go to live sources on search. The image and optional URL stay local. No API key is required. The local index uses word stems, spelling variants, phrase matches and numbers. Results are deduplicated by URL and ranked together, with up to eight links shown. An outage can reduce coverage. Rebuild the URL snapshot with `python training/build_source_index.py` when online.

Compare the date, location, subject and image yourself. Finding the source of a claim does not establish whether the claim is true. Missing results leave it unverified. Coverage varies by country and language. No automatic translation is performed.

### Source retrieval evaluation

The search gets only the headline or claim. The reference URL is used for scoring after retrieval. Rank 0 means the expected article was absent. The original and updated searches return at most eight results for all sources combined.

| Input | First result | First three | First eight |
|---|---:|---:|---:|
| Original search on 60 unedited kit headlines | 20/60 | 20/60 | 20/60 |
| [Updated search, same 60](docs/search_results.csv) | 46/60 | 51/60 | 53/60 |
| [Additional Factly pairs](docs/additional_news_checks.csv) | 17/24 | 19/24 | 19/24 |
| [Recent Soch claims](docs/pakistan_search.csv) | 17/20 | 19/20 | 19/20 |

The 60-case result is 88.33% with URL normalization, including one Beaverton www alias. Literal URL matches were 52/60 (86.67%). The original search had partial outages on 27 queries and the updated search on 36. The local index contains 158,836 public article URLs. The kit guided development, and its sources include satire and primary materials. Soch queries used up to 180 characters of the publisher's own claim text. The Soch index was added after observing live outages. These are retrieval checks on known sources. They do not measure automated truth verification or general performance on new publishers.

Run `python training/evaluate_search.py` to repeat the live kit search. Save the existing results first because the script replaces the CSV. The original baseline requires the local pre-change run log. Availability and rankings can change.

### Classification checked separately

Before calibration, the six-class model reproduced all 900 prior predictions (770 correct, 85.56%). It matched 44/60 [kit labels](docs/kit_classification.csv) and 14/24 additional Factly labels. Both sets were used previously. For [four recent Soch examples](docs/pakistan_image_checks.csv), the input was the claim plus the first embedded article image. One prediction matched the provisional category. These four examples cover only impersonation and manipulation. The article image may include reporting context, and the six-class labels have no independent review. No universal live-news accuracy is established.

Paste the original web address into the source field to compare it in your browser with the first 100 unique HTTP(S) links extracted from each review. Fragments are ignored. A citation may dispute the source. The app does not authenticate arbitrary sites or images. Search results are temporary and never change class scores or saved predictions.

**Low confidence** appears when the top reported probability is below 65%. On 750 validation posts this was the first five-point cutoff from 40% that left at least 90% accuracy among unflagged posts (542/594). On the separate 900-post test, 169 predictions triggered the warning, including 79 of 130 errors on the calibrated replay. The other 51 errors scored at least 65%. These results describe Fakeddit and do not guarantee reliability on new publishers. Use `training/check_confidence.py` with the original training caches to reproduce the check.

### Warning and search tests

| Fakeddit test group | Posts | Correct | Errors |
|---|---:|---:|---:|
| Below 65%, warning shown | 169 | 90 | 79 |
| At least 65%, no warning | 731 | 680 | 51 |
| All predictions | 900 | 770 | 130 |

Warnings caught **60.77% of errors** (79/130). They also flagged 90 correct predictions. The warning and online checks leave the model outputs unchanged.

The browser test covered a live Factly result, matching and nonmatching source URLs, a simulated timeout, the warning display and a 375-pixel viewport. The API tests cover login requirements, invalid searches and offline behavior. Run `python backend/test_factcheck.py` for isolated search tests and `python backend/smoke_test.py` for the local application checks with installed weights.

Pages 1–2 of each [beginner](docs/guides/Understand_Your_Project.pdf), [technical](docs/guides/Project_Code_and_Technical_Viva.pdf) and [viva](docs/guides/Viva_Guide.pdf) guide cover the latest sample, fixes and confidence warnings.

## Live input checks and readiness

The local app supports a supervised demonstration. **The 85% target on unseen real-world news remains unverified.** This is a classifier for submitted text and images. It does not monitor live events or authenticate a story.

We sent [12 additional examples](docs/input_checks.csv) to the authenticated prediction API on CPU, with two examples per category. All 12 returned six probabilities, saved to isolated history and appeared in analytics. Six matched the provisional reference labels. The measured request times ranged from 0.20 to 0.42 seconds on this laptop after startup, without explanations. This small sample uses familiar publishers, including screenshots of fact-checked claims. It has no independent label review.

| App category | Balanced Fakeddit | Earlier external cases | Additional API cases |
|---|---:|---:|---:|
| True | 48/60 | 35/43 | 2/2 |
| Satire/Parody | 53/60 | 26/43 | 1/2 |
| Misleading Content | 58/60 | 24/43 | 0/2 |
| Imposter Content | 49/60 | 34/43 | 2/2 |
| False Connection | 45/60 | 33/43 | 1/2 |
| Manipulated Content | 49/60 | 27/43 | 0/2 |

The 258 external items are reused development data. Their corrected score was 69.38%. The 120 supplemental posts reached 80% after the label correction and use community-derived labels. For independent evaluation, reserve new publishers and events, review labels before inference and report per-class results.

## Optional regularized classifier

The default classifier stays active unless you set `FND_NEWS_REVISION=regularized` before startup. The local complete package contains the additional `backend/models/clip_ensemble/regularized.pt` weights. Clear the variable and restart to return to the default.

The experimental classifier trained on 913 pairs. It scored 53/78 on fresh examples compared with 52/78 for the default. Earlier external tests changed from 34 to 35 correct on 48 pairs and 206 to 209 on 306 pairs. These small gains do not establish 85% accuracy on unfamiliar claims. Both configurations kept 770/900 on the Fakeddit benchmark.

## Earlier news model

This repository includes an optional news classifier trained on 625 external pairs across all six classes. Two detectors must agree before it blends three kernel classifiers (90%) with the previous prediction (10%). It uses CLIP features, image texture and auxiliary scores. Keep the repository’s two adapter files when extracting the v1.0.0 base weights. Check the health response for `news_revision`. Set `FND_NEWS_REVISION=0` before startup to disable the update.

On 48 previously unused pairs the previous app scored 28/48, experimental Candidate 1 scored 38/48 and this revision scored 38/48 (79.17%). The 85% target remains open. The sources overlap with training publishers, and some labels were inferred from article context. This is a small development evaluation. The 85.56% figure applies to Fakeddit only.


### Experimental OCR and retrieval

The deployed model is unchanged by this experiment. The 85% target on independently labelled, unseen image pairs remains open.

| Evaluation | Current app | Research candidate |
|---|---:|---:|
| Fakeddit, cached features | 770/900 | 770/900 |
| Balanced benchmark, cached features | 302/360 | 302/360 |
| Previously reviewed external pairs | 37/66 (56.06%) | 38/66 (57.58%) |

The experiment used 685 external training pairs. We processed 943 images with English, Hindi, Telugu and Urdu OCR. We combined CLIP, compression residuals, OCR and claim retrieval features. No query on the 66 development pairs reached the 0.55 similarity threshold. The one additional correct prediction cannot be attributed to a verified fact check.

The separate [LIAR-PLUS](https://github.com/Tariq60/LIAR-PLUS) text task uses six truthfulness ratings that differ from the app categories. After normalized duplicate removal, 10,247 training claims yielded 333/1,276 correct validation ratings and 332/1,278 correct test ratings (25.98%). Only 26 test queries reached the threshold. The index contains training claims only. No automatic translation is provided.

To run the optional research tools, install `scikit-learn` and `tesserocr` in a separate Python environment with Pillow. Place LIAR-PLUS files from `dataset/jsonl` under `training/data/retrieval/` as `train.jsonl`, `val.jsonl` and `test.jsonl`. Put [Tesseract language files](https://github.com/tesseract-ocr/tessdata_fast) for `eng`, `hin`, `tel` and `urd` in that directory. The scripts provide claim evaluation and image lookup. The local multimodal experiment requires additional private feature caches and is excluded from the app.

```bash
python training/retrieval.py
python training/check_claim.py "Headline to check" image.jpg
```

> [!IMPORTANT]
> The model estimates which dataset category best fits the input. A **True** prediction cannot establish that a claim is accurate or that a photograph belongs to the story. Check the original source before sharing.

[![Analysis form with a sample headline and a chart of library visits](docs/screenshots/analyze.png)](docs/screenshots/analyze.png)

**[v1.1.0 external news update](https://github.com/mohtashimrasool-sys/multimodal-fake-news-detection/releases/tag/v1.1.0)** · The updated model matched 28 of 60 external labels (46.67%), up from 12 of 60 (20.00%). Only the final 12 examples were reserved until the last candidate. [Read the evaluation](#external-news-pilot).

## Project guides

| PDF | Where to start |
| --- | --- |
| [Understand Your Project](docs/guides/Understand_Your_Project.pdf) | Follow a prediction from the browser to the model and rehearse a live demonstration. |
| [Viva Guide](docs/guides/Viva_Guide.pdf) | Practice committee questions and explain the test results and limitations. |
| [Code and Technical Viva](docs/guides/Project_Code_and_Technical_Viva.pdf) | Trace the code, tensor dimensions and training pipeline. |

Start with **pages 1–2** for the latest results and system audit. C01–C03 document the earlier model. Use bookmarks A1–A6 for the evaluation and training records and B01–B10 for beginner lessons and worked calculations. The original walkthrough references v1.0.0. The current code includes the headline update described below.

The CLIP ensemble skips marked opening labels such as `Breaking:` while preserving phrases like `Breaking the record`. History retains the submitted text. On 750 paired inputs, adding a label changed 109 predictions before the fix and zero afterward. None of the original benchmark inputs triggered the rule. [See the headline audit](training/clip_ensemble/headline_audit.json).

## Features

- **Analyze a text and image pair.** Submit up to 2,000 characters with one JPEG, PNG or WebP image up to 10 MB.
- **Compare all six categories.** View the top prediction alongside the scores for True, Satire/Parody, Misleading Content, Imposter Content, False Connection and Manipulated Content.
- **Inspect the explanation.** The app removes up to 24 words one at a time and covers nine image regions in turn. A positive word score means that removing the word lowered the predicted class probability.
- **Manage personal history.** Review past submissions, delete an individual prediction or clear the account's history. Print a prediction or save it as a PDF from the results page.
- **Explore analytics.** Filter by reporting period to see class counts, activity and average confidence. The dashboard has no ground-truth labels, so it cannot measure accuracy.

## Architecture

```mermaid
flowchart TD
    UI["Browser · headline and image"] --> API["FastAPI · authentication and input validation"]
    API --> C["CLIP ViT-B/32"]
    API --> D["DistilBERT · text"]
    API --> R["ResNet-50 · image"]
    C --> A["Three bidirectional cross-attention classifiers"]
    D --> G["Gated fusion classifier"]
    R --> G
    A -->|"80% · mean scores"| B["Blend six class scores"]
    G -->|"20% · calibrated scores"| B
    C --> E["External classifier and two domain detectors"]
    B --> M["Convert raw IDs to app order"]
    M --> F["Compare calibrated scores if both detectors agree"]
    E --> F
    F --> N["Optional news revision with two detectors"]
    N --> P["Selected six-class probabilities"]
    P --> V["Prediction, probabilities and optional explanation"]
    V --> UI
    V --> S["SQLite records and local image files"]
    S --> H["Personal history and analytics"]
```

The **80/20 split applies to two classifiers that both use text and images**. It does not assign 80% to text and 20% to the image.

1. **CLIP branch.** The caption attends to nine image regions, and the image attends to eight groups of text tokens. Each direction uses four attention heads. The app averages three trained classifiers.
2. **Gated branch.** DistilBERT and ResNet-50 produce separate representations. A learned gate weights their projected features before classification.
3. **Base prediction.** The app blends the raw class scores, divides by 0.95 and applies softmax.
4. **External classifier.** A six-class ridge classifier uses the two global CLIP vectors. Two detectors trained on different samples of Fakeddit must both accept the input. The app then uses the external scores only if their highest probability exceeds the base model's highest probability. Its temperature of 0.09 was fitted on leave-one-out training predictions. The explanation repeats the same decision for each modified input.

CLIP reads up to 77 tokens and DistilBERT up to 64, including special tokens. Both image paths use a 224 × 224 center crop. Important details can fall outside the crop or beyond the text limits.

[CLIP implementation](backend/clip_ensemble.py) · [Gated model](backend/model.py) · [Prediction service](backend/predictor.py) · [Calibration settings](backend/models/clip_ensemble/settings.json)

## Model performance

Each column compares the same examples across models. The first two columns measure six-class classification. The last measures binary image–caption matching.

| Model | Fakeddit · 900 | Balanced · 360 | NewsCLIPpings · 1,000 |
|---|---:|---:|---:|
| Previous deployed model | 76.89% | 72.50% | 49.00% |
| Gated fusion | 78.33% | 77.22% | 49.50% |
| CLIP branch alone | 83.67% | 82.22% | 53.30% |
| **Current ensemble** | **85.56%** | **83.89%** | **53.10%** |

The ensemble classified **770 of 900** posts correctly, compared with **692** for the previous deployed model. That is 78 additional correct predictions, a gain of **8.67 percentage points**.

| Main test metric | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| CLIP ensemble | 85.56% | 87.87% | 83.82% | 85.53% |

### External news pilot

We fitted the additional classifier using **48 examples, eight per class**, with frozen encoders. The first three candidates fell below 770 correct on Fakeddit. The fourth preserved all three benchmark predictions across 2,260 cases and changed 28 of the 60 external predictions.

| Six-class evaluation | Base ensemble | With adapter |
|---|---:|---:|
| Original comparison | 2/24 (8.33%) | 10/24 (41.67%) |
| Additional development set | 7/24 (29.17%) | 13/24 (54.17%) |
| Final holdout | 3/12 (25.00%) | 5/12 (41.67%) |
| All external examples | 12/60 (20.00%) | 28/60 (46.67%) |

Across ten cases per class, correct counts changed from 6 to 7 for True, 4 to 4 for Satire, 0 to 4 for Misleading, 1 to 8 for Imposter, 0 to 1 for False Connection and 1 to 4 for Manipulated.

These manually labeled examples use English paraphrases, publisher images and screenshots. Training and evaluation share publishers. Source style can be a shortcut. The first 48 evaluation cases and the original benchmarks were checked during development. The final holdout has only two items per class. **Neither 46.67% nor 85.56% establishes general real-world accuracy.** [Review the case-level results](training/external_news/results.csv) and [methods](training/external_news/README.md).

### Interpreting the results

- **Class imbalance.** Only four main-test posts have the Manipulated Content label. The balanced test includes 60 examples per class. The ensemble classified 302 of 360 correctly.
- **Photo mismatches.** The NewsCLIPpings check treats True as a match and the other five categories as mismatches. The ensemble identified 386 of 500 matches and only 147 of 500 mismatches. Mismatch recall fell from 65.2% to 29.4% despite the gain in overall matching accuracy.
- **Generalization.** Training accuracy reached 99.99% versus 83.47% on validation, suggesting overfitting. Earlier experiments used these benchmarks, and the original checkpoint's full training history is unknown. Performance on new sources remains uncertain.

[Evaluation report](training/clip_ensemble/README.md) · [Metrics and confusion matrices](training/clip_ensemble/evaluation.json) · [Per-example predictions](training/clip_ensemble/predictions.csv)

## Installation

The tested environment uses **Windows, 64-bit Python 3.12 and CPU inference**. Git is needed for cloning. Internet access is needed for the initial dependency installation. Once the dependencies and weights are present, inference works offline.

> [!NOTE]
> **Download both the source and the weights.** GitHub’s source ZIP and Git clones exclude large model files. The [v1.0.0 release](https://github.com/mohtashimrasool-sys/multimodal-fake-news-detection/releases/tag/v1.0.0) provides the matching weights separately. If you already have a full copy with the four files listed below, skip to step 3.

### 1. Get the application

[Download the v1.0.0 source ZIP](https://github.com/mohtashimrasool-sys/multimodal-fake-news-detection/archive/refs/tags/v1.0.0.zip) and extract it to a writable folder, or clone the release with Git.

```powershell
git clone --branch v1.0.0 https://github.com/mohtashimrasool-sys/multimodal-fake-news-detection.git
cd multimodal-fake-news-detection
```

### 2. Download and extract the model weights

[**Download fnd-weights-v1.0.0.zip**](https://github.com/mohtashimrasool-sys/multimodal-fake-news-detection/releases/download/v1.0.0/fnd-weights-v1.0.0.zip) (766 MB). Extract the ZIP **into the folder containing `Start_Project.bat`**. Merge the `backend` folders. The archive already contains the directory structure, so extracting directly into `backend/` would create an extra folder.

Alternatively, run this PowerShell block from the freshly extracted or cloned project root. It verifies the download before extraction.

```powershell
$url = 'https://github.com/mohtashimrasool-sys/multimodal-fake-news-detection/releases/download/v1.0.0/fnd-weights-v1.0.0.zip'
$zip = Join-Path $env:TEMP 'fnd-weights-v1.0.0.zip'
$expected = 'b520d39a91c5a93e316706fe381d09c1ccc1878007d1dffe3bb2251566304ff9'
if (!(Test-Path .\Start_Project.bat)) { throw 'Open PowerShell in the project root.' }
Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing -ErrorAction Stop
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) {
    throw 'The weights archive failed verification. Download it again.'
}
Expand-Archive -LiteralPath $zip -DestinationPath . -ErrorAction Stop
```

The ZIP includes the [OpenAI CLIP license notice](https://github.com/openai/CLIP/blob/main/LICENSE) and these four files.

| Destination relative to the project root | Purpose |
|---|---|
| `backend/models/final_fyp_model/gated_best.pt` | Base text and image model |
| `backend/models/clip_ensemble/clip/pytorch_model.bin` | CLIP encoder |
| `backend/models/clip_ensemble/heads.pt` | Fine-tuned gated classifier |
| `backend/models/clip_ensemble/cross.pt` | Three cross-attention classifiers |

The v1.1.0 source includes [external_adapter.pt](backend/models/clip_ensemble/external_adapter.pt). Existing installations should update the source and keep the four original weights. The calibrated classifier requires the external adapter and default news revision. [Download the adapter separately](https://github.com/mohtashimrasool-sys/multimodal-fake-news-detection/releases/download/v1.1.0/external_adapter.pt) into `backend/models/clip_ensemble/` if needed. Restart and check that `external_adapter` is `true` in `/health`.

The four files total about 989 MB. The application checks their hashes at startup. A generic CLIP checkpoint alone cannot replace the trained classifiers.

### 3. Start the application

On Windows, double-click [Start_Project.bat](Start_Project.bat) or run the following from the project root in PowerShell.

```powershell
.\Start_Project.bat
```

The launcher creates a virtual environment when needed, installs missing dependencies and starts the API and frontend on the same local server.

| Local address | What to check |
|---|---|
| [Application](http://127.0.0.1:8000/app/) | Create an account, sign in and submit a headline with an image. |
| [Health check](http://127.0.0.1:8000/health) | Confirm `model_loaded` is `true`, `variant` is `clip_ensemble` `num_classes` is `6` and `external_adapter`, `news_revision` and `calibrated_news` are `true`. |
| [API documentation](http://127.0.0.1:8000/docs) | Explore the available endpoints and request formats. |

Stop the server with **Ctrl+C** in its terminal. If the model fails to load, inspect the health response's `detail` field and check the four paths above.

<details>
<summary>Manual installation and smoke test</summary>

Run these commands from the project root in PowerShell. Skip environment creation if the existing environment is ready.

```powershell
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r tested-versions.txt
.\venv\Scripts\python.exe smoke_test.py
.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The [smoke test](backend/smoke_test.py) loads the actual model and uses temporary accounts, a separate database and a temporary upload folder. It checks authentication, input validation, prediction, explanations, account isolation, analytics and deletion.

</details>

## Screenshots

The [analysis form](docs/screenshots/analyze.png) and screenshots below use a temporary account, fictional headlines and illustrative charts. Select an image to see it at full size.

| Prediction and six class scores | Word and image explanations |
|---|---|
| [![Ranked class probabilities](docs/screenshots/prediction.png)](docs/screenshots/prediction.png) | [![Word influence and image regions](docs/screenshots/explanation.png)](docs/screenshots/explanation.png) |

| Personal history | Analytics dashboard |
|---|---|
| [![Saved predictions and deletion options](docs/screenshots/history.png)](docs/screenshots/history.png) | [![Prediction totals, confidence and class distribution](docs/screenshots/analytics.png)](docs/screenshots/analytics.png) |

<details>
<summary>Login, sign-up and About Us</summary>

| Log in | Create an account |
|---|---|
| [![Login form](docs/screenshots/login.png)](docs/screenshots/login.png) | [![Registration form](docs/screenshots/signup.png)](docs/screenshots/signup.png) |

[![About the project and its approach](docs/screenshots/about.png)](docs/screenshots/about.png)

</details>

## Evaluation and training

The base training run used **9,839 Fakeddit pairs** and **750 validation examples**. Two of the three attention classifiers also used **1,110 NewsCLIPpings training pairs**. The external adapter was trained separately on 48 new examples.

The repository includes recorded results. Reproducing training requires the original datasets and local feature caches, which are excluded from Git. See the [training sequence and data requirements](training/clip_ensemble/README.md#reproduction) and [gated fusion experiment](training/gated_fusion/README.md).

| Path | Contents |
|---|---|
| [frontend/](frontend/) | Browser interface, account forms, history and analytics |
| [backend/](backend/) | FastAPI routes, inference, explanations, authentication and SQLite storage |
| [backend/models/](backend/models/) | Model configuration, tokenizers and label mapping |
| [training/](training/) | Data preparation, model training, tests and evaluation artifacts |
| [experiment/](experiment/) | Earlier pilot predictions and comparison reports |
| [docs/screenshots/](docs/screenshots/) | Application screenshots |

## Privacy and deployment

The local server stores accounts, submitted text and predictions in `backend/app.db` and original images in `backend/uploads/`. Keep those files and `backend/.secret_key` private. Use non-sensitive examples for demonstrations. A public deployment would need additional controls for transport security, request limits and data retention.

## License

The project code is available under the [MIT License](LICENSE). Third-party models and datasets retain their own terms.
