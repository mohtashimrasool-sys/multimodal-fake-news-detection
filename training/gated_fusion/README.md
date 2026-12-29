# Gated fusion • Six-class expansion

## Outcome

The candidate is available in a separate build. The deployed version was preserved. The six-class gain falls short of 85%, and sensitivity to swapped photos declined.

| Test | Deployed | Gated fusion |
|---|---:|---:|
| Original 300 | 226 | 234 |
| Additional 600 | 466 | 471 |
| Combined 900 | 76.89% | 78.33% |
| Combined macro F1 | 68.94% | 71.52% |
| Balanced 360 | 72.50% | 77.22% |
| False Connection recall on balanced 360 | 20/60 | 39/60 |
| NewsCLIPpings accuracy | 49.0% | 49.5% |
| Recall on matched photos | 32.8% | 60.6% |
| Recall on mismatched photos | 65.2% | 38.4% |

The paired 95% intervals for the gain are −0.11 to +3.00 percentage points on the 900 and +1.39 to +8.06 on the balanced sample. The 900-post improvement is uncertain. The selected run (seed 528, epoch 6) reached 92.35% training accuracy versus 75.73% validation accuracy, indicating overfitting. Calibration temperature was 1.05. Test performance is 60 predictions short of the 765 correct needed for the target.

The comparison build uses port 8001. Extract it in its own folder. Start_Project.bat launches the gated_fusion variant, while expanded selects the prior version. Test results describe the model and dataset versions in this run.

## Data and interpretation

The frozen DistilBERT and ResNet50 encoders, token limit, image transforms and gated fusion architecture match the deployed expanded model. This run starts from its trained projections, gate and classifier. It adds 5,127 public image-caption examples to the 4,712 previously used for fine-tuning. No dataset source, subreddit or label metadata is provided to the model as an input.

| App label | Prior training | Added | Gated fusion training |
|---|---:|---:|---:|
| True | 925 | 1,100 | 2,025 |
| Satire/Parody | 914 | 1,000 | 1,914 |
| Misleading Content | 936 | 1,050 | 1,986 |
| Imposter Content | 959 | 682 | 1,641 |
| False Connection | 8 | 295 | 303 |
| Manipulated Content | 970 | 1,000 | 1,970 |

The numeric IDs and category names follow the existing app. Fakeddit uses distant supervision. Scores reflect agreement with dataset labels, not independent fact verification.

Training IDs are in both the [multimodal training TSV](https://www.kaggle.com/datasets/vanshikavmittal/fakeddit-dataset) and [additional photo collection's training CSV](https://www.kaggle.com/datasets/ayushimitra15/fakeddit-multimodal2). The secondary 360-post check uses the public test TSV and [test image directory](https://www.kaggle.com/datasets/doraemon0027/fakeddit). Downloaded ZIP ranges are a convenience sample. The class-balanced check does not reproduce the full distribution of the benchmark. The pipeline checks archive filenames, CRCs and sizes and excludes repeated normalized captions, image bytes and identical 24-pixel thumbnails across the added examples and the old Fakeddit collection. Near duplicates, related posts and overlap with the original base checkpoint's unknown training set remain possible.

## Selection and tests

Three seeded runs vary learning rate, training-time dropout on cached features, class weighting, label smoothing and auxiliary paired loss. The optimizer uses AdamW, cosine decay and gradient clipping. A run stops after three epochs without a higher validation score, or after seven epochs. The score combines 65% six-way accuracy and 30% macro F1 on 750 validation posts with 5% binary accuracy on 130 NewsCLIPpings validation pairs of text and image. Temperature scaling is fitted only to the six-class validation logits. All six classes remain present.

The reference and selected candidate use the same 900 Fakeddit posts, with the original 300 and additional 600 reported separately. This set contains only four False Connection examples and has been examined in previous experiments. The separate balanced test has 60 per class and is excluded from checkpoint selection. NewsCLIPpings includes 500 captions with two images apiece. Top class True is treated as matched. Paired bootstrap intervals resample individual posts on Fakeddit and entire caption pairs on NewsCLIPpings, 10,000 times.

The deployment gate requires at least 85% on the 900, higher accuracy and macro F1 than the current model there, and no accuracy regression on either secondary check. Evaluation does not change the app.

## Reproduce locally

Use the project root, the original local training/data inputs and backend virtual environment. gated_fusion_download.py is optional when the archived public inputs are already present. The extracted archive ranges depend on the exact dataset versions.

    backend\venv\Scripts\python.exe -B training/gated_fusion_download.py
    backend\venv\Scripts\python.exe -B training/gated_fusion_cache.py
    backend\venv\Scripts\python.exe -B training/gated_fusion_balanced.py
    backend\venv\Scripts\python.exe -B training/gated_fusion_train.py
    backend\venv\Scripts\python.exe -B training/gated_fusion_evaluate.py
    backend\venv\Scripts\python.exe -B training/gated_fusion_check.py

The last command requires releases/archive/Expanded_76_89.zip and compares its files with the unmodified deployment. Artifacts are saved in training/gated_fusion. Keep the training data separate from the application release.
