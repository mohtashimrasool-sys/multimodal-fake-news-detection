# CLIP ensemble evaluation

The default release combines three bidirectional four-head attention networks over frozen CLIP ViT-B/32 features (80% of blended logits) with the calibrated gated fusion classifier (20%). Each network uses an image query over eight phrase bins and a text query over nine image regions. The training script used validation scores to select epochs and blending, then calibrated the output on validation data. The final temperature is 0.95.

| Test | Expanded | Gated fusion | CLIP branch | Deployed CLIP ensemble |
|---|---:|---:|---:|---:|
| Fakeddit 900 | 76.89% | 78.33% | 83.67% | 85.56% |
| Balanced 360 | 72.50% | 77.22% | 82.22% | 83.89% |
| NewsCLIPpings 1,000 | 49.00% | 49.50% | 53.30% | 53.30% |

Training used 9,839 Fakeddit pairs across six classes. Two runs also used 1,110 NewsCLIPpings examples. The training accuracy of 99.99% versus 83.47% on 750 validation items indicates overfitting risk. On the main test the net gain was 78 correct predictions with a paired bootstrap 95% interval of +5.78 to +11.56 percentage points. The main test includes only four examples of class 4. Use the secondary test with 60 examples per class to assess rare categories. Prior experiments have used these benchmarks and the initial checkpoint's full training history is unknown. These scores do not establish real-world accuracy.

The NewsCLIPpings check treats a top prediction of True as a match and all other classes as mismatches. Matched recall is 77.2% and mismatch recall is 29.4%, down from 65.2% for the previous model. Always check image provenance separately. Word removal and nine image occlusions estimate sensitivity of the combined score. These explanations do not establish authenticity.

## Reproduction

Use the repository root and the tested backend environment. The release includes the offline inference weights. To retrain, restore the original local training/data files and gated fusion caches, then copy backend/models/clip_ensemble/clip to training/data/clip_ensemble/clip. The CLIP files come from openai/clip-vit-base-patch32 at revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268. Clear stale feature caches if changing the inputs. Run the following in order with Python.

1. training/clip_ensemble_features.py
2. training/clip_ensemble_check.py
3. training/clip_ensemble_train.py
4. training/clip_ensemble_evaluate.py
5. training/clip_ensemble_parity.py checks the installed release against predictions.csv.

The training scripts do not replace deployed weights. To restore 76.89% set backend/active_model.txt to expanded and restart with FND_MODEL unset.

## Headline sensitivity

The local predictor skips delimited opening labels (Breaking, Breaking News, Just In, News Alert and Developing Story) before both branches and the explanation. It preserves the submitted text in history. The weights and calibration are unchanged. Plain words inside the story stay in place.

[The paired audit](headline_audit.json) uses the same image for each plain and decorated caption. It cycles five labels over the 750 validation items, 150 per label. Before preprocessing, 109 predictions changed and 577 decorated inputs were correct. After preprocessing, zero changed and 626 were correct, matching the plain inputs by construction. The model remains sensitive to other wording. These are synthetic validation variants, not an independent estimate of accuracy.

None of the 900 main, 360 balanced or 1,000 matching test captions triggered the rule. All cached decisions matched the saved report. Run training/check_headlines.py with the original data and feature caches to reproduce the comparison. Run backend/test_headline.py for standalone text checks and backend/smoke_test.py for integration tests.
