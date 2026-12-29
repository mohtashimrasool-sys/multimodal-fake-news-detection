# Model evaluation for the laptop review

## What changed

The shipped app loads the original gated_best.pt and overlays experiment/candidate_heads.pt. The SHA-256 check prevents mixing the pilot with a different base. The original checkpoint is preserved. The six Fakeddit classes, encoders, tokenizer, crop and API class IDs remain unchanged. The two projections, gate and classifier were fine-tuned locally on CPU. This is a subset experiment, not a full-corpus retraining run.

## Results on identical evaluation examples

| Measure | Original | Pilot |
|---|---:|---:|
| Fakeddit accuracy, 300 posts | 188/300 (62.67%) | 208/300 (69.33%) |
| Fakeddit macro F1 | 55.56% | 63.98% |
| NewsCLIPpings binary accuracy, 500 caption pairs | 497/1000 (49.7%) | 510/1000 (51.0%) |
| Original image recall | 46.0% | 54.6% |
| Swapped image recall | 53.4% | 47.4% |
| Both images correctly classified | 3.6% | 8.4% |
| Original image ranked above the swap | 49.0% | 49.4% |

The paired bootstrap interval for pilot binary accuracy is 49.3–52.7% (10,000 caption resamples). This includes chance. Swapped-image recall declined. Do not present this as reliable verification or a statistically established improvement on NewsCLIPpings. The old 87.31% result came from a different test set and is not a valid comparison.

## Fit diagnosis

| Epoch | Fakeddit train accuracy | Fakeddit validation accuracy | Validation macro F1 | News validation accuracy |
|---|---:|---:|---:|---:|
| 0 | 63.53% | 56.67% | 52.00% | 50.00% |
| 1 selected | 71.67% | 64.67% | 59.63% | 52.31% |
| 2 | 75.60% | 67.33% | 64.94% | 50.77% |
| 3 | 77.93% | 67.33% | 61.45% | 47.69% |
| 4 | 80.53% | 69.00% | 63.41% | 49.23% |
| 5 | 82.87% | 70.00% | 64.27% | 46.92% |
| 6 | 85.07% | 69.33% | 63.82% | 46.15% |

The training accuracy gap widened from 7.0 points at epoch one to 15.74 at epoch six. We kept the highest validation NewsCLIPpings accuracy subject to losing at most one point of initial Fakeddit validation macro F1. This reduced overfitting risk. It did not maximize Fakeddit accuracy. Binary image consistency remained weak on training and validation, consistent with underfitting or a poor proxy objective. Later pair ranking improved on training only.

A single temperature of 2.1 was fitted on Fakeddit validation logits. It leaves argmax decisions unchanged. On 300 test posts the mean top score went from 82.48% to 64.61% and negative log likelihood improved from 1.148 to 0.941. Two of 51 predictions scoring at least 90% were still wrong. Scores are not probabilities of factual truth. The files baseline.csv and candidate.csv store raw model probabilities before calibration.

## Data and limits

- Fakeddit subset from [ams-99/fakeddit_9k](https://huggingface.co/datasets/ams-99/fakeddit_9k). 1,500 training posts, 300 validation and 300 test. We prioritized the scarce class 4 within each split. Test supports in ID order are 53, 72, 51, 67, 4, 53. Class 4 performance is highly uncertain. The supplied split is not the full official benchmark.
- [Official NewsCLIPpings merged_balanced annotations](https://huggingface.co/g-luo/news-clippings/tree/main/data/merged_balanced) with [VisualNews captions](https://huggingface.co/datasets/twelcone/VisualNews) and available original photos from [DGM4](https://huggingface.co/datasets/rshaojimmy/DGM4). We matched by VisualNews ID and verified image paths and ZIP checksums. The subset includes 555 training captions and 65 validation captions, each paired with the original and a mismatched image. The prior 500 caption pairs from [the test archive](https://huggingface.co/datasets/twelcone/NewsCLIPping) were held out of fitting. The binary proxy maps the winning class True to matched and everything else to mismatched.
- We checked identifiers across the pilot splits and filtered byte-identical photos and repeated normalized captions across splits within each corpus. We cannot rule out near duplicates or overlap with the original model's unknown training sample. The NewsCLIPpings test was examined in earlier project work. Use another untouched labeled sample before claiming deployment accuracy.
- Annotations, images and caches stay outside the ZIP. The six manifests, two prediction CSVs, training history, evaluation, calibration and audit are under experiment/. The local laptop retains the downloaded inputs under training/data/.

## Reproduction on this laptop

Use the project's Python environment from the project root. All research scripts are in training/. The following commands use existing cached features. The first trains into a separate directory, leaving the shipped model untouched.

    backend\venv\Scripts\python.exe training/train_local.py training/data/reproduction
    backend\venv\Scripts\python.exe training/audit_model.py

For rebuilding caches see prepare_pairs.py, fetch_pairs.py and cache_features.py. The latter reads fd_train.csv, fd_val.csv, fd_test.csv and fd_images.zip under training/data, the baseline newsclip_predictions.csv and training/data/newsclip.zip, plus pairs_train.json, pairs_val.json and individual vn_ID.jpg files. Run cache_features.py fd test news before training if caches are missing. train_local.py uses seed 42, AdamW at 0.0001, six epochs, 32 posts plus 16 caption pairs per step and a combined six-way, binary and ranking objective. calibrate.py fits the validation temperature for the active pilot. The Colab notebook is a separate larger-run template.

For the next research iteration, obtain more examples of False Connection, use an explicit cross-modal alignment model and reserve a new target-domain test set. Do not adjust training to these test results.
