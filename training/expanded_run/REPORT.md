# Expanded training experiment

**Deployed by request.** The expanded model improved six-class accuracy by 9 percentage points but fell short of 85% and regressed on the external binary task. This folder contains research outputs. The deployed copy is in backend/models/expanded/. The pilot remains available for rollback.

| Fakeddit split | Previous pilot | Expanded candidate |
|---|---:|---:|
| Original 300 | 208/300 (69.33%) | 226/300 (75.33%) |
| Additional 600 | 403/600 (67.17%) | 466/600 (77.67%) |
| Combined 900 | 611/900 (67.89%) | 692/900 (76.89%) |
| Combined macro F1 | 59.58% | 68.94% |
| Combined log loss | 0.919 | 0.654 |

The paired 95% bootstrap interval for the observed gain is +6.33 to +11.67 percentage points over the combined sample, using 5,000 resamples of individual posts. The target requires 765 correct predictions, 73 more than achieved. The 600 additional examples cover five classes. Only four False Connection posts were in the combined test sample, so performance on that class is especially uncertain.

On the separate 500 matched and 500 mismatched NewsCLIPpings examples, the previous pilot scored 51% and the candidate 49%. Original-image recall fell from 54.6% to 32.8% and swapped-image recall rose from 47.4% to 65.2%. This benchmark maps top class True to matched and is not a six-class accuracy score. Neither model can reliably verify whether a caption belongs with a photo.

## Protocol

The existing [Fakeddit subset](https://huggingface.co/datasets/ams-99/fakeddit_9k) supplied 3,212 additional paired training examples. The total was 4,712 train, 750 validation and 900 test. Training retained eight False Connection examples. The additional public TSV checked for class 4 had none and was excluded. IDs, image hashes and normalized captions were disjoint across Fakeddit splits. Near duplicates and overlap with the original checkpoint's unknown training sample cannot be ruled out. The original 300 examples and NewsCLIPpings test were previously examined. The extra 600 were reserved before the new training run.

The encoders stayed frozen. We started from the pilot's projections, gate and classifier and trained those layers using three configurations, cosine learning-rate decay, label smoothing, extra class 4 weighting and validation-based early stopping. Two configurations included the paired NewsCLIPpings loss. We selected by 65% Fakeddit validation accuracy, 30% validation macro F1 and 5% NewsCLIPpings validation accuracy. The selected seed was 721 at epoch 6, with no additional paired loss during this phase. Its training accuracy of 90.09% and validation accuracy of 74.27% indicate overfitting. Validation-only temperature scaling selected 1.17. This affects confidence, not the top category.

The software tests use disposable storage. Reproduction from the project root with the laptop's existing data and Python environment uses training/expand_data.py, training/expand_train.py, then training/expand_evaluate.py. These scripts write separate research outputs. The original pilot files remain in experiment/. The candidate calibration and raw layer weights are in training/expanded_run/. See training.json for all epochs, evaluation.json for confusion matrices and predictions.csv for both sets of decisions.

The next data priority is additional independently labeled six-way training data, particularly False Connection, and a new untouched evaluation set. Do not select further changes by repeatedly measuring the same test data.
