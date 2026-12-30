# External news evaluation · v1.1.0

The [48 training inputs](training_sources.csv) and [60 evaluation inputs](results.csv) are English paraphrases, including false claims and satire. Follow the source links for context. The labels were assigned manually. The numbers 0 through 5 represent True, Satire/Parody, Misleading Content, Imposter Content, False Connection and Manipulated Content in that order.

NASA imagery, The Beaverton illustrations and screenshots of claims documented by Factly occur in both training and evaluation. The model may recognize a publisher's style. The counts below describe these cases only.

| Group | Purpose | Base correct | Updated correct |
|---|---|---:|---:|
| prior | Original comparison | 2/24 | 10/24 |
| fresh | Additional development cases | 7/24 | 13/24 |
| blind | Reserved until the fourth candidate | 3/12 | 5/12 |

The first three candidates scored 769, 766 and 769 correct on the 900-item Fakeddit check. The fourth retained 770. We reused this benchmark for selection. The last 12 external examples are the only final holdout. In [evaluation.json](evaluation.json), routed counts inputs that used the adapter, changed counts changed labels and lost counts previously correct labels that became incorrect.

## Fitting and checking the adapter

1. Freeze the original encoders. Concatenate the two global 512-dimensional CLIP vectors in text-first order. Fit a centered ridge classifier with a penalty of 0.18 and eight examples per class. Choose the temperature using leave-one-out predictions on those 48 examples.
2. Fit two ridge detectors against the earlier Fakeddit training features. One uses every third original training row, the other uses all 9,839. Set thresholds from the 750 validation examples. Both must pass and the adapter must have the higher maximum probability.
3. To refit on the original machine, run `python training/external_news/fit.py` from the repository root. It requires the original Fakeddit feature caches and the local `training/data/external_trial/manifest.csv` and `external.pt` in their original order. It writes `refitted.pt` alongside the caches. The raw images and training caches are excluded from this distribution. Inference needs neither.
4. For rollback, move `backend/models/clip_ensemble/external_adapter.pt` outside the model folder and restart. The health endpoint should report `external_adapter: false`. Restore the matching file and restart to enable it again.
