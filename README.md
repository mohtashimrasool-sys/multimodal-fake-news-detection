# Fake News Detection

AI-powered six-class fake news detection using CLIP, cross-attention, DistilBERT and ResNet-50, featuring Explainable AI and an analytics dashboard.

## Screenshots

These screenshots show the running application with a temporary account, fictional headlines and illustrative charts. The scores reflect the model's confidence on these examples. They do not verify the headlines or measure test accuracy.

### Analyze a headline and image

![Analysis form with a sample headline and a chart of library visits](docs/screenshots/analyze.png)

### Prediction and explanation

The app ranks all six categories. Removing one word or covering one image region at a time shows how the predicted score changes.

![Prediction with confidence and probabilities for all six categories](docs/screenshots/prediction.png)

![Word influence scores and highlighted regions of the library visits chart](docs/screenshots/explanation.png)

### History and analytics

| Saved predictions | Analytics dashboard |
| --- | --- |
| [![History with individual and bulk deletion controls](docs/screenshots/history.png)](docs/screenshots/history.png) | [![Dashboard with prediction counts, average confidence and category distribution](docs/screenshots/analytics.png)](docs/screenshots/analytics.png) |

### Account access

| Log in | Sign up |
| --- | --- |
| [![Login form with email and password fields](docs/screenshots/login.png)](docs/screenshots/login.png) | [![Account registration form with password confirmation](docs/screenshots/signup.png)](docs/screenshots/signup.png) |

### About Us

![About Us page introducing the project and how it analyzes text and images](docs/screenshots/about.png)

## Running from a Git clone

The repository includes the application, training code, configuration and evaluation results. Trained weights and raw datasets are excluded. Before starting the default model, copy these files from the matching complete release, keeping their relative paths.

- `backend/models/final_fyp_model/gated_best.pt`
- `backend/models/clip_ensemble/clip/pytorch_model.bin`
- `backend/models/clip_ensemble/heads.pt`
- `backend/models/clip_ensemble/cross.pt`

The complete release ZIP already contains these files. The optional expanded and pilot models require their own weights.

## Run locally on Windows

Extract the whole ZIP to a writable directory. Install 64-bit Python 3.12 with python on PATH. Run Start_Project.bat. The first run needs internet and space for PyTorch and other dependencies. Once startup completes, visit http://127.0.0.1:8000/app/ and create an account. Stop the server with Ctrl+C. The frontend and API use one server.

Manual install or repair from PowerShell in the project folder

    cd backend
    python -m venv venv
    .\venv\Scripts\python.exe -m pip install -r requirements.txt
    .\venv\Scripts\python.exe smoke_test.py
    .\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

For an existing environment skip venv creation. See backend/tested-versions.txt for the direct dependencies used in local testing. The smoke test uses temporary accounts, SQLite and uploads on a separate loopback port. It verifies HTTP responses and predictions. It does not automate browser interactions.

## Project layout

| Folder | Contents |
|---|---|
| `frontend/` | Analysis form, accounts, prediction history and analytics |
| `backend/` | API, prediction logic, explanations and local storage |
| `backend/models/clip_ensemble/` | Active CLIP weights and calibration |
| `training/clip_ensemble/` | [Evaluation report](training/clip_ensemble/README.md), metrics and predictions |
| `training/gated_fusion/` | Earlier classifier used by the ensemble |
| `experiment/` | Pilot results and comparison weights |

## Model and limitations

The default CLIP ensemble combines CLIP cross-attention with a gated fusion classifier. It scored 770/900 (85.56%) on Fakeddit, 302/360 (83.89%) on a separate balanced set and 53.30% on NewsCLIPpings. Training accuracy was 99.99%. Overfitting and missed photo mismatches remain important limitations. See training/clip_ensemble/README.md. This model cannot verify claims independently.

To restore the previous model, change backend/active_model.txt to expanded and restart the server. The FND_MODEL environment variable overrides this file. Check the active variant at /health.

The dashboard summarizes saved predictions for the current user. Its average confidence can include older uncalibrated records. Word removal and image occlusion are generated when analyzing a new item. Use Print or save PDF to retain them. To switch back to original weights set FND_MODEL=original in the server environment before startup. Check the active variant at /health.

## Evaluation and further training

The original external test is documented in training/evaluate_newsclip.py. This script intentionally uses the original weights and rewrites training/newsclip_predictions.csv. For the actual pilot comparison see experiment/results.json and experiment/audit.json.

Run backend\venv\Scripts\python.exe training/make_colab_starter.py to generate releases/ColabStarter.zip with the original checkpoint for a new experiment. training/Retrain_FND.ipynb documents the separate Colab setup. Datasets and local feature caches are excluded from the ZIP.

## Storage and privacy

The distribution omits accounts, secrets, uploads and virtual environments. On startup the backend creates app.db, uploads and a .secret_key unless FND_SECRET is configured. Existing databases gain a nullable truncation flag. Back up local data before upgrading. Original submitted images and trimmed text are stored locally with history unless saving fails. Use non-sensitive samples. Never serve the entire project directory or share runtime data. This application runs locally. Public hosting needs further work including TLS, rate limits, storage quotas and retention controls.
