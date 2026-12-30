"""Build the notebook input without copying private runtime data."""
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parent.parent
backend = root / "backend"
model = backend / "models" / "final_fyp_model"
files = [backend / n for n in ("config.py", "model.py", "predictor.py", "headline.py", "explain.py")]
files.extend(model / n for n in ("config.json", "labels.json", "label_map.json",
             "model_info.json", "gated_best.pt", "tokenizer/tokenizer.json",
             "tokenizer/tokenizer_config.json"))
if __name__ == "__main__":
    (root / "releases").mkdir(exist_ok=True)
    with ZipFile(root / "releases" / "ColabStarter.zip", "w") as archive:
        for path in files:
            archive.write(path, path.relative_to(backend))
