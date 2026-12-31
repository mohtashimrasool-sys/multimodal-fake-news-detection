"""Prediction service: text + image bytes in, six-class probabilities out."""
import io
import json
import logging
import threading
from typing import Any, Dict

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import config
from headline import split_headline
from model import ModelLoadError, build_model

logger = logging.getLogger("fakenews.predictor")


class InvalidImageError(ValueError):
    """The uploaded file is not a valid, supported image."""


class PredictionError(RuntimeError):
    """The model failed while predicting."""


class Predictor:
    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.class_names: Dict[int, str] = {}
        self.model_info: Dict[str, Any] = {}
        self.checkpoint_meta: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self.transform = transforms.Compose([
            transforms.Resize(config.IMAGE_RESIZE),
            transforms.CenterCrop(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])

    # ---------- loading ----------
    def load(self) -> None:
        self.class_names = self._load_labels()
        self.model_info = self._load_model_info()
        self.tokenizer = self._load_tokenizer()
        self.model, self.checkpoint_meta = build_model()
        self.variant = "original"
        self.temperature = 1.0
        variant = config.VARIANT
        if variant == "original":
            return
        if variant == "clip_ensemble":
            from clip_ensemble import Ensemble
            report = config.BASE_DIR / "models" / variant
            metadata = json.loads((report / "settings.json").read_text())
            base_hash = metadata["base_sha256"]
            path = report / "heads.pt"
            adapter = report / "external_adapter.pt"
            if adapter.exists() and self._sha256(adapter) != metadata.get("adapter_sha256"):
                raise ModelLoadError("External adapter failed verification. Restore the file from the matching release.")
            if (self._sha256(path) != metadata["previous_sha256"] or
                self._sha256(report / "cross.pt") != metadata["sha256"] or
                self._sha256(report / "clip/pytorch_model.bin") !=
                "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"):
                raise ModelLoadError("CLIP ensemble weights failed the integrity check.")
            self.temperature = float(metadata["temperature"])
            if not (0 < metadata["clip_weight"] <= 1 and 0.5 <= metadata["previous_temperature"] <= 5):
                raise ModelLoadError("Invalid CLIP ensemble blend or calibration.")
            self.ensemble = Ensemble(report, metadata)
        elif variant == "expanded":
            report = config.BASE_DIR / "models" / "expanded"
            metadata = json.loads((report / "settings.json").read_text())
            base_hash = metadata["base_sha256"]
            path = report / "heads.pt"
            if self._sha256(path) != metadata["heads_sha256"]:
                raise ModelLoadError("Expanded model weights failed the integrity check.")
            self.temperature = float(metadata["temperature"])
        elif variant == "pilot":
            report = config.BASE_DIR.parent / "experiment"
            metadata = json.loads((report / "results.json").read_text())
            base_hash = metadata["baseline_sha256"]
            path = report / "candidate_heads.pt"
            calibration = report / "calibration.json"
            if calibration.exists():
                self.temperature = float(json.loads(calibration.read_text())["temperature"])
        else:
            raise ModelLoadError("FND_MODEL must be original, pilot, expanded or clip_ensemble.")
        if not 0.5 <= self.temperature <= 5.0:
            raise ModelLoadError("Invalid calibration temperature")
        if self._sha256(config.CHECKPOINT_PATH) != base_hash:
            raise ModelLoadError("The selected model requires the original base checkpoint.")
        heads = torch.load(path, map_location="cpu", weights_only=True)
        expected = {k for k in self.model.state_dict()
                    if k.startswith(("t_proj.", "i_proj.", "gate.", "classifier."))}
        if set(heads) != expected or not all(torch.isfinite(v).all() for v in heads.values()):
            raise ModelLoadError("Incomplete or invalid fine-tuned weights.")
        self.model.load_state_dict({**self.model.state_dict(), **heads}, strict=True)
        self.variant = variant

    @staticmethod
    def _sha256(path):
        import hashlib
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _load_labels() -> Dict[int, str]:
        if not config.LABELS_PATH.is_file():
            raise ModelLoadError(f"labels.json not found: {config.LABELS_PATH}")
        data = json.loads(config.LABELS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "id2label" in data:
            data = data["id2label"]
        try:
            if isinstance(data, list):
                mapping = dict(enumerate(data))
            else:
                try:
                    mapping = {int(k): v for k, v in data.items()}      # {"0": "True"}
                except ValueError:
                    mapping = {int(v): k for k, v in data.items()}      # {"True": 0}
        except Exception as exc:
            raise ModelLoadError(f"labels.json has an unexpected format: {exc}") from exc
        if mapping != config.CLASS_NAMES:
            raise ModelLoadError(
                f"labels.json does not match the trained classes.\n"
                f"  Expected: {config.CLASS_NAMES}\n  Found:    {mapping}"
            )
        return mapping

    @staticmethod
    def _load_model_info() -> Dict[str, Any]:
        if not config.MODEL_INFO_PATH.is_file():
            logger.warning("model_info.json not found (optional): %s", config.MODEL_INFO_PATH)
            return {}
        return json.loads(config.MODEL_INFO_PATH.read_text(encoding="utf-8"))

    @staticmethod
    def _load_tokenizer():
        if not config.TOKENIZER_DIR.is_dir():
            raise ModelLoadError(f"Tokenizer folder not found: {config.TOKENIZER_DIR}")
        try:
            return AutoTokenizer.from_pretrained(str(config.TOKENIZER_DIR), local_files_only=True)
        except Exception as first_error:
            tok_file = config.TOKENIZER_DIR / "tokenizer.json"
            if not tok_file.is_file():
                raise ModelLoadError(
                    f"Could not load the tokenizer ({first_error}) and tokenizer.json is missing."
                ) from first_error
            logger.warning("AutoTokenizer failed (%s). Using tokenizer.json directly.", first_error)
            return PreTrainedTokenizerFast(
                tokenizer_file=str(tok_file), unk_token="[UNK]", pad_token="[PAD]",
                cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
            )

    # ---------- inference ----------
    @staticmethod
    def decode_image(data: bytes) -> Image.Image:
        """Validate the real file content (not just the extension) and return an RGB image."""
        try:
            with Image.open(io.BytesIO(data)) as probe:
                fmt = probe.format
                w, h = probe.size
                if w*h > 25000000 or max(w,h) > 20*min(w,h):
                    raise InvalidImageError("Use an image up to 25 megapixels and aspect ratio 20:1.")
                probe.verify()                       # detects truncated/corrupt files
            if fmt not in config.ALLOWED_IMAGE_FORMATS:
                raise InvalidImageError(f"Unsupported image format '{fmt}'. Use JPG, PNG or WEBP.")
            image = Image.open(io.BytesIO(data))
            image = ImageOps.exif_transpose(image)   # respect phone-camera rotation
            return image.convert("RGB")
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
                Image.DecompressionBombError) as exc:
            raise InvalidImageError("The image is corrupted or not a valid image file.") from exc

    def predict(self, text: str, image_bytes: bytes, explain_result: bool = False) -> Dict[str, Any]:
        if self.model is None or self.tokenizer is None:
            raise PredictionError("Model is not loaded.")
        image = self.decode_image(image_bytes)
        try:
            explanation = None
            with self._lock:
                text = text.strip()
                ignored_prefix = ""
                if self.variant == "clip_ensemble":
                    text, ignored_prefix = split_headline(text)
                token_ids = self.tokenizer(text, truncation=False, verbose=False)["input_ids"]
                clip_cut = False
                if self.variant == "clip_ensemble":
                    clip_cut = len(self.ensemble.encoder.tokenizer(text, truncation=False, verbose=False)["input_ids"]) > 77
                    logits, explanation = self.ensemble.run(self, text, image, explain_result)
                else:
                    enc = self.tokenizer([text], truncation=True, max_length=config.MAX_TEXT_LENGTH,
                                         padding=True, return_tensors="pt")
                    pixels = self.transform(image).unsqueeze(0).to(config.DEVICE)
                    if explain_result:
                        from explain import explain
                        logits, explanation = explain(self.model, self.tokenizer, enc, pixels, self.temperature)
                    else:
                        with torch.inference_mode():
                            logits = self.model(enc["input_ids"].to(config.DEVICE),
                                                enc["attention_mask"].to(config.DEVICE), pixels)["logits"]
                    logits = config.fakeddit_logits_to_app(logits)
            probs = torch.softmax(logits.float() / self.temperature, dim=1)[0].cpu().tolist()
        except Exception as exc:
            logger.exception("Prediction failed")
            raise PredictionError("Prediction failed inside the model.") from exc

        top = max(range(len(probs)), key=probs.__getitem__)
        return {
            "variant": self.variant,
            "ignored_prefix": ignored_prefix,
            "explanation": explanation,
            "text_truncated": clip_cut or len(token_ids) > config.MAX_TEXT_LENGTH,
            "predicted_class": top,
            "class_name": self.class_names[top],
            "confidence": round(probs[top], 4),
            "class_probabilities": {self.class_names[i]: round(p, 4) for i, p in enumerate(probs)},
        }


def run_self_check() -> None:
    """`python predictor.py`: verifies the whole package on this machine."""
    from model import inspect_checkpoint

    print("=== 1. Checkpoint vs architecture ===")
    inspect_checkpoint()
    print("\n=== 2. Labels, model_info, tokenizer ===")
    p = Predictor()
    p.class_names = p._load_labels()
    print("labels.json OK        :", p.class_names)
    print("model_info.json       :", p._load_model_info())
    p.tokenizer = p._load_tokenizer()
    enc = p.tokenizer(["Hello World!"], truncation=True, max_length=64, padding=True, return_tensors="pt")
    print("tokenizer tokens      :", p.tokenizer.convert_ids_to_tokens(enc["input_ids"][0]))
    print("\n=== 3. Full load + shape test (blank image, NOT a real prediction) ===")
    p.load()
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (128, 128, 128)).save(buf, "PNG")
    print("device                :", config.DEVICE)
    print("result keys           :", list(p.predict("self check", buf.getvalue()).keys()))
    print("\nSelf-check finished. Send me everything above.")


if __name__ == "__main__":
    run_self_check()
