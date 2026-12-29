"""Model architecture and checkpoint loading.

The layer names (text_enc, img_enc, text_head, img_head, t_proj, i_proj, gate,
classifier) are identical to the training notebook, so gated_best.pt loads with
strict key matching. Run `python predictor.py` to verify this on your machine.
"""
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import timm
import torch
from torch import nn
from transformers import DistilBertConfig, DistilBertModel

import config

logger = logging.getLogger("fakenews.model")


class ModelLoadError(RuntimeError):
    """Raised when the model package is missing or does not match the architecture."""


class MultimodalNet(nn.Module):
    """DistilBERT (text) + ResNet50 (image) with gated fusion and auxiliary heads."""

    def __init__(self, dropout: float = config.DROPOUT, proj: int = config.PROJ_DIM):
        super().__init__()
        # Architecture only. DistilBertConfig() defaults == distilbert-base-uncased,
        # and the fine-tuned weights come from the checkpoint. No download happens.
        self.text_enc = DistilBertModel(DistilBertConfig())
        self.img_enc = timm.create_model("resnet50", pretrained=False, num_classes=0)

        t_dim, i_dim = self.text_enc.config.dim, self.img_enc.num_features
        if (t_dim, i_dim) != (config.TEXT_DIM, config.IMAGE_DIM):
            raise ModelLoadError(
                f"Encoder sizes are {t_dim}/{i_dim}, expected {config.TEXT_DIM}/{config.IMAGE_DIM}."
            )

        # Auxiliary single-modality heads (part of the trained checkpoint)
        self.text_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(t_dim, config.NUM_CLASSES))
        self.img_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(i_dim, config.NUM_CLASSES))

        # Projections and gate
        self.t_proj = nn.Sequential(nn.Linear(t_dim, proj), nn.LayerNorm(proj), nn.GELU())
        self.i_proj = nn.Sequential(nn.Linear(i_dim, proj), nn.LayerNorm(proj), nn.GELU())
        self.gate = nn.Linear(2 * proj, proj)

        # Final 6-class classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(proj, 256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, config.NUM_CLASSES),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        text_feat = self.encode_text(input_ids, attention_mask)
        img_feat = self.img_enc(pixel_values)
        logits = self.fuse(text_feat, img_feat)
        return {
            "logits": logits,
            "text_logits": self.text_head(text_feat),
            "img_logits": self.img_head(img_feat),
        }

    def encode_text(self, input_ids, attention_mask):
        hidden = self.text_enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)   # mean pooling

    def fuse(self, text_feat, img_feat):
        tp, ip = self.t_proj(text_feat), self.i_proj(img_feat)
        gate = torch.sigmoid(self.gate(torch.cat([tp, ip], dim=1)))
        fused = gate * tp + (1 - gate) * ip                              # gated fusion

        return self.classifier(fused)


def read_checkpoint(path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load the file and return (state_dict, metadata). Accepts a raw state_dict
    or a training checkpoint dict that stores the weights under 'model'."""
    if not path.is_file():
        raise ModelLoadError(f"Checkpoint not found: {path}")
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelLoadError(f"Could not read {path.name}: {exc}") from exc

    state, meta = raw, {}
    if isinstance(raw, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if isinstance(raw.get(key), dict):
                state = raw[key]
                meta = {k: v for k, v in raw.items()
                        if k != key and isinstance(v, (str, int, float, bool))}
                break
    if not isinstance(state, dict) or not state:
        raise ModelLoadError(f"{path.name} does not contain a state_dict.")
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    return state, meta


def _compare_keys(model: nn.Module, state: Dict[str, torch.Tensor]) -> Tuple[list, list]:
    expected, actual = set(model.state_dict().keys()), set(state.keys())
    # position_ids is a non-learned buffer that differs between library versions
    missing = sorted(k for k in expected - actual if not k.endswith("position_ids"))
    unexpected = sorted(k for k in actual - expected if not k.endswith("position_ids"))
    return missing, unexpected


def build_model(checkpoint_path: Path = config.CHECKPOINT_PATH,
                device: torch.device = config.DEVICE) -> Tuple[MultimodalNet, Dict[str, Any]]:
    """Create the architecture, load gated_best.pt, return (model in eval mode, metadata)."""
    state, meta = read_checkpoint(checkpoint_path)
    model = MultimodalNet()
    missing, unexpected = _compare_keys(model, state)
    if missing or unexpected:
        raise ModelLoadError(
            "Checkpoint does not match the architecture.\n"
            f"  Missing keys ({len(missing)}): {missing[:6]}\n"
            f"  Unexpected keys ({len(unexpected)}): {unexpected[:6]}\n"
            "Run `python predictor.py` and send the output."
        )
    model.load_state_dict(state, strict=False)   # only position_ids can differ here
    return model.to(device).eval(), meta


def inspect_checkpoint() -> None:
    """Checks 1-3 and 6-12: keys, dimensions, output shape. Prints a report."""
    state, meta = read_checkpoint(config.CHECKPOINT_PATH)
    print(f"Checkpoint tensors     : {len(state)}")
    print(f"Metadata               : {meta}")
    print(f"Parameters             : {sum(v.numel() for v in state.values()) / 1e6:.1f}M")

    model = MultimodalNet()
    missing, unexpected = _compare_keys(model, state)
    print(f"Missing keys           : {len(missing)} {missing[:5]}")
    print(f"Unexpected keys        : {len(unexpected)} {unexpected[:5]}")

    expected_shapes = {
        "text_head.1.weight": (6, 768), "img_head.1.weight": (6, 2048),
        "t_proj.0.weight": (512, 768), "i_proj.0.weight": (512, 2048),
        "gate.weight": (512, 1024), "classifier.4.weight": (6, 256),
    }
    for name, shape in expected_shapes.items():
        got = tuple(state[name].shape) if name in state else None
        print(f"  {name:22s} expected {shape} got {got} {'OK' if got == shape else 'MISMATCH'}")

    if missing or unexpected:
        print("STOP: keys do not match, skipping the forward pass.")
        return
    model.load_state_dict(state, strict=False)
    model.eval()
    with torch.inference_mode():
        out = model(torch.ones(1, 10, dtype=torch.long), torch.ones(1, 10, dtype=torch.long),
                    torch.zeros(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE))
    print("Output shapes          :", {k: tuple(v.shape) for k, v in out.items()})
    print("Classifier output = 6  :", out["logits"].shape[-1] == 6)


if __name__ == "__main__":
    inspect_checkpoint()
