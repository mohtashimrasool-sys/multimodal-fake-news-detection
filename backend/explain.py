"""Local explanations for a single prediction. Caller holds the predictor lock."""
import base64
import io
import torch
from torch.nn import functional as F
from PIL import Image
import config


def explain(model, tokenizer, enc, pixels, temperature):
    ids = enc["input_ids"].to(config.DEVICE)
    mask = enc["attention_mask"].to(config.DEVICE)
    # Differentiate only from the last ResNet spatial map through the fused head.
    with torch.no_grad():
        spatial = model.img_enc.forward_features(pixels)
        text = model.encode_text(ids, mask)
    spatial = spatial.detach().requires_grad_(True)
    image = model.img_enc.forward_head(spatial)
    logits = model.fuse(text, image)
    target = int(logits.argmax(1).item())
    grad, = torch.autograd.grad(logits[0, target], spatial)
    with torch.no_grad():
        cam = (grad.mean((2,3), keepdim=True) * spatial).sum(1,keepdim=True).relu()
        cam = F.interpolate(cam, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
        peak = float(cam.max())
        alpha = (cam[0,0] / max(peak,1e-12) * 180).byte().cpu().numpy()
        rgb = pixels[0].cpu().permute(1,2,0)
        rgb = rgb * torch.tensor(config.IMAGENET_STD) + torch.tensor(config.IMAGENET_MEAN)
        crop = Image.fromarray((rgb.clamp(0,1)*255).round().byte().numpy())
        overlay = Image.composite(Image.new("RGB",crop.size,"#ff4900"),crop,Image.fromarray(alpha))
        buf = io.BytesIO()
        overlay.save(buf,"PNG")
        # Mask all subwords of one word together, keeping positions and image fixed.
        groups = {}
        for pos, word in enumerate(enc.word_ids(0)):
            if word is not None:
                groups.setdefault(word, []).append(pos)
        changes = []
        base = (logits/temperature).softmax(1)[0,target].item()
        positions = list(groups.values())
        for i in range(0,len(positions),8):
            batch = positions[i:i+8]
            masked = ids.repeat(len(batch),1)
            for j, indexes in enumerate(batch):
                masked[j,indexes] = tokenizer.mask_token_id
            features = model.encode_text(masked, mask.expand(len(batch),-1))
            scores = (model.fuse(features,image.expand(len(batch),-1))/temperature).softmax(1)[:,target]
            for indexes, score in zip(batch,scores.tolist()):
                word = tokenizer.decode(ids[0,indexes].tolist())
                changes.append({"word":word,"delta_pp":round((base-score)*100,3)})
        return logits.detach(), {
            "tokens":changes, "has_heat":peak>0,
            "overlay":"data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")
        }
