"""Optional six-class head for external news pairs."""
import hashlib
import cv2
import numpy as np
import torch


def load_revision(path):
    expected = {
        "news_revision.pt": "5b04a610dab01f64d45e3f6068a7b7b01d14dff178470c3ddc01b755bfd412ea",
        "regularized.pt": "8fd071f40067e512bc00f1fe69667c5783c5f56a886f2ab992981f0722c6a491",
    }
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(path.name):
        raise ValueError("News revision weights failed verification")
    return torch.load(path, map_location="cpu", weights_only=True)


def forensic(im):
    # Variation in noise and JPEG residuals between adjacent 16-pixel blocks.
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('float32')
    signal=[gray-cv2.GaussianBlur(gray,(5,5),1.1),cv2.Laplacian(gray,cv2.CV_32F)]
    for q in [80,95]:
        reencoded=cv2.imdecode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,q])[1],cv2.IMREAD_GRAYSCALE)
        signal.append(gray-reencoded)
    result=[]
    for arr in signal:
        blocks=arr.reshape(14,16,14,16).std(axis=(1,3))
        grad=np.concatenate([np.diff(blocks,axis=i).flatten() for i in [0,1]])
        result.extend(np.percentile(blocks,[5,25,50,75,95]))
        result.extend(np.percentile(abs(grad),[50,90,99]))
        for axis in (0,1):
            lines=abs(np.diff(arr,axis=axis)).mean(axis=1-axis)
            result.extend([lines.std(),lines.max(),np.percentile(lines,90)])
    return result


def signals(image):
    im = cv2.resize(np.asarray(image)[:, :, ::-1], (224, 224), interpolation=cv2.INTER_AREA)
    imgray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    visual=forensic(im)
    # Text-heavy screenshots may be dominated by margins. Include image texture and saturation.
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    visual.extend([np.mean(imgray>240),np.mean(imgray<15),np.std(imgray),np.std(hsv[:,:,1]),np.mean(cv2.Canny(imgray,80,140)>0)])
    return torch.tensor(visual,dtype=torch.float32)


def linear(x, head):
    center, weights, bias = head
    return (x - center) @ weights + bias


def refine(state, t, v, images, logits, temperature):
    x = torch.cat([t, v], dim=1)
    use = torch.stack([linear(x, h) > limit for h, limit in state["gates"]]).all(0)
    if not use.any():
        return logits

    texture = torch.stack([signals(image) for image in images]).expand(len(t), -1)
    low = ((texture.log1p() - state["mu"]) / state["sd"]).clamp(-3, 3)
    match = linear(t * v, state["aux"]["match"])
    satire = linear(t, state["aux"]["language"])
    extra = torch.stack([match, satire, (t * v).sum(1) * 3], dim=1)
    # All selected kernels have zero lexical weight.
    text, visual, noise, aux = [
        a @ b.T for a, b in zip((t, v, low, extra), state["train"])
    ]
    votes = []
    for (image_weight, _, texture_weight, _), coef in state["members"]:
        kernel = (text + image_weight * visual + texture_weight * noise / 61
                  + .18 * aux + .24 * text * visual + 1)
        votes.append(kernel @ coef)
    news = (torch.stack(votes).mean(0) / state["temp"]).softmax(1)
    mix = state["mix"]
    probs = news * mix + (logits / temperature).softmax(1) * (1 - mix)
    return torch.where(use[:, None], probs.clamp_min(1e-30).log() * temperature, logits)
