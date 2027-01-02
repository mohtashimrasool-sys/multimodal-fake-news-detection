"""Small probability ensemble for pairs routed to the external news domain."""
import torch
from torch.nn.functional import linear

def route_weight(x, state):
    (center, coefficients, intercept), boundary = state["router"]
    score = (x - center) @ coefficients + intercept
    return ((score - boundary) / state["width"]).clamp(0, 1)

def news_scores(x, state):
    z = ((x - state["mean"]) / state["std"]).clamp(-3,3)
    return torch.stack([linear(z, w, b) for w,b in state["members"]]).mean(0)

def probabilities(x, base, state):
    strength = route_weight(x, state)[:,None]
    expert = (news_scores(x, state) / state["expert_temp"]).softmax(1)
    # Conservative transition to the specialist around the routing boundary.
    mixed = torch.lerp(base, expert, strength * state["mix"])
    adjusted = (mixed.clamp_min(1e-12).log() / state["temperature"]).softmax(1)
    return torch.where(strength > 0, adjusted, base)

def refine(state, text, image, logits, temperature):
    x = torch.cat([text, image], 1)
    use = route_weight(x, state) > 0
    if not use.any():
        return logits
    p = probabilities(x[use], (logits[use] / temperature).softmax(1), state)
    out = logits.clone()
    out[use] = p.clamp_min(1e-30).log() * temperature
    return out


def load_checked(path):
    import hashlib
    import io
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "532939341e04a9978e161a16fb70d7fe414da95536437e635706c69f7f936567":
        raise ValueError("Calibrated news weights failed verification")
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
