import torch


def temporal_fusion(frames, weights):
    """Three frame views and broadcast weights. Autograd supplies both derivatives."""
    prev, center, nxt = frames.unbind(1)
    a, b, c = weights.unsqueeze(2).unbind(1)
    partial = torch.addcmul(prev * a, center, b)
    return torch.addcmul(partial, nxt, c)
