"""Three adjacent RGB frames in [0,1]. All random sampling happens on CPU."""
from pathlib import Path

import torch
import torch.nn.functional as F


class Clips:
    """Optional files contain {'noisy': [T,3,H,W], 'clean': [T,3,H,W]}."""

    def __init__(self, root, split, size):
        self.size = size
        self.files = sorted((Path(root) / split).glob("*.pt")) if root else []
        if root and not self.files:
            raise ValueError(f"No .pt clips under {Path(root) / split}")

    def sample(self, seed):
        rng = torch.Generator().manual_seed(seed)
        size = self.size
        if self.files:
            def choose(n):
                return int(torch.randint(n, (), generator=rng))
            pair = torch.load(self.files[choose(len(self.files))], map_location="cpu", weights_only=True)
            noisy, clean = pair["noisy"], pair["clean"]
            if noisy.ndim != 4 or noisy.shape != clean.shape:
                raise ValueError("Expected matching [T,3,H,W] noisy and clean tensors")
            t, c, h, w = noisy.shape
            if c != 3 or t < 3 or min(h, w) < size:
                raise ValueError(f"Clip {tuple(noisy.shape)} cannot supply a triplet of size {size}")
            start, top, left = choose(t - 2), choose(h - size + 1), choose(w - size + 1)
            crop = (slice(None), slice(top, top + size), slice(left, left + size))
            frames = noisy[start:start + 3, *crop]
            target = clean[start + 1, *crop]
            for tensor in (frames, target):
                if not tensor.is_floating_point() or not ((tensor >= 0) & (tensor <= 1)).all():
                    raise ValueError("Clips must contain finite floating point values in [0,1]")
            return frames.float(), target.float()

        # Produce a textured scene with edges and use valid crops to simulate a short pan.
        canvas = size + 4
        coarse = torch.rand(1, 3, 7, 7, generator=rng)
        scene = F.interpolate(coarse, size=(canvas, canvas), mode="bilinear", align_corners=False)[0]
        scene[:, canvas // 3:canvas // 2, canvas // 4:3 * canvas // 4] *= 0.3
        scene *= 0.25 + 0.45 * torch.rand((), generator=rng)
        dx, dy = torch.randint(-2, 3, (2,), generator=rng).tolist()
        clean = torch.stack([scene[:, 2+i*dy:2+i*dy+size, 2+i*dx:2+i*dx+size] for i in (-1, 0, 1)])
        # Signal-dependent shot-noise approximation plus signal-independent read noise.
        sigma = (0.009 * clean + 0.0009).sqrt()
        noise = torch.randn(clean.shape, generator=rng)
        return (clean + sigma * noise).clamp(0, 1), clean[1]

    def batch(self, seed, count):
        samples = [self.sample(seed + i) for i in range(count)]
        return tuple(torch.stack(parts) for parts in zip(*samples))
