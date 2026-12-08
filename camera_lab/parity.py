"""Replay one portable, fixed FP32 training step. Exit nonzero on any mismatch."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import Clips
from .device import setup
from .model import Denoiser, reference


def fixture():
    torch.manual_seed(213)
    frames, target = Clips(None, "train", 19).batch(91, 2)
    return dict(weights=Denoiser(reference).state_dict(), frames=frames, target=target)


def replay(case, device, fusion):
    model = Denoiser(fusion).to(device)
    model.load_state_dict(case["weights"])
    frames = case["frames"].to(device).detach().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
    prediction = model(frames)
    loss = F.mse_loss(prediction, case["target"].to(device))
    loss.backward()
    result = {"prediction": prediction.detach(), "loss": loss.detach(), "input_grad": frames.grad}
    for name, p in model.named_parameters():
        result["grad/" + name] = p.grad.detach()
    opt.step()
    for name, p in model.named_parameters():
        result["delta/" + name] = p.detach() - case["weights"][name].to(device)
    return {k: v.cpu() for k, v in result.items()}


def compare(left, right, atol, rtol):
    if left.keys() != right.keys():
        raise ValueError("Capture keys differ")
    failed = []
    for key in left:
        a, b = left[key], right[key]
        try:
            torch.testing.assert_close(a, b, atol=atol, rtol=rtol, equal_nan=False)
        except AssertionError:
            failed.append(key)
        print(f"{key:28} max_abs={(a-b).abs().max().item():.3g}")
    if failed:
        raise SystemExit("Mismatch: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("fixture").add_argument("out", type=Path)
    run = actions.add_parser("replay")
    run.add_argument("kind", choices=("cpu", "cuda", "npu"))
    run.add_argument("fixture", type=Path)
    run.add_argument("out", type=Path)
    comp = actions.add_parser("compare")
    comp.add_argument("left", type=Path)
    comp.add_argument("right", type=Path)
    comp.add_argument("--atol", type=float, default=1e-5)
    comp.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    if args.action == "fixture":
        torch.save(fixture(), args.out)
    elif args.action == "replay":
        device, fusion, _ = setup(args.kind)
        torch.save(replay(load(args.fixture), device, fusion), args.out)
    else:
        compare(load(args.left), load(args.right), args.atol, args.rtol)


if __name__ == "__main__":
    main()
