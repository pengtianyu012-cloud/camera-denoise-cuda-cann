"""Capture the single-device steady-state training timeline on a resident batch."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import Clips
from .device import setup
from .model import Denoiser


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("cuda", "npu"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fusion", choices=("native", "reference"), default="native")
    parser.add_argument("--batch", default=4, type=int)
    parser.add_argument("--size", default=128, type=int)
    args = parser.parse_args()
    device, fuse, runtime = setup(args.kind, portable=args.fusion == "reference")
    torch.manual_seed(17)
    model = Denoiser(fuse).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
    frames, target = (x.to(device) for x in Clips(None, "train", args.size).batch(17, args.batch))

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(frames), target)
        loss.backward()
        optimizer.step()

    for _ in range(5):
        train_step()
    runtime.synchronize()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.kind == "npu":
        from torch_npu import profiler
        activities = [profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]
    else:
        from torch import profiler
        activities = [profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA]
    with profiler.profile(activities=activities,
                          on_trace_ready=profiler.tensorboard_trace_handler(str(args.out))) as trace:
        for _ in range(3):
            train_step()
            trace.step()
        runtime.synchronize()


if __name__ == "__main__":
    main()
