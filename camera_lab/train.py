import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from .data import Clips
from .device import setup
from .model import Denoiser


def evaluate(model, dataset, device, batch, batches):
    model.eval()
    errors = []
    with torch.no_grad():
        for i in range(batches):
            frames, target = (x.to(device) for x in dataset.batch(1_000_000_000 + i * batch, batch))
            predictions = model(frames).clamp(0, 1)
            estimates = (frames[:, 1], frames.mean(1), predictions)
            errors.append(torch.stack([F.mse_loss(x, target) for x in estimates]))
    mse = torch.stack(errors).mean(0).cpu().tolist()
    return {key: -10 * math.log10(max(v, 1e-12)) for key, v in
            zip(("noisy_psnr_db", "average_psnr_db", "model_psnr_db"), mse)}


def main(kind):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--batch", type=int, default=4, help="per rank")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fusion", choices=("native", "reference"), default="native")
    parser.add_argument("--bf16", action="store_true", help="BF16 autocast only during training")
    parser.add_argument("--resident-batch", action="store_true", help="throughput benchmark on one device batch")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.size, args.validation_batches) < 1 or not 0 <= args.warmup < args.steps:
        parser.error("positive sizes required and 0 <= warmup < steps")
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    device, fusion, runtime = setup(kind, local, args.fusion == "reference")
    if world > 1:
        backend = {"npu": "hccl", "cuda": "nccl", "cpu": "gloo"}[kind]
        dist.init_process_group(backend)
    try:
        train_data = Clips(args.data, "train", args.size)
        val_data = Clips(args.data, "val", args.size)
        torch.manual_seed(args.seed)
        model = Denoiser(fusion).to(device)
        wrapped = model
        if world > 1:
            wrapped = DistributedDataParallel(model, device_ids=None if kind == "cpu" else [local])
        optimizer = torch.optim.AdamW(wrapped.parameters(), lr=0.001, foreach=False)
        cached = None
        for step in range(args.steps):
            if step == args.warmup:
                if world > 1:
                    dist.barrier()
                if runtime:
                    runtime.synchronize()
                    runtime.reset_peak_memory_stats(device)
                start = time.perf_counter()
            if cached is None:
                first = args.seed + (step * world + rank) * args.batch
                frames, target = (x.to(device) for x in train_data.batch(first, args.batch))
                if args.resident_batch:
                    cached = (frames, target)
            else:
                frames, target = cached
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=kind, dtype=torch.bfloat16, enabled=args.bf16):
                prediction = wrapped(frames)
            loss = F.mse_loss(prediction.float(), target)
            loss.backward()
            optimizer.step()
        if runtime:
            runtime.synchronize()
        elapsed = time.perf_counter() - start
        stats = torch.tensor([elapsed, runtime.max_memory_allocated(device) / 2**20 if runtime else 0],
                             device=device, dtype=torch.float32)
        if world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        elapsed, peak_mib = stats.cpu().tolist()
        if rank == 0:
            metrics = evaluate(model, val_data, device, args.batch, args.validation_batches)
            metrics.update(backend=kind, torch_version=str(torch.__version__), world_size=world,
                           device_name=runtime.get_device_name(device) if runtime else "CPU",
                           precision="bf16" if args.bf16 else "fp32", fusion=args.fusion,
                           seed=args.seed, steps=args.steps, warmup=args.warmup, patch_size=args.size,
                           batch_per_rank=args.batch, data=str(args.data or "synthetic"),
                           resident_batch=args.resident_batch, last_rank0_loss=loss.item(),
                           train_samples_per_sec=(args.steps-args.warmup)*world*args.batch/elapsed,
                           peak_allocated_mib=peak_mib)
            if kind == "npu":
                import torch_npu
                metrics["torch_npu_version"] = str(torch_npu.__version__)
            if kind == "cuda":
                metrics["cuda_version"] = torch.version.cuda
            args.out.mkdir(parents=True, exist_ok=True)
            if not all(math.isfinite(v) for v in metrics.values() if isinstance(v, float)):
                raise RuntimeError("Non-finite training metrics")
            torch.save({name: value.cpu() for name, value in model.state_dict().items()}, args.out / "model.pt")
            report = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
            (args.out / "metrics.json").write_text(report + "\n")
            print(report)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main("cpu")
