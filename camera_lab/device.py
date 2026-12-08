import torch

from .model import reference


def setup(kind, local_rank=0, portable=False):
    if kind == "cpu":
        return torch.device("cpu"), reference, None
    if kind == "npu":
        import torch_npu  # registers the PyTorch device and HCCL process group
        from cann.fusion import temporal_fusion
    elif kind == "cuda":
        # These settings keep TF32 out of the FP32 parity baseline.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not portable:
            from cuda.fusion import temporal_fusion
    else:
        raise ValueError(f"Unsupported backend {kind}")
    runtime = getattr(torch, kind)
    if not runtime.is_available():
        raise RuntimeError(f"{kind} is unavailable; check the driver and framework image")
    device = torch.device(kind, local_rank)
    runtime.set_device(device)
    return device, reference if portable else temporal_fusion, runtime
