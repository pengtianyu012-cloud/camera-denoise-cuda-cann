"""Fixed three-frame RGB fusion. Each lane owns a pixel and all its channels."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(X, W, Y, AREA: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(1)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for c in tl.static_range(3):
        value = tl.full((BLOCK,), 0, tl.float32)
        for t in tl.static_range(3):
            x = tl.load(X + ((n * 3 + t) * 3 + c) * AREA + p, p < AREA, 0)
            w = tl.load(W + (n * 3 + t) * AREA + p, p < AREA, 0)
            value += x * w
        tl.store(Y + (n * 3 + c) * AREA + p, value, p < AREA)


@triton.jit
def _backward(X, W, DY, DX, DW, AREA: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(1)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for t in tl.static_range(3):
        wi = (n * 3 + t) * AREA + p
        w = tl.load(W + wi, p < AREA, 0)
        dw = tl.full((BLOCK,), 0, tl.float32)
        for c in tl.static_range(3):
            xi = ((n * 3 + t) * 3 + c) * AREA + p
            dy = tl.load(DY + (n * 3 + c) * AREA + p, p < AREA, 0)
            x = tl.load(X + xi, p < AREA, 0)
            tl.store(DX + xi, dy * w, p < AREA)
            dw += dy * x
        tl.store(DW + wi, dw, p < AREA)


class _Fusion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, frames, weights):
        n, t, c, h, w = frames.shape
        if (t, c) != (3, 3) or weights.shape != (n, t, h, w):
            raise ValueError("Fusion expects [N,3,3,H,W] frames and [N,3,H,W] weights")
        if frames.dtype != torch.float32 or weights.dtype != torch.float32 or frames.device != weights.device:
            raise ValueError("Fusion expects float32 inputs on the same device")
        frames, weights = frames.contiguous(), weights.contiguous()
        out = frames.new_empty((n, c, h, w))
        ctx.grid = (triton.cdiv(h * w, 256), n)
        ctx.save_for_backward(frames, weights)
        _forward[ctx.grid](frames, weights, out, h * w, 256)
        return out

    @staticmethod
    def backward(ctx, grad):
        frames, weights = ctx.saved_tensors
        dx, dw = torch.empty_like(frames), torch.empty_like(weights)
        _backward[ctx.grid](frames, weights, grad.contiguous(), dx, dw, grad.shape[-2] * grad.shape[-1], 256)
        return dx, dw


temporal_fusion = _Fusion.apply
