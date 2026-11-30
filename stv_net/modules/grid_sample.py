# stv_net/modules/grid_sample.py
"""
SpaceTeknopoliVision - Hardware-Safe Grid Sampling for Apple Silicon (MPS), CUDA, and CPU.
Solves PyTorch's missing 'aten::grid_sampler_2d_backward' kernel on macOS MPS devices
by seamlessly routing the backward gradient calculation for sampled locations through CPU,
while preserving 100% native execution speed on CUDA and CPU.
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch
import torch.nn.functional as F


class _SafeGridSampleFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, grid, mode, padding_mode, align_corners):
        ctx.mode = mode
        ctx.padding_mode = padding_mode
        ctx.align_corners = align_corners
        ctx.save_for_backward(input, grid)
        return F.grid_sample(
            input, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners
        )

    @staticmethod
    def backward(ctx, grad_output):
        input, grid = ctx.saved_tensors
        mode_enum = 0 if ctx.mode == "bilinear" else (1 if ctx.mode == "nearest" else 2)
        pad_enum = 0 if ctx.padding_mode == "zeros" else (1 if ctx.padding_mode == "border" else 2)

        output_mask = (input.requires_grad, grid.requires_grad)

        if grad_output.device.type == "mps":
            # Perform direct C++ ATen backward on CPU without creating autograd computation graphs
            grad_out_cpu = grad_output.contiguous().to("cpu")
            input_cpu = input.contiguous().to("cpu")
            grid_cpu = grid.contiguous().to("cpu")

            grad_input_cpu, grad_grid_cpu = torch.ops.aten.grid_sampler_2d_backward(
                grad_out_cpu,
                input_cpu,
                grid_cpu,
                mode_enum,
                pad_enum,
                ctx.align_corners,
                output_mask,
            )

            grad_input = grad_input_cpu.to(grad_output.device) if input.requires_grad and grad_input_cpu is not None else None
            grad_grid = grad_grid_cpu.to(grad_output.device) if grid.requires_grad and grad_grid_cpu is not None else None
            del grad_out_cpu, input_cpu, grid_cpu, grad_input_cpu, grad_grid_cpu
            return grad_input, grad_grid, None, None, None
        else:
            grad_input, grad_grid = torch.ops.aten.grid_sampler_2d_backward(
                grad_output.contiguous(),
                input.contiguous(),
                grid.contiguous(),
                mode_enum,
                pad_enum,
                ctx.align_corners,
                output_mask,
            )
            return grad_input, grad_grid, None, None, None


def safe_grid_sample(
    input: torch.Tensor,
    grid: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> torch.Tensor:
    """
    Hardware-Safe Grid Sample:
    - On Apple Silicon MPS: Uses SafeGridSampleFunction to avoid aten::grid_sampler_2d_backward crash.
    - On CUDA / CPU: Dispatches directly to torch.nn.functional.grid_sample for native performance.
    """
    if input.device.type == "mps":
        return _SafeGridSampleFunction.apply(input, grid, mode, padding_mode, align_corners)
    return F.grid_sample(
        input, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners
    )
