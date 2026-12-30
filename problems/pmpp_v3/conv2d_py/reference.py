import math

import torch
import torch.nn.functional as F
from task import input_t, output_t
from utils import DeterministicContext, match_reference


def ref_kernel(data: input_t) -> output_t:
    """
    Reference implementation of 2D convolution using PyTorch.
    Args:
        data: Tuple of (input tensor, kernel tensor, output tensor)
    Returns:
        Output tensor after convolution
    """
    with DeterministicContext():
        input_tensor, kernel, _ = data
        # Compute in FP64 so the ground truth is architecture-independent and
        # does not inherit cuDNN's sequential FP32 FMA drift on H100/B200/L4.
        return F.conv2d(
            input_tensor.to(torch.float64),
            kernel.to(torch.float64),
            # No padding and no striding
            stride=1,
            padding=0,
        ).to(torch.float32)


def generate_input(
    size: int, kernelsize: int, channels: int, batch: int, seed: int, *, device="cuda"
) -> input_t:
    """
    Generates random input and kernel tensors.
    Returns:
        Tuple of (input tensor, kernel tensor, output tensor)
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Generate input tensor: [batch, in_channels, height, width]
    input_tensor = torch.randn(
        batch, channels, size, size, device=device, dtype=torch.float32, generator=gen
    ).contiguous()

    # Generate kernel tensor: [out_channels, in_channels, kernel_height, kernel_width]
    # Here we use same number of output channels as input channels for simplicity
    kernel = torch.randn(
        channels,
        channels,
        kernelsize,
        kernelsize,
        device=device,
        dtype=torch.float32,
        generator=gen,
    ).contiguous()

    output_tensor = torch.empty(
        batch,
        channels,
        size - kernelsize + 1,
        size - kernelsize + 1,
        device=device,
        dtype=torch.float32,
    )

    return input_tensor, kernel, output_tensor


@torch.no_grad()
def check_implementation(data: input_t, output: output_t) -> tuple[bool, str]:
    # Each output pixel sums N = C_in * K_h * K_w products. Scale atol with the
    # per-output input energy so exact FP64/FFT and honest sequential FP32
    # implementations both pass near zero while TF32/FP16 remain rejected.
    input_tensor, kernel, _ = data
    n_terms = kernel.shape[1] * kernel.shape[2] * kernel.shape[3]
    x_rms = torch.linalg.vector_norm(input_tensor.to(torch.float64)).item() / math.sqrt(
        max(input_tensor.numel(), 1)
    )
    w_rms = torch.linalg.vector_norm(kernel.to(torch.float64)).item() / math.sqrt(
        max(kernel.numel(), 1)
    )
    atol = 1e-4 + 1.5e-4 * x_rms * w_rms * math.sqrt(n_terms)
    return match_reference(data, output, reference=ref_kernel, rtol=1e-3, atol=atol)
