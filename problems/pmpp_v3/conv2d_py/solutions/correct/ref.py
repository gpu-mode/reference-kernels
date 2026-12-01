from task import input_t, output_t
from utils import DeterministicContext
import torch.nn.functional as F


def custom_kernel(data: input_t) -> output_t:
    input_tensor, kernel, output = data
    with DeterministicContext():
        output[...] = F.conv2d(input_tensor, kernel, stride=1, padding=0)
    return output
