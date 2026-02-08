"""Pruning-compatible C2f_v2 module for YOLOv8.

The standard C2f module in YOLOv8 uses chunk operations on a single convolution
output, which makes structural pruning difficult. C2f_v2 replaces this with two
explicit convolutions (cv0 and cv1), enabling clean channel-level pruning through
the dependency graph.

Reference: https://github.com/VainF/Torch-Pruning/issues/147
"""

import torch
import torch.nn as nn
from ultralytics.nn.modules import C2f, Conv, Bottleneck


class C2f_v2(nn.Module):
    """CSP Bottleneck with 2 separate convolutions (pruning-compatible variant).

    Unlike the original C2f which chunks cv1 output into two halves, this module
    uses cv0 and cv1 as independent convolutions. This makes each branch
    independently prunable via structural pruning tools.

    Args:
        c1: Input channels.
        c2: Output channels.
        n: Number of Bottleneck repeats. Default: 1.
        shortcut: Use residual connections in bottlenecks. Default: False.
        g: Groups for bottleneck convolutions. Default: 1.
        e: Expansion ratio for hidden channels. Default: 0.5.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ) -> None:
        super().__init__()
        self.c = int(c2 * e)
        self.cv0 = Conv(c1, self.c, 1, 1)
        self.cv1 = Conv(c1, self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using two separate initial convolutions."""
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


def infer_shortcut(bottleneck: Bottleneck) -> bool:
    """Determine if a Bottleneck uses a residual shortcut.

    Args:
        bottleneck: A YOLO Bottleneck module.

    Returns:
        True if the bottleneck has a residual (add) connection.
    """
    c1 = bottleneck.cv1.conv.in_channels
    c2 = bottleneck.cv2.conv.out_channels
    return c1 == c2 and hasattr(bottleneck, "add") and bottleneck.add


def transfer_weights(c2f: C2f, c2f_v2: C2f_v2) -> None:
    """Transfer weights from a standard C2f module to a C2f_v2 module.

    The original C2f has a single cv1 convolution whose output is chunked.
    This function splits those weights across cv0 and cv1 in C2f_v2 by
    dividing the output channels in half.

    Args:
        c2f: Source C2f module (original).
        c2f_v2: Target C2f_v2 module (pruning-compatible).
    """
    c2f_v2.cv2 = c2f.cv2
    c2f_v2.m = c2f.m

    state_dict = c2f.state_dict()
    state_dict_v2 = c2f_v2.state_dict()

    # Split cv1 conv weights into cv0 and cv1
    old_weight = state_dict["cv1.conv.weight"]
    half_channels = old_weight.shape[0] // 2
    state_dict_v2["cv0.conv.weight"] = old_weight[:half_channels]
    state_dict_v2["cv1.conv.weight"] = old_weight[half_channels:]

    # Split cv1 batch norm parameters
    for bn_key in ["weight", "bias", "running_mean", "running_var"]:
        old_bn = state_dict[f"cv1.bn.{bn_key}"]
        state_dict_v2[f"cv0.bn.{bn_key}"] = old_bn[:half_channels]
        state_dict_v2[f"cv1.bn.{bn_key}"] = old_bn[half_channels:]

    # Transfer all other weights unchanged
    for key in state_dict:
        if not key.startswith("cv1."):
            state_dict_v2[key] = state_dict[key]

    # Transfer non-method, non-private attributes
    for attr_name in dir(c2f):
        attr_value = getattr(c2f, attr_name)
        if not callable(attr_value) and "_" not in attr_name:
            setattr(c2f_v2, attr_name, attr_value)

    c2f_v2.load_state_dict(state_dict_v2)


def replace_c2f_with_c2f_v2(module: nn.Module) -> None:
    """Recursively replace all C2f modules with pruning-compatible C2f_v2.

    This modifies the model in-place by swapping every C2f module for a C2f_v2
    with transferred weights.

    Args:
        module: Root module to traverse (typically ``model.model``).
    """
    for name, child_module in module.named_children():
        if isinstance(child_module, C2f):
            shortcut = infer_shortcut(child_module.m[0])
            c2f_v2 = C2f_v2(
                child_module.cv1.conv.in_channels,
                child_module.cv2.conv.out_channels,
                n=len(child_module.m),
                shortcut=shortcut,
                g=child_module.m[0].cv2.conv.groups,
                e=child_module.c / child_module.cv2.conv.out_channels,
            )
            transfer_weights(child_module, c2f_v2)
            setattr(module, name, c2f_v2)
        else:
            replace_c2f_with_c2f_v2(child_module)
