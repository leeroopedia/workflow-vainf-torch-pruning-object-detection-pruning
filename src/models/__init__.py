"""Model loading and architecture adaptation for pruning-compatible YOLO models."""

from .c2f_v2 import C2f_v2, replace_c2f_with_c2f_v2, transfer_weights, infer_shortcut
from .loader import load_yolo_model

__all__ = [
    "C2f_v2",
    "replace_c2f_with_c2f_v2",
    "transfer_weights",
    "infer_shortcut",
    "load_yolo_model",
]
