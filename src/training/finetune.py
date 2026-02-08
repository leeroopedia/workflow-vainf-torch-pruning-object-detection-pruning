"""Modified YOLO training functions for pruning-compatible fine-tuning.

Standard Ultralytics training saves model weights in half-precision and
re-loads model architecture from YAML. Neither works after structural pruning
because the architecture has changed. These modified functions:

1. Disable half-precision saving (preserve full-precision pruned weights).
2. Skip model re-creation (use the pruned model directly).
3. Load the best checkpoint after fine-tuning for continued iteration.

Reference: https://github.com/VainF/Torch-Pruning/issues/147
"""

import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Union

import torch
from ultralytics import YOLO, __version__
from ultralytics.nn.tasks import attempt_load_one_weight
from ultralytics.yolo.engine.model import TASK_MAP
from ultralytics.yolo.engine.trainer import BaseTrainer
from ultralytics.yolo.utils import yaml_load, LOGGER, RANK, DEFAULT_CFG_DICT, DEFAULT_CFG_KEYS
from ultralytics.yolo.utils.checks import check_yaml
from ultralytics.yolo.utils.torch_utils import de_parallel


def save_model_v2(self: BaseTrainer) -> None:
    """Save model checkpoint without half-precision conversion.

    The standard Ultralytics save converts weights to float16, which loses
    the precision needed for continued pruning iterations. This version
    keeps full float32 weights.
    """
    ckpt = {
        "epoch": self.epoch,
        "best_fitness": self.best_fitness,
        "model": deepcopy(de_parallel(self.model)),
        "ema": deepcopy(self.ema.ema),
        "updates": self.ema.updates,
        "optimizer": self.optimizer.state_dict(),
        "train_args": vars(self.args),
        "date": datetime.now().isoformat(),
        "version": __version__,
    }

    torch.save(ckpt, self.last)
    if self.best_fitness == self.fitness:
        torch.save(ckpt, self.best)
    if (
        self.epoch > 0
        and self.save_period > 0
        and self.epoch % self.save_period == 0
    ):
        torch.save(ckpt, self.wdir / f"epoch{self.epoch}.pt")
    del ckpt


def strip_optimizer_v2(
    f: Union[str, Path] = "best.pt", s: str = ""
) -> None:
    """Strip optimizer state from a checkpoint without half-precision conversion.

    Args:
        f: Path to the checkpoint file.
        s: Optional save-as path. If empty, overwrites the original.
    """
    x = torch.load(f, map_location=torch.device("cpu"))
    args = {**DEFAULT_CFG_DICT, **x["train_args"]}
    if x.get("ema"):
        x["model"] = x["ema"]
    for k in ("optimizer", "ema", "updates"):
        x[k] = None
    for p in x["model"].parameters():
        p.requires_grad = False
    x["train_args"] = {k: v for k, v in args.items() if k in DEFAULT_CFG_KEYS}
    torch.save(x, s or f)
    mb = os.path.getsize(s or f) / 1e6
    LOGGER.info(
        f"Optimizer stripped from {f},{f' saved as {s},' if s else ''} {mb:.1f}MB"
    )


def final_eval_v2(self: BaseTrainer) -> None:
    """Run final evaluation without half-precision weight conversion."""
    for f in self.last, self.best:
        if f.exists():
            strip_optimizer_v2(f)
            if f is self.best:
                LOGGER.info(f"\nValidating {f}...")
                self.metrics = self.validator(model=f)
                self.metrics.pop("fitness", None)
                self.run_callbacks("on_fit_epoch_end")


def train_v2(self: YOLO, pruning: bool = False, **kwargs) -> None:
    """Modified YOLO training that supports pruned model fine-tuning.

    When ``pruning=True``, this function:
    - Assigns the pruned model directly to the trainer (no YAML reload).
    - Replaces the save/eval functions with pruning-safe versions.
    - Loads the best checkpoint after training for the next iteration.

    Args:
        self: The YOLO model instance (bound method).
        pruning: If True, use pruning-compatible training mode.
        **kwargs: Ultralytics training configuration overrides.
    """
    self._check_is_pytorch_model()
    if self.session:
        if any(kwargs):
            LOGGER.warning(
                "WARNING: using HUB training arguments, ignoring local training arguments."
            )
        kwargs = self.session.train_args
    overrides = self.overrides.copy()
    overrides.update(kwargs)
    if kwargs.get("cfg"):
        LOGGER.info(
            f"cfg file passed. Overriding default params with {kwargs['cfg']}."
        )
        overrides = yaml_load(check_yaml(kwargs["cfg"]))
    overrides["mode"] = "train"
    if not overrides.get("data"):
        raise AttributeError(
            "Dataset required but missing, i.e. pass 'data=coco128.yaml'"
        )
    if overrides.get("resume"):
        overrides["resume"] = self.ckpt_path

    self.task = overrides.get("task") or self.task
    self.trainer = TASK_MAP[self.task][1](
        overrides=overrides, _callbacks=self.callbacks
    )

    if not pruning:
        if not overrides.get("resume"):
            self.trainer.model = self.trainer.get_model(
                weights=self.model if self.ckpt else None,
                cfg=self.model.yaml,
            )
            self.model = self.trainer.model
    else:
        self.trainer.pruning = True
        self.trainer.model = self.model
        self.trainer.save_model = save_model_v2.__get__(self.trainer)
        self.trainer.final_eval = final_eval_v2.__get__(self.trainer)

    self.trainer.hub_session = self.session
    self.trainer.train()

    if RANK in (-1, 0):
        self.model, _ = attempt_load_one_weight(str(self.trainer.best))
        self.overrides = self.model.args
        self.metrics = getattr(self.trainer.validator, "metrics", None)
