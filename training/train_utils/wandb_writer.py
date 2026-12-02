# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import atexit
import logging
from typing import Any, Dict, Optional, Union

import torch
import numpy as np
import wandb

from .distributed import get_machine_local_and_dist_rank


class WandbWriter:
    """A wrapper around wandb logging with distributed training support.
    Only writes from rank 0 in distributed settings to avoid conflicts.
    Automatically handles cleanup on exit.
    """
    def __init__(
        self,
        project: str,
        entity: Optional[str] = None,
        log_dir: Optional[str] = None,
        run_name: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self._writer = None
        _, self._rank = get_machine_local_and_dist_rank()
        self._log_dir = log_dir
        # Track last steps for different phases to ensure monotonically increasing steps
        self._last_steps = {'train': 0, 'val': 0}
        if self._rank == 0:
            logging.info(f"wandb run instantiated. Project: {project}, Entity: {entity}, Dir: {log_dir}")
            self._writer = wandb.init(
                project=project,
                entity=entity,
                dir=log_dir,
                name=run_name,
                **kwargs,
            )
        else:
            logging.debug(f"Not logging on this process because rank {self._rank} != 0")
        atexit.register(self.close)

    @property
    def writer(self):
        return self._writer

    @property
    def path(self) -> str:
        return self._log_dir

    def flush(self) -> None:
        # wandb logs are flushed automatically, but we keep this for compatibility
        pass

    def close(self) -> None:
        if self._writer:
            wandb.finish()
            self._writer = None

    def _get_phase_from_name(self, name: str) -> str:
        """Extract phase from metric name to determine which step counter to use."""
        if name.startswith('Values/val/') or name.startswith('Epoch/val/') or name.startswith('Visuals/val/'):
            return 'val'
        else:
            return 'train'

    def _ensure_monotonic_step(self, step: int, phase: str) -> int:
        """Ensure step is monotonically increasing for the given phase."""
        if step < self._last_steps[phase]:
            logging.warning(f"Attempting to log to step {step} which is less than the current step {self._last_steps[phase]} for phase {phase}. Using current step + 1.")
            step = self._last_steps[phase] + 1
        self._last_steps[phase] = step
        return step

    def log_dict(self, payload: Dict[str, Any], step: int) -> None:
        if not self._writer:
            return
        # For dict logging, we need to determine phase from the keys
        # Assume train phase if we can't determine from keys
        phase = 'train'
        for key in payload.keys():
            if key.startswith('Values/val/') or key.startswith('Epoch/val/') or key.startswith('Visuals/val/'):
                phase = 'val'
                break
        
        step = self._ensure_monotonic_step(step, phase)
        wandb.log(payload, step=step)

    def log(self, name: str, data: Any, step: int) -> None:
        if not self._writer:
            return
        phase = self._get_phase_from_name(name)
        step = self._ensure_monotonic_step(step, phase)
        # wandb.log expects a dict
        wandb.log({name: data}, step=step)

    def log_visuals(
        self,
        name: str,
        data: Union[torch.Tensor, np.ndarray, Any],
        step: int,
        fps: int = 4
    ) -> None:
        if not self._writer:
            return
        phase = self._get_phase_from_name(name)
        step = self._ensure_monotonic_step(step, phase)
        # Accept torch.Tensor or np.ndarray
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        if data.ndim == 3:
            # Image: [C, H, W] or [H, W, C]
            if data.shape[0] in [1, 3]:
                # [C, H, W] -> [H, W, C]
                img = np.transpose(data, (1, 2, 0))
            else:
                img = data
            wandb.log({name: [wandb.Image(img)]}, step=step)
        elif data.ndim == 4:
            # Video: [T, C, H, W] or [N, C, H, W]
            # wandb.Video expects [N, C, H, W] or [N, H, W, C]
            if data.shape[1] in [1, 3]:
                # [T, C, H, W] -> [T, H, W, C]
                video = np.transpose(data, (0, 2, 3, 1))
            else:
                video = data
            wandb.log({name: wandb.Video(video, fps=fps, format="mp4")}, step=step)
        elif data.ndim == 5:
            # Video: [N, T, C, H, W]
            # Flatten N and T
            N, T, C, H, W = data.shape
            video = data.reshape(N * T, C, H, W)
            video = np.transpose(video, (0, 2, 3, 1))
            wandb.log({name: wandb.Video(video, fps=fps, format="mp4")}, step=step)
        else:
            raise ValueError(
                f"Unsupported data dimensions: {data.ndim}. "
                "Expected 3D for images or 4D/5D for videos."
            )
