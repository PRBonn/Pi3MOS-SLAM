import torch
import torch.nn.functional as F

from dataclasses import dataclass
from train_utils.general import check_and_fix_inf_nan


@dataclass(eq=False)
class MultitaskLoss(torch.nn.Module):
    """
    Multi-task loss module that combines different loss types for motion aware PI3.
    
    Supports:
    - Camera loss TODO 
    - Point loss  TODO
    - Confidience loss TODO
    - Dynamic mask loss
    """

    def __init__(self, camera=None, depth=None, point=None, conf=None, dynamic=None, **kwargs):
        super().__init__()
        # Loss configuration dictionaries for each task
        self.camera = camera
        self.point = point
        self.conf = conf
        self.dynamic = dynamic

    def forward(self, predictions, batch) -> torch.Tensor:
        """
        Compute the total multi-task loss.
        
        Args:
            predictions: Dict containing model predictions for different tasks
            batch: Dict containing ground truth data and dynamic masks
            
        Returns:
            Dict containing individual losses and total objective
        """
        total_loss = 0
        loss_dict = {}

        if self.camera is not None:
            camera_loss_dict = compute_camera_loss(predictions, batch, **self.camera)
            # loss_dict.update(camera_loss_dict)

        if self.point is not None:
            point_loss_dict = compute_point_loss(predictions, batch, **self.point)
            # loss_dict.update(point_loss_dict)

        if self.conf is not None:
            conf_loss_dict = compute_conf_loss(predictions, batch, **self.conf)
            # loss_dict.update(dynamic_loss_dict)
        
        if self.dynamic is not None:
            dynamic_loss_dict = compute_dynamic_loss(predictions, batch, **self.dynamic)
            dynamic_loss = dynamic_loss_dict["loss_dynamic"]
            total_loss = total_loss + dynamic_loss
            loss_dict.update(dynamic_loss_dict)

        loss_dict["loss_objective"] = total_loss
        return loss_dict


def compute_camera_loss(
    predictions,       # predictions dict
    batch,             # ground truth and mask batch dict
    **kwargs
):
    #TODO maybe need to realize it later.
    return 0


def compute_point_loss(
    predictions,       # predictions dict
    batch,             # ground truth and mask batch dict
    **kwargs
):
    #TODO maybe need to realize it later.
    return 0


def compute_conf_loss(
    predictions,       # predictions dict
    batch,             # ground truth and mask batch dict
    **kwargs
):
    #TODO maybe need to realize it later.
    return 0

def compute_dynamic_loss(
    predictions,       # predictions dict
    batch,             # ground truth and mask batch dict          
    **kwargs
):
    # Prefer logits if available; otherwise convert probabilities to logits safely
    if 'dynamic_logits' in predictions:
        logits = predictions['dynamic_logits']
        if logits.dim() == 5:
            logits = logits.squeeze(-3)  # Remove channel dimension to ensure [B, S, H, W]
    else:
        probs = predictions['dynamic_masks']
        if probs.dim() == 5:
            probs = probs.squeeze(-3)  # Remove channel dimension to ensure [B, S, H, W]
        # Convert probs to logits in float32 for stability, clamp with eps to avoid inf
        logits = torch.logit(probs.float(), eps=1e-6)

    gt_dynamic_mask = batch['dynamic_masks']
    # Ensure ground truth is 4D [B, S, H, W]
    if gt_dynamic_mask.dim() == 5:
        gt_dynamic_mask = gt_dynamic_mask.squeeze(-3)  # Remove channel dimension

    # Ensure target dtype is float and matches logits' device
    gt_dynamic_mask = gt_dynamic_mask.to(dtype=logits.dtype, device=logits.device)

    # BCE with logits (AMP-safe)
    loss_dynamic = F.binary_cross_entropy_with_logits(
        logits,
        gt_dynamic_mask,
        reduction='mean'
    )

    loss_dynamic = check_and_fix_inf_nan(loss_dynamic, "loss_dynamic")

    return {"loss_dynamic":loss_dynamic}