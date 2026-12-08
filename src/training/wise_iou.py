"""Wise-IoU v3 loss integration for Ultralytics YOLOv8 detection training."""

from __future__ import annotations

import math
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist


class WiseIoUV3Scaler:
    """Maintain the IoU-loss running mean and calculate the WIoU v3 gain."""

    def __init__(
        self,
        running_mean: torch.Tensor,
        momentum: float = 0.01,
        alpha: float = 1.9,
        delta: float = 3.0,
    ) -> None:
        if not 0.0 < momentum <= 1.0:
            raise ValueError("momentum must be in (0, 1]")
        if alpha <= 1.0 or delta <= 0.0:
            raise ValueError("alpha must be greater than 1 and delta must be positive")
        self.running_mean = running_mean
        self.momentum = momentum
        self.alpha = alpha
        self.delta = delta

    @torch.no_grad()
    def gain(self, iou_loss: torch.Tensor, update: bool) -> torch.Tensor:
        detached_loss = iou_loss.detach().float()
        if update:
            total = detached_loss.sum()
            count = torch.tensor(detached_loss.numel(), device=total.device, dtype=total.dtype)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(total, op=dist.ReduceOp.SUM)
                dist.all_reduce(count, op=dist.ReduceOp.SUM)

            rate = self.momentum * count.gt(0).to(dtype=total.dtype)
            batch_mean = total / count.clamp_min(1.0)
            self.running_mean.mul_(1.0 - rate).add_(batch_mean * rate)

        beta = detached_loss / self.running_mean.float().clamp_min(torch.finfo(torch.float32).eps)
        log_gain = (
            beta.clamp_min(torch.finfo(torch.float32).tiny).log()
            - math.log(self.delta)
            - (beta - self.delta) * math.log(self.alpha)
        )
        return log_gain.exp().to(dtype=iou_loss.dtype)


class WiseIoUV3BboxLoss(BboxLoss):
    """Replace CIoU regression with WIoU v1 distance attention and v3 focusing."""

    def __init__(self, reg_max: int, model: nn.Module) -> None:
        super().__init__(reg_max)
        self.model = model
        self.scaler = WiseIoUV3Scaler(model.wiou_iou_mean)

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fg_index = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg_index].sum(-1, keepdim=True)
        predicted = pred_bboxes[fg_index]
        target = target_bboxes[fg_index]

        iou_loss = 1.0 - bbox_iou(predicted, target, xywh=False, CIoU=False)
        pred_center = (predicted[..., :2] + predicted[..., 2:]) * 0.5
        target_center = (target[..., :2] + target[..., 2:]) * 0.5
        enclosing_min = torch.minimum(predicted[..., :2], target[..., :2])
        enclosing_max = torch.maximum(predicted[..., 2:], target[..., 2:])
        enclosing_size = (enclosing_max - enclosing_min).clamp_min(0.0)
        enclosing_diagonal = enclosing_size.square().sum(-1, keepdim=True).detach()
        center_distance = (pred_center - target_center).square().sum(-1, keepdim=True)
        distance_attention = torch.exp(
            center_distance / enclosing_diagonal.clamp_min(torch.finfo(predicted.dtype).eps)
        )
        gain = self.scaler.gain(iou_loss, update=self.model.training)
        loss_iou = ((iou_loss * distance_attention * gain) * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = (
                self.dfl_loss(pred_dist[fg_index].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_index])
                * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2] /= imgsz[1]
            pred_dist[..., 1::2] /= imgsz[0]
            loss_dfl = (
                F.l1_loss(pred_dist[fg_index], target_ltrb[fg_index], reduction="none")
                .mean(-1, keepdim=True)
                * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


class WiseIoUV3DetectionLoss(v8DetectionLoss):
    def __init__(self, model: nn.Module) -> None:
        super().__init__(model)
        detect_head = model.model[-1]
        self.bbox_loss = WiseIoUV3BboxLoss(detect_head.reg_max, model).to(self.device)


class WiseIoUV3DetectionModel(DetectionModel):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer("wiou_iou_mean", torch.ones((), dtype=torch.float32), persistent=True)

    def init_criterion(self) -> WiseIoUV3DetectionLoss:
        return WiseIoUV3DetectionLoss(self)


class WiseIoUV3DetectionTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            WiseIoUV3DetectionModel(
                cfg,
                nc=self.data["nc"],
                ch=self.data["channels"],
                verbose=verbose and RANK == -1,
            )
        )
        if weights:
            model.load(weights)
        return model
