"""Distillation and supervised training losses for Stage 1."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TriLevelLUPILoss(nn.Module):
    """Tri-Level Privileged Distillation (LUPI) loss from 30D Teacher to 6D Student."""

    def __init__(self, temperature: float = 2.0):
        super().__init__()
        self.temperature = temperature
        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(
        self,
        s_logits: torch.Tensor,
        s_h: torch.Tensor,
        s_aux_p30: torch.Tensor,
        t_logits: torch.Tensor,
        t_h: torch.Tensor,
        p30_norm_target: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        loss_bce = self.bce(s_logits, y)
        temp = self.temperature
        soft_targets = torch.sigmoid(t_logits.detach().float() / temp)
        loss_kd_prob = (
            F.binary_cross_entropy_with_logits(s_logits.float() / temp, soft_targets)
            * (temp * temp)
        )
        loss_kd_mse = self.mse(s_logits.float(), t_logits.detach().float())
        loss_latent = (
            1.0 - F.cosine_similarity(s_h.float(), t_h.detach().float(), dim=-1).mean()
        ) + 0.25 * self.mse(s_h.float(), t_h.detach().float())
        loss_phys_rec = self.smooth_l1(s_aux_p30.float(), p30_norm_target.float())
        return (
            0.45 * loss_bce
            + 0.25 * loss_kd_prob
            + 0.10 * loss_kd_mse
            + 0.15 * loss_latent
            + 0.15 * loss_phys_rec
        )
