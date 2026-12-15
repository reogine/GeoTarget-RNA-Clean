"""Dual-Geometry 2D Pairwise Duplex Encoder (Skewed Antiparallel Locus k=i+j + Cartesian Grid)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualGeometryDuplexBuilder(nn.Module):
    """Constructs Skewed Antiparallel Locus (k=i+j, [B,22,75,26]) and Cartesian ([B,19,50,26]) tensors."""

    def __init__(self, target_len: int = 50, mirna_len: int = 26):
        super().__init__()
        self.target_len = target_len
        self.mirna_len = mirna_len
        self.num_loci = target_len + mirna_len - 1  # K = 75

        k_grid = torch.arange(self.num_loci, dtype=torch.long).view(self.num_loci, 1).expand(self.num_loci, mirna_len)
        j_grid = torch.arange(mirna_len, dtype=torch.long).view(1, mirna_len).expand(self.num_loci, mirna_len)
        i_grid = k_grid - j_grid
        valid_mask = ((i_grid >= 0) & (i_grid < target_len)).float().view(1, 1, self.num_loci, mirna_len)
        i_clamped = i_grid.clamp(0, target_len - 1)
        self.register_buffer("i_clamped", i_clamped)
        self.register_buffer("valid_mask", valid_mask)

        t_pos_1d = torch.linspace(-1.0, 1.0, target_len)
        t_pos_cart = t_pos_1d.view(1, 1, target_len, 1).expand(1, 1, target_len, mirna_len).contiguous()
        t_pos_skew = t_pos_1d[i_clamped].view(1, 1, self.num_loci, mirna_len) * valid_mask
        self.register_buffer("t_pos_cart", t_pos_cart)
        self.register_buffer("t_pos_skew", t_pos_skew)

        seed_skew = torch.zeros((1, 1, self.num_loci, mirna_len), dtype=torch.float32)
        seed_skew[:, :, :, 1:8] = 1.0
        self.register_buffer("seed_skew", seed_skew)

        supp_skew = torch.zeros((1, 1, self.num_loci, mirna_len), dtype=torch.float32)
        supp_skew[:, :, :, 12:21] = 1.0
        self.register_buffer("supp_skew", supp_skew)

        seed_cart = torch.zeros((1, 1, target_len, mirna_len), dtype=torch.float32)
        seed_cart[:, :, :, 1:8] = 1.0
        self.register_buffer("seed_cart", seed_cart)

        supp_cart = torch.zeros((1, 1, target_len, mirna_len), dtype=torch.float32)
        supp_cart[:, :, :, 12:21] = 1.0
        self.register_buffer("supp_cart", supp_cart)

    def forward(
        self,
        t_tok: torch.Tensor,
        m_tok: torch.Tensor,
        stem_mask: torch.Tensor,
        training: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = t_tok.shape[0]
        t_oh = F.one_hot(t_tok.long().clamp(0, 4), num_classes=5)[..., :4].float()
        m_oh = F.one_hot(m_tok.long().clamp(0, 4), num_classes=5)[..., :4].float()
        open_1nt = (1.0 - stem_mask).clamp(0.0, 1.0)

        # A. Cartesian Grid [B, 19, 50, 26]
        t_A_c, t_C_c, t_G_c, t_U_c = t_oh[..., 0:1], t_oh[..., 1:2], t_oh[..., 2:3], t_oh[..., 3:4]
        m_A_c, m_C_c, m_G_c, m_U_c = (
            m_oh[..., 0].unsqueeze(1),
            m_oh[..., 1].unsqueeze(1),
            m_oh[..., 2].unsqueeze(1),
            m_oh[..., 3].unsqueeze(1),
        )

        c_GC = (t_G_c * m_C_c + t_C_c * m_G_c).unsqueeze(1)
        c_AU = (t_A_c * m_U_c + t_U_c * m_A_c).unsqueeze(1)
        c_GU = (t_G_c * m_U_c + t_U_c * m_G_c).unsqueeze(1)
        c_WC = c_GC + c_AU
        c_thermo = 1.5 * c_GC + 1.0 * c_AU + 0.5 * c_GU

        w_up = F.pad(c_thermo[:, :, :-1, 1:], (0, 1, 1, 0))
        w_dn = F.pad(c_thermo[:, :, 1:, :-1], (1, 0, 0, 1))
        c_stack_up = c_thermo * w_up
        c_stack_dn = c_thermo * w_dn
        c_open = open_1nt.view(bsz, 1, self.target_len, 1).expand(bsz, 1, self.target_len, self.mirna_len)

        t_grid_c = t_oh.permute(0, 2, 1).unsqueeze(-1).expand(bsz, 4, self.target_len, self.mirna_len)
        m_grid_c = m_oh.permute(0, 2, 1).unsqueeze(2).expand(bsz, 4, self.target_len, self.mirna_len)
        if training:
            t_grid_c = F.dropout2d(t_grid_c, p=0.18, training=True)
            m_grid_c = F.dropout2d(m_grid_c, p=0.18, training=True)

        cart_grid = torch.cat(
            [
                t_grid_c,
                m_grid_c,
                c_open,
                c_WC,
                c_GC,
                c_AU,
                c_GU,
                c_thermo,
                c_stack_up,
                c_stack_dn,
                self.seed_cart.expand(bsz, -1, -1, -1),
                self.supp_cart.expand(bsz, -1, -1, -1),
                self.t_pos_cart.expand(bsz, -1, -1, -1),
            ],
            dim=1,
        )

        # B. Skewed Antiparallel Locus Grid [B, 22, 75, 26]
        t_skew = t_oh[:, self.i_clamped, :].permute(0, 3, 1, 2) * self.valid_mask
        m_skew = m_oh.permute(0, 2, 1).unsqueeze(2).expand(bsz, 4, self.num_loci, self.mirna_len) * self.valid_mask
        open_skew = open_1nt[:, self.i_clamped].unsqueeze(1) * self.valid_mask

        t_A, t_C, t_G, t_U = t_skew[:, 0:1], t_skew[:, 1:2], t_skew[:, 2:3], t_skew[:, 3:4]
        m_A, m_C, m_G, m_U = m_skew[:, 0:1], m_skew[:, 1:2], m_skew[:, 2:3], m_skew[:, 3:4]

        pair_GC = (t_G * m_C + t_C * m_G) * self.valid_mask
        pair_AU = (t_A * m_U + t_U * m_A) * self.valid_mask
        pair_GU = (t_G * m_U + t_U * m_G) * self.valid_mask
        pair_WC = pair_GC + pair_AU

        thermo_w = (1.5 * pair_GC + 1.0 * pair_AU + 0.5 * pair_GU) * self.valid_mask
        acc_thermo = thermo_w * (0.3 + 0.7 * open_skew)

        w_left = F.pad(thermo_w[:, :, :, :-1], (1, 0, 0, 0))
        w_right = F.pad(thermo_w[:, :, :, 1:], (0, 1, 0, 0))
        stack_contig = thermo_w * (w_left + w_right) * 0.5

        w_bt_1 = F.pad(thermo_w[:, :, :-1, :-1], (1, 0, 1, 0))
        w_bt_2 = F.pad(thermo_w[:, :, 1:, 1:], (0, 1, 0, 1))
        bulge_target = thermo_w * torch.maximum(w_bt_1, w_bt_2)

        w_bm_1 = F.pad(thermo_w[:, :, 1:, :-1], (1, 0, 0, 1))
        w_bm_2 = F.pad(thermo_w[:, :, :-1, 1:], (0, 1, 1, 0))
        bulge_mirna = thermo_w * torch.maximum(w_bm_1, w_bm_2)

        if training:
            t_skew_in = F.dropout2d(t_skew, p=0.20, training=True)
            m_skew_in = F.dropout2d(m_skew, p=0.20, training=True)
        else:
            t_skew_in, m_skew_in = t_skew, m_skew

        skew_grid = torch.cat(
            [
                t_skew_in,
                m_skew_in,
                open_skew,
                pair_WC,
                pair_GC,
                pair_AU,
                pair_GU,
                thermo_w,
                acc_thermo,
                stack_contig,
                bulge_target,
                bulge_mirna,
                self.seed_skew.expand(bsz, -1, -1, -1) * self.valid_mask,
                self.supp_skew.expand(bsz, -1, -1, -1) * self.valid_mask,
                self.t_pos_skew.expand(bsz, -1, -1, -1),
                self.valid_mask.expand(bsz, -1, -1, -1),
            ],
            dim=1,
        )

        return skew_grid, cart_grid


class SEResBlock2D(nn.Module):
    """Squeeze-and-Excitation 2D Residual Convolutional Block."""

    def __init__(self, channels: int, dropout: float = 0.12):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout2d(dropout)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(8, channels // 4), kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(max(8, channels // 4), channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = h * self.se(h)
        return F.silu(x + h)


class DuplexEncoder(nn.Module):
    """Shared 256D Dual-Geometry Duplex Backbone."""

    def __init__(self, dropout: float = 0.25):
        super().__init__()
        self.dual_builder = DualGeometryDuplexBuilder(target_len=50, mirna_len=26)

        self.skew_stem = nn.Sequential(
            nn.Conv2d(22, 64, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            SEResBlock2D(64, dropout=0.10),
        )
        self.locus_scanner = nn.Sequential(
            nn.Conv1d(192, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=5, dilation=2, padding=4, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
        )
        self.skew_stage2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            SEResBlock2D(128, dropout=0.15),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            SEResBlock2D(128, dropout=0.15),
        )

        self.cart_stem = nn.Sequential(
            nn.Conv2d(19, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            SEResBlock2D(48, dropout=0.10),
        )
        self.cart_stage2 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            SEResBlock2D(96, dropout=0.15),
        )

        self.mirna_profile_conv = nn.Sequential(
            nn.Conv1d(224, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
        )

        self.duplex_proj = nn.Sequential(
            nn.Linear(1088, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, t_tok: torch.Tensor, m_tok: torch.Tensor, stem_mask: torch.Tensor) -> torch.Tensor:
        skew_grid, cart_grid = self.dual_builder(t_tok, m_tok, stem_mask, training=self.training)
        s1 = self.skew_stem(skew_grid)
        c1 = self.cart_stem(cart_grid)

        m_feat = torch.cat([s1.amax(dim=2), s1.mean(dim=2), c1.amax(dim=2), c1.mean(dim=2)], dim=1)
        m_prof = self.mirna_profile_conv(m_feat)
        m_seed_cleft = m_prof[:, :, 1:8].amax(dim=2)
        m_global = torch.cat([m_prof.amax(dim=2), m_prof.mean(dim=2)], dim=1)

        loc_seed = s1[:, :, :, 0:9].amax(dim=3)
        loc_supp = s1[:, :, :, 11:22].amax(dim=3)
        loc_mean = s1.mean(dim=3)
        loc_feat = self.locus_scanner(torch.cat([loc_seed, loc_supp, loc_mean], dim=1))
        loc_global = torch.cat([loc_feat.amax(dim=2), loc_feat.mean(dim=2)], dim=1)

        s2 = self.skew_stage2(s1)
        s2_global = torch.cat([s2.amax(dim=(2, 3)), s2.mean(dim=(2, 3))], dim=1)

        c2 = self.cart_stage2(c1)
        c2_global = torch.cat([c2.amax(dim=(2, 3)), c2.mean(dim=(2, 3))], dim=1)

        return self.duplex_proj(torch.cat([s2_global, loc_global, c2_global, m_global, m_seed_cleft], dim=1))
