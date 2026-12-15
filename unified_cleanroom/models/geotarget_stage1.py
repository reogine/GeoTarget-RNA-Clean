"""Stage 1 GeoTarget-NoGraph and clean structural ablation models."""
from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, global_mean_pool, global_max_pool

from unified_cleanroom.models.duplex import DuplexEncoder


class ModelEMA:
    """Exponential Moving Average wrapper for Stage 1 models."""

    def __init__(self, model: nn.Module, decay: float = 0.996):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


class NoGraphModel(nn.Module):
    """GeoTarget-NoGraph: Dual-Geometry 2D Duplex + Biophysical FiLM Modulation."""

    def __init__(self, physics_dim: int = 6, dropout: float = 0.25, aux_phys_dim: int = 30):
        super().__init__()
        self.physics_dim = physics_dim
        self.register_buffer("phys_mean", torch.zeros(1, physics_dim))
        self.register_buffer("phys_std", torch.ones(1, physics_dim))

        self.duplex = DuplexEncoder(dropout=dropout)

        self.physics_mlp = nn.Sequential(
            nn.Linear(physics_dim + 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.film_gen = nn.Linear(128, 256 * 2)

        self.latent_encoder = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.aux_physics_head = nn.Linear(256, aux_phys_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def encode_duplex(self, t_tok: torch.Tensor, m_tok: torch.Tensor, stem_mask: torch.Tensor) -> torch.Tensor:
        return self.duplex(t_tok, m_tok, stem_mask)

    def forward(
        self,
        t_tok: torch.Tensor,
        m_tok: torch.Tensor,
        stem_mask: torch.Tensor,
        physics: torch.Tensor,
        return_latent: bool = False,
    ):
        d_embed = self.encode_duplex(t_tok, m_tok, stem_mask)

        p_norm = (physics - self.phys_mean) / self.phys_std.clamp(min=1e-5)
        open_frac = 1.0 - stem_mask.mean(dim=1, keepdim=True)
        if self.physics_dim == 6:
            e_diff = p_norm[:, 4:5] - p_norm[:, 1:2]
        else:
            e_diff = p_norm[:, 6:7] - p_norm[:, 7:8]
        p_in = torch.cat([p_norm, open_frac, e_diff], dim=1)
        p_embed = self.physics_mlp(p_in)

        gamma, beta = self.film_gen(p_embed).chunk(2, dim=1)
        d_mod = d_embed * (1.0 + 0.2 * torch.tanh(gamma)) + 0.2 * beta

        h = self.latent_encoder(torch.cat([d_mod, p_embed], dim=1))
        logits = self.classifier(h).squeeze(-1)
        if return_latent:
            return logits, h, self.aux_physics_head(h)
        return logits


class DuplexOnlyModel(nn.Module):
    """Standalone Pure Dual-Geometry 2D Duplex Encoder (no graph, no physics)."""

    def __init__(self, dropout: float = 0.25):
        super().__init__()
        self.duplex = DuplexEncoder(dropout=dropout)
        self.latent_encoder = nn.Sequential(
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, t_tok: torch.Tensor, m_tok: torch.Tensor, stem_mask: torch.Tensor) -> torch.Tensor:
        d_embed = self.duplex(t_tok, m_tok, stem_mask)
        h = self.latent_encoder(d_embed)
        return self.classifier(h).squeeze(-1)


class NoPhysicsModel(nn.Module):
    """Dual-Geometry 2D Duplex + Graph Transformer (no 6D/30D physics branch)."""

    def __init__(self, node_in_dim: int = 64, hidden_dim: int = 128, num_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.conv1 = TransformerConv(node_in_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout, edge_dim=1)
        self.conv2 = TransformerConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout, edge_dim=1)
        self.conv3 = TransformerConv(hidden_dim, hidden_dim, heads=1, concat=False, dropout=dropout, edge_dim=1)
        self.graph_norm = nn.LayerNorm(hidden_dim * 2)

        self.duplex = DuplexEncoder(dropout=dropout)
        self.latent_encoder = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        t_tok: torch.Tensor,
        m_tok: torch.Tensor,
        stem_mask: torch.Tensor,
    ) -> torch.Tensor:
        g = F.elu(self.conv1(x, edge_index, edge_attr=edge_attr))
        g = F.elu(self.conv2(g, edge_index, edge_attr=edge_attr))
        g = self.conv3(g, edge_index, edge_attr=edge_attr)
        g_embed = self.graph_norm(torch.cat([global_mean_pool(g, batch), global_max_pool(g, batch)], dim=1))
        d_embed = self.duplex(t_tok, m_tok, stem_mask)
        h = self.latent_encoder(torch.cat([g_embed, d_embed], dim=1))
        return self.classifier(h).squeeze(-1)
