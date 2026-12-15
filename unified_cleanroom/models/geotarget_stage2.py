"""Stage 2 GeoTarget-3UTR Repression Net and frozen Stage 1 / external miRBind2 loaders."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from unified_cleanroom.config import MIRBIND2_CKPT_PATH, PROJECT_ROOT, STAGE1_CKPT_DIR
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel

MIRBIND2_ROOT = PROJECT_ROOT / "GeneExpression_Repression_Experiment" / "external" / "miRBind_2.0"
MIRBIND2_V4_CKPT_PATH = MIRBIND2_ROOT / "models" / "gene_level_model_20260113_164412.pt"


class GeoTarget3UTRRepressionNet(nn.Module):
    """Transfer-Learned 3' UTR Repression Aggregator over Frozen Stage 1 Windows (454,781 params)."""

    def __init__(
        self,
        in_dim: int = 266,
        hidden_dim: int = 192,
        num_heads: int = 4,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.emb_norm = nn.LayerNorm(256)
        self.aux_norm = nn.LayerNorm(10)

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.conv_ctx1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False)
        self.conv_norm1 = nn.LayerNorm(hidden_dim)
        self.conv_ctx2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, bias=False)
        self.conv_norm2 = nn.LayerNorm(hidden_dim)
        self.ctx_drop = nn.Dropout(dropout)

        self.num_heads = num_heads
        self.attn_heads = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, num_heads),
        )
        self.head_mix = nn.Parameter(torch.ones(num_heads) / num_heads)
        self.attn_out_norm = nn.LayerNorm(hidden_dim)

        self.add_gate = nn.Linear(hidden_dim, 64)
        self.add_val = nn.Linear(hidden_dim, 64)
        self.add_norm = nn.LayerNorm(64)

        self.max_proj = nn.Linear(hidden_dim, 64)
        self.max_norm = nn.LayerNorm(64)

        fc_in = hidden_dim + 64 + 64 + 4
        self.head = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        x_win: torch.Tensor,
        mask: torch.Tensor,
        g_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_float = mask.unsqueeze(-1).float()
        x_normed = torch.cat(
            [self.emb_norm(x_win[..., :256]), self.aux_norm(x_win[..., 256:])],
            dim=-1,
        )
        h = self.in_proj(x_normed) * m_float

        c1 = self.conv_ctx1(h.transpose(1, 2)).transpose(1, 2)
        c1 = F.silu(self.conv_norm1(c1)) * m_float
        c2 = self.conv_ctx2(c1.transpose(1, 2)).transpose(1, 2)
        c2 = F.silu(self.conv_norm2(c2)) * m_float
        h = (h + self.ctx_drop(0.5 * (c1 + c2))) * m_float

        attn_logits = self.attn_heads(h).masked_fill(~mask.unsqueeze(-1), -1e9)
        attn_weights = F.softmax(attn_logits, dim=1)
        head_w = F.softmax(self.head_mix, dim=0).view(1, 1, -1)
        combined_attn = (attn_weights * head_w).sum(dim=-1)
        h_attn = self.attn_out_norm((h * combined_attn.unsqueeze(-1)).sum(dim=1))

        site_contrib = torch.sigmoid(self.add_gate(h)) * F.silu(self.add_val(h)) * m_float
        raw_sum = site_contrib.sum(dim=1)
        h_add = self.add_norm(torch.sign(raw_sum) * torch.log1p(raw_sum.abs()))

        h_max_in = self.max_proj(h).masked_fill(~mask.unsqueeze(-1), -1e9)
        h_max = self.max_norm(h_max_in.amax(dim=1))

        out = self.head(torch.cat([h_attn, h_add, h_max, g_feats], dim=-1)).squeeze(-1)
        return out, combined_attn


class Stage2WindowEncoder:
    """Frozen Stage 1 M2 encoders (NoGraphModel.encode_duplex + DuplexOnlyModel)."""

    def __init__(
        self,
        device: torch.device,
        nograph_ckpt: Path | None = None,
        duplex_ckpt: Path | None = None,
    ):
        self.device = device
        ng_path = nograph_ckpt or (STAGE1_CKPT_DIR / "nograph_student_lupi_6d_seed42.pt")
        dp_path = duplex_ckpt or (STAGE1_CKPT_DIR / "duplex_only_seed42.pt")

        self.nograph = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30)
        self.nograph.load_state_dict(torch.load(ng_path, map_location="cpu", weights_only=True))
        self.nograph.to(device).eval()
        for p in self.nograph.parameters():
            p.requires_grad_(False)

        self.duplex = DuplexOnlyModel(dropout=0.25)
        self.duplex.load_state_dict(torch.load(dp_path, map_location="cpu", weights_only=True))
        self.duplex.to(device).eval()
        for p in self.duplex.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_batch(
        self,
        t_tok: torch.Tensor,
        m_tok: torch.Tensor,
        stem_mask: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.bfloat16):
            d_emb = self.nograph.encode_duplex(t_tok, m_tok, stem_mask)
            z_dup = self.duplex(t_tok, m_tok, stem_mask)
        return d_emb.float().cpu().numpy(), z_dup.float().cpu().numpy()


def _ensure_mirbind2_paths() -> None:
    gene_dir = str(MIRBIND2_ROOT / "code" / "gene_level_model")
    pw_dir = str(MIRBIND2_ROOT / "code" / "pairwise_binding_site_model" / "shared")
    if gene_dir not in sys.path:
        sys.path.insert(0, gene_dir)
    if pw_dir not in sys.path:
        sys.path.insert(0, pw_dir)


def infer_num_heads_from_state_dict(state_dict: dict) -> int | None:
    """Infer attention head count from miRBind2 V4 state_dict without importing seaborn."""
    head_indices: list[int] = []
    for key in state_dict.keys():
        if "multi_head_attention.attention_heads." in key:
            parts = key.split(".")
            try:
                head_indices.append(int(parts[2]))
            except (ValueError, IndexError):
                continue
    return (max(head_indices) + 1) if head_indices else None


def infer_layer_norm_from_state_dict(state_dict: dict) -> bool:
    """Detect whether miRBind2 V4 checkpoint used LayerNorm."""
    indicators = (
        "conv_layer_norm.weight",
        "conv_layer_norm.bias",
        "multi_head_attention.layer_norm.weight",
        "multi_head_attention.output_layer_norm.weight",
    )
    for key in state_dict.keys():
        if any(ind in key for ind in indicators):
            return True
    return len([k for k in state_dict.keys() if k.startswith("fc.")]) > 6


def load_mirbind2_v4_model(device: torch.device, ckpt_path: Path | None = None):
    """Load official miRBind2-3UTR V4 model directly from shared/ (zero seaborn dependency)."""
    _ensure_mirbind2_paths()
    from models import PairwiseOneHotCNN  # type: ignore[import-not-found]
    from shared import GeneRepressionModelV4  # type: ignore[import-not-found]

    path = ckpt_path or MIRBIND2_V4_CKPT_PATH
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    gene_params = ckpt["gene_model_params"]
    pretrained_params = ckpt["pretrained_params"]
    state_dict = ckpt["model_state_dict"]

    num_heads = gene_params.get("num_heads") or infer_num_heads_from_state_dict(state_dict) or 4
    use_ln_param = gene_params.get("use_layer_norm")
    use_ln = bool(use_ln_param) if use_ln_param is not None else infer_layer_norm_from_state_dict(state_dict)
    dropout_rate = float(gene_params.get("dropout_rate", pretrained_params.get("dropout_rate", 0.1)))

    pretrained_cnn = PairwiseOneHotCNN(**pretrained_params)
    model = GeneRepressionModelV4(
        pretrained_cnn=pretrained_cnn,
        mirna_length=gene_params["mirna_length"],
        freeze_encoder=True,
        attention_hidden_dim=gene_params["attention_hidden_dim"],
        num_heads=num_heads,
        num_pairs=gene_params["num_pairs"],
        use_layer_norm=use_ln,
        dropout_rate=dropout_rate,
    )
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, ckpt


def load_mirbind2_site_cnn_model(device: torch.device, ckpt_path: Path | None = None):
    """Load official miRBind2 PairwiseOneHotCNN site scorer."""
    _ensure_mirbind2_paths()
    from models import PairwiseOneHotCNN  # type: ignore[import-not-found]

    path = ckpt_path or MIRBIND2_CKPT_PATH
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    params = ckpt["model_params"]
    model = PairwiseOneHotCNN(**params)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, params
