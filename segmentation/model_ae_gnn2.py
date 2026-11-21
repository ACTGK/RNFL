import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_ae import (
    Encoder,
    MaskDecoder,
    ReconDecoder,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs" / "ae_gnn_skip"
CHECKPOINT_FULL_NAME = "best_model_gnn2_full.pth"
CHECKPOINT_MASK_ONLY_NAME = "best_model_gnn2_mask_only.pth"
CHECKPOINT_LAST_NAME = "last_model_gnn2_full.pth"

def get_output_dir(output_dir=None, create=True):

    root = Path(output_dir or os.getenv("RNFL_AE_GNN2_OUTPUT_DIR") or DEFAULT_OUTPUT_DIR)
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root

def get_checkpoint_paths(output_dir=None, create=True):

    root = get_output_dir(output_dir=output_dir, create=create)
    return {
        "dir": root,
        "full": root / CHECKPOINT_FULL_NAME,
        "mask_only": root / CHECKPOINT_MASK_ONLY_NAME,
        "last": root / CHECKPOINT_LAST_NAME,
    }

def _build_lattice_neighbours(h, w):

    rows = torch.arange(h).view(h, 1).expand(h, w)
    cols = torch.arange(w).view(1, w).expand(h, w)
    idx_list, valid_list = [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr = rows + dr
            cc = cols + dc
            ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            rr = rr.clamp(0, h - 1)
            cc = cc.clamp(0, w - 1)
            idx_list.append((rr * w + cc).reshape(-1))
            valid_list.append(ok.reshape(-1))
    idx = torch.stack(idx_list, dim=1)
    valid = torch.stack(valid_list, dim=1)
    return idx, valid

class SparseNeighbourAttention(nn.Module):

    def __init__(self, dim, heads=4, dropout=0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes, nbr_idx, nbr_valid):

        b, n, c = nodes.shape
        k = nbr_idx.size(-1)
        h, d = self.heads, self.head_dim

        q = self.q_proj(nodes).view(b, n, h, d)
        kv = self.kv_proj(nodes).view(b, n, 2, c)
        key, val = kv[:, :, 0], kv[:, :, 1]

        batch_ix = torch.arange(b, device=nodes.device).view(b, 1, 1)
        key_n = key[batch_ix, nbr_idx].view(b, n, k, h, d)
        val_n = val[batch_ix, nbr_idx].view(b, n, k, h, d)

        logits = (q.unsqueeze(2) * key_n).sum(-1) / math.sqrt(d)
        logits = logits.masked_fill(~nbr_valid.unsqueeze(-1), float("-inf"))
        attn = torch.softmax(logits, dim=2)
        attn = self.dropout(attn)

        out = (attn.unsqueeze(-1) * val_n).sum(2)
        return self.out_proj(out.reshape(b, n, c))

class SkipGraphRefiner(nn.Module):

    def __init__(self, channels=256, grid_size=32, num_layers=1, heads=4,
                 knn=8, knn_proj_dim=32, dropout=0.0):
        super().__init__()
        self.channels = channels
        self.grid_size = grid_size
        self.knn = knn

        self.attn_layers = nn.ModuleList([
            SparseNeighbourAttention(channels, heads=heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.attn_norms = nn.ModuleList([nn.LayerNorm(channels) for _ in range(num_layers)])
        self.update_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(channels, channels * 2),
                nn.GELU(),
                nn.Linear(channels * 2, channels),
            )
            for _ in range(num_layers)
        ])
        self.update_norms = nn.ModuleList([nn.LayerNorm(channels) for _ in range(num_layers)])

        self.knn_proj = nn.Linear(channels, knn_proj_dim, bias=False) if knn > 0 else None

        self.row_embed = nn.Parameter(torch.zeros(grid_size, channels))
        self.col_embed = nn.Parameter(torch.zeros(grid_size, channels))
        nn.init.trunc_normal_(self.row_embed, std=0.02)
        nn.init.trunc_normal_(self.col_embed, std=0.02)

        self.gate = nn.Parameter(torch.zeros(1))

        lat_idx, lat_valid = _build_lattice_neighbours(grid_size, grid_size)
        self.register_buffer("lattice_idx", lat_idx, persistent=False)
        self.register_buffer("lattice_valid", lat_valid, persistent=False)

    def _lattice(self, h, w, device):

        if h == self.grid_size and w == self.grid_size:
            return self.lattice_idx, self.lattice_valid
        idx, valid = _build_lattice_neighbours(h, w)
        return idx.to(device), valid.to(device)

    def _positional(self, h, w):

        if h > self.row_embed.size(0) or w > self.col_embed.size(0):
            return None
        pos = self.row_embed[:h].unsqueeze(1) + self.col_embed[:w].unsqueeze(0)
        return pos.reshape(1, h * w, -1)

    def _neighbours(self, nodes, h, w):

        b, n, _ = nodes.shape
        lat_idx, lat_valid = self._lattice(h, w, nodes.device)
        idx = lat_idx.unsqueeze(0).expand(b, -1, -1)
        valid = lat_valid.unsqueeze(0).expand(b, -1, -1)

        k = min(self.knn, n)
        if k > 0 and self.knn_proj is not None:
            with torch.no_grad():
                proj = self.knn_proj(nodes.detach())
                dist = torch.cdist(proj, proj)
                knn_idx = dist.topk(k, dim=-1, largest=False).indices
            idx = torch.cat([idx, knn_idx], dim=-1)
            valid = torch.cat([valid, torch.ones_like(knn_idx, dtype=torch.bool)], dim=-1)
        return idx, valid

    def forward(self, skip):

        b, c, h, w = skip.shape
        nodes = skip.flatten(2).transpose(1, 2)

        pos = self._positional(h, w)
        if pos is not None:
            nodes = nodes + pos

        nbr_idx, nbr_valid = self._neighbours(nodes, h, w)

        for attn, a_norm, mlp, u_norm in zip(
            self.attn_layers, self.attn_norms, self.update_mlps, self.update_norms
        ):
            msg = attn(nodes, nbr_idx, nbr_valid)
            nodes = a_norm(nodes + msg)
            nodes = u_norm(nodes + mlp(nodes))

        refined = nodes.transpose(1, 2).reshape(b, c, h, w)

        return skip + torch.tanh(self.gate) * refined

class SkipRefinedMaskDecoder(MaskDecoder):

    def __init__(self, latent_ch=256, base_ch=32, out_ch=1, refine_s5=True,
                 refine_s4=True, gnn_layers=1, gnn_heads=4, gnn_knn=8,
                 input_size=512):
        super().__init__(latent_ch=latent_ch, base_ch=base_ch, out_ch=out_ch)
        s5_ch = base_ch * 8
        s4_ch = base_ch * 8
        self.skip_gnn_s5 = (
            SkipGraphRefiner(s5_ch, grid_size=input_size // 16, num_layers=gnn_layers,
                             heads=gnn_heads, knn=gnn_knn)
            if refine_s5 else None
        )
        self.skip_gnn_s4 = (
            SkipGraphRefiner(s4_ch, grid_size=input_size // 8, num_layers=gnn_layers,
                             heads=gnn_heads, knn=gnn_knn)
            if refine_s4 else None
        )

    def refine_skips(self, skips):

        s1, s2, s3, s4, s5 = skips
        if s5 is not None and self.skip_gnn_s5 is not None:
            s5 = self.skip_gnn_s5(s5)
        if s4 is not None and self.skip_gnn_s4 is not None:
            s4 = self.skip_gnn_s4(s4)
        return [s1, s2, s3, s4, s5]

    def forward(self, latent, skips):

        return super().forward(latent, self.refine_skips(skips))

    def gnn_parameters(self):

        for module in (self.skip_gnn_s5, self.skip_gnn_s4):
            if module is not None:
                for p in module.parameters():
                    yield p

class SkipGNNDualDecoderAutoencoder(nn.Module):

    def __init__(self, in_ch=1, base_ch=32, latent_ch=256, mask_use_skips=True,
                 use_skip_gnn=True, refine_s5=True, refine_s4=True,
                 gnn_layers=1, gnn_heads=4, gnn_knn=8, input_size=512):
        super().__init__()
        self.encoder = Encoder(in_ch=in_ch, base_ch=base_ch, latent_ch=latent_ch)
        self.recon_decoder = ReconDecoder(latent_ch=latent_ch, base_ch=base_ch, out_ch=in_ch)
        self.mask_use_skips = mask_use_skips
        self.mask_decoder = SkipRefinedMaskDecoder(
            latent_ch=latent_ch,
            base_ch=base_ch,
            out_ch=1,
            refine_s5=use_skip_gnn and refine_s5,
            refine_s4=use_skip_gnn and refine_s4,
            gnn_layers=gnn_layers,
            gnn_heads=gnn_heads,
            gnn_knn=gnn_knn,
            input_size=input_size,
        )

    def _skips_or_none(self, skips):
        return skips if self.mask_use_skips else [None] * 5

    def forward(self, x):

        latent, skips = self.encoder(x)
        recon = self.recon_decoder(latent)
        mask = self.mask_decoder(latent, self._skips_or_none(skips))
        return recon, mask, latent

    @torch.no_grad()
    def predict_mask(self, x):

        self.eval()
        latent, skips = self.encoder(x)
        return self.mask_decoder(latent, self._skips_or_none(skips))

    @torch.no_grad()
    def predict_recon(self, x):

        self.eval()
        latent, _ = self.encoder(x)
        return self.recon_decoder(latent)

    @torch.no_grad()
    def predict_all(self, x):

        self.eval()
        latent, skips = self.encoder(x)
        recon = self.recon_decoder(latent)
        mask = self.mask_decoder(latent, self._skips_or_none(skips))
        return recon, mask

    def freeze_recon_branch(self):

        for p in self.recon_decoder.parameters():
            p.requires_grad_(False)
        self.recon_decoder.eval()

    def gnn_parameters(self):

        return self.mask_decoder.gnn_parameters()

    def backbone_parameters(self):

        gnn_ids = {id(p) for p in self.gnn_parameters()}
        for p in self.parameters():
            if id(p) not in gnn_ids:
                yield p

    def export_mask_only(self):

        return SkipGNNMaskOnlyModel(self.encoder, self.mask_decoder, self.mask_use_skips)

    def load_baseline_state_dict(self, state_dict, strict=False):

        return self.load_state_dict(state_dict, strict=strict)

class SkipGNNMaskOnlyModel(nn.Module):

    def __init__(self, encoder, mask_decoder, use_skips=True):
        super().__init__()
        self.encoder = encoder
        self.mask_decoder = mask_decoder
        self.use_skips = use_skips

    def forward(self, x):

        latent, skips = self.encoder(x)
        return self.mask_decoder(latent, skips if self.use_skips else [None] * 5)

if __name__ == "__main__":
    model = SkipGNNDualDecoderAutoencoder(
        in_ch=1, base_ch=32, latent_ch=256, mask_use_skips=True, use_skip_gnn=True
    )
    x = torch.randn(2, 1, 512, 512)
    recon, mask, latent = model(x)
    print("recon :", recon.shape)
    print("mask  :", mask.shape)
    print("latent:", latent.shape)

    n_params = sum(p.numel() for p in model.parameters())
    n_gnn = sum(p.numel() for p in model.gnn_parameters())
    print(f"Total params: {n_params/1e6:.2f}M (skip GNN: {n_gnn/1e6:.2f}M)")

    m1 = model.predict_mask(x)
    m2 = model.export_mask_only()(x)
    print("export max abs diff:", (m1 - m2).abs().max().item())

    plain = SkipGNNDualDecoderAutoencoder(use_skip_gnn=False)
    plain.load_state_dict(model.state_dict(), strict=False)
    m3 = plain.predict_mask(x)
    print("identity-at-init max abs diff:", (m1 - m3).abs().max().item())

    print("output dir:", get_output_dir(create=False))
