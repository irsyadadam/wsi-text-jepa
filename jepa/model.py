"""JEPA over frozen WSI-tile and clinical-text embeddings.

Tokens (one sequence per patient, no CLS):
    WSI  : LN -> Linear(1536, d) + Fourier(x, y tile coords) + slide-index emb + modality emb
    Text : LN -> Linear(4096, d) + record-index emb + modality emb
Context encoder f_theta : Transformer over the visible (context) tokens.
Target encoder  f_xi    : EMA of f_theta over ALL tokens, outputs layer-normed, stop-grad.
Predictor       g_phi   : narrow Transformer; context outputs + [MASK] queries carrying the target tokens'
                          position + modality embeddings -> predicted target representations.
Loss: L1 at target positions, averaged within each modality, then over the modalities present (V-JEPA style).
Readout (probe): f_theta over all tokens, mean-pooled per modality -> [z_wsi, z_txt] (2d).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D_WSI, D_TXT = 1536, 4096


class Fourier2D(nn.Module):
    def __init__(self, d, n_freq=32, max_scale=256.0):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(max_scale), n_freq)) ** -1 * 2 * math.pi)
        self.proj = nn.Linear(4 * n_freq, d)

    def forward(self, xy):  # [..., 2]
        a = xy[..., None] * self.freqs  # [..., 2, F]
        return self.proj(torch.cat([a.sin(), a.cos()], -1).flatten(-2))


def encoder(d, depth, heads, mlp=4.0, drop=0.0):
    layer = nn.TransformerEncoderLayer(d, heads, int(d * mlp), drop, activation="gelu", batch_first=True, norm_first=True)
    return nn.ModuleDict({"blocks": nn.TransformerEncoder(layer, depth, enable_nested_tensor=False), "norm": nn.LayerNorm(d)})


def run(enc, x, pad):
    return enc["norm"](enc["blocks"](x, src_key_padding_mask=pad))


class Embed(nn.Module):
    def __init__(self, d, max_slides=32, max_recs=64):
        super().__init__()
        self.w_in = nn.Sequential(nn.LayerNorm(D_WSI), nn.Linear(D_WSI, d))
        self.t_in = nn.Sequential(nn.LayerNorm(D_TXT), nn.Linear(D_TXT, d))
        self.xy = Fourier2D(d)
        self.slide = nn.Embedding(max_slides, d)
        self.rec = nn.Embedding(max_recs, d)
        self.mod = nn.Embedding(2, d)
        self.max_slides, self.max_recs = max_slides, max_recs

    def pos(self, b):
        """Position + modality part only (what a [MASK] query is told about its target)."""
        pw = self.xy(b["w_xy"]) + self.slide(b["w_slide"].clamp_max(self.max_slides - 1)) + self.mod.weight[0]
        pt = self.rec(b["t_rec"].clamp_max(self.max_recs - 1)) + self.mod.weight[1]
        return torch.cat([pw, pt], 1)

    def forward(self, b):
        x = torch.cat([self.w_in(b["w_emb"].float()), self.t_in(b["t_emb"].float())], 1)  # stored fp16; LN in fp32
        return x + self.pos(b)


class JEPA(nn.Module):
    def __init__(self, d=768, depth=8, heads=12, pd=384, pdepth=4, pheads=6):
        super().__init__()
        self.embed = Embed(d)
        self.ctx = encoder(d, depth, heads)
        self.tgt = encoder(d, depth, heads)
        self.tgt_embed = Embed(d)
        for p in list(self.tgt.parameters()) + list(self.tgt_embed.parameters()):
            p.requires_grad_(False)
        self.copy_to_target(1.0)
        self.pred_in = nn.Linear(d, pd)
        self.pred_pos = nn.Linear(d, pd)
        self.mask_tok = nn.Parameter(torch.zeros(pd))
        nn.init.normal_(self.mask_tok, std=0.02)
        self.pred = encoder(pd, pdepth, pheads)
        self.pred_out = nn.Linear(pd, d)

    @torch.no_grad()
    def copy_to_target(self, m):
        for src, dst in ((self.ctx, self.tgt), (self.embed, self.tgt_embed)):
            for ps, pt in zip(src.parameters(), dst.parameters()):
                pt.mul_(m if m < 1 else 0).add_(ps.detach(), alpha=(1 - m) if m < 1 else 1)

    def forward(self, b):
        """b: padded batch with valid/ctx/tgt bool masks [B, N] (N = Nw + Nt). Returns loss, stats."""
        valid, ctx, tgt = b["valid"], b["ctx"], b["tgt"]
        x = self.embed(b)
        h = run(self.ctx, x, ~ctx)                                      # context encoder: context tokens only
        with torch.no_grad():
            y = run(self.tgt, self.tgt_embed(b), ~valid)                # target encoder: everything
            y = F.layer_norm(y, y.shape[-1:])
        q = torch.where(ctx[..., None], self.pred_in(h), self.mask_tok + self.pred_pos(self.embed.pos(b)))
        p = self.pred_out(run(self.pred, q, ~(ctx | tgt)))
        err = (p.float() - y.float()).abs().mean(-1)                    # [B, N]
        nw = b["w_emb"].shape[1]
        losses, stats = [], {}
        for name, sl in (("wsi", slice(0, nw)), ("txt", slice(nw, None))):
            m = tgt[:, sl]
            if m.any():
                l = (err[:, sl] * m).sum() / m.sum()
                losses.append(l)
                stats[f"loss_{name}"] = l.detach()
        loss = torch.stack(losses).mean()
        stats["tgt_std"] = y[valid].float().std(0).mean().detach()      # collapse monitor
        stats["ctx_std"] = F.layer_norm(h, h.shape[-1:])[ctx].float().std(0).mean().detach()
        return loss, stats

    @torch.no_grad()
    def readout(self, b):
        """Per-patient [z_wsi, z_txt] from the context encoder over all valid tokens (zeros for a missing modality)."""
        valid = b["valid"]
        pad = ~valid
        pad[~valid.any(1), 0] = False  # no tokens at all: attend to one dummy slot instead of NaN (pooled weight is 0)
        h = run(self.ctx, self.embed(b), pad).float()
        nw = b["w_emb"].shape[1]
        zs = []
        for sl in (slice(0, nw), slice(nw, None)):
            m = valid[:, sl, None].float()
            zs.append((h[:, sl] * m).sum(1) / m.sum(1).clamp_min(1))
        return torch.cat(zs, -1)
