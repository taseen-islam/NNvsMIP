"""The two network families of Section 3.2.

    MLPBaseline   a feed-forward network on the flattened instance. Assets are
                  put in a canonical order (benchmark weight, largest first) so
                  that input positions mean something. It needs a fixed number
                  of assets.

    BipartiteGNN  message passing between asset nodes and row nodes (see
                  `features.py`). Following Nair et al. [1] it weights messages
                  by the constraint coefficients, uses layer normalisation and
                  feeds every layer's embeddings to the output heads; following
                  Gasse et al. and Han et al. [2] each round is two half
                  convolutions (assets -> rows, rows -> assets). It works for
                  any number of assets.

Both return, for every asset,
    logit  inclusion logit; sigmoid(logit) estimates P(z_i = 1)
    w      predicted weight (a plain regression output, no constraint built in)
"""

from __future__ import annotations

import torch
from torch import nn

from .features import N_ASSET, N_ROW, N_ROWS


def _mlp(d_in: int, d_hidden: int, d_out: int, layers: int = 2) -> nn.Sequential:
    mods, d = [], d_in
    for _ in range(layers - 1):
        mods += [nn.Linear(d, d_hidden), nn.ReLU()]
        d = d_hidden
    return nn.Sequential(*mods, nn.Linear(d, d_out))


class _HalfConv(nn.Module):
    """One direction of a bipartite convolution.

    For target node t and source nodes s with edge coefficient e_ts:
        m_t  = mean_s  relu(W_s h_s + W_t h_t + W_e e_ts)     (learned messages)
        l_t  = mean_s  e_ts * (W_l h_s)                        (coefficient-weighted sum)
        h_t <- LayerNorm(h_t + MLP([h_t, m_t, l_t]))
    """

    def __init__(self, h: int):
        super().__init__()
        self.src, self.tgt, self.edge = nn.Linear(h, h), nn.Linear(h, h, bias=False), nn.Linear(1, h, bias=False)
        self.lin = nn.Linear(h, h, bias=False)
        self.update = _mlp(3 * h, h, h)
        self.norm = nn.LayerNorm(h)

    def forward(self, h_src, h_tgt, edge, mask):
        # h_src (B, S, H), h_tgt (B, T, H), edge / mask (B, T, S)
        msg = torch.relu(self.src(h_src)[:, None] + self.tgt(h_tgt)[:, :, None] + self.edge(edge[..., None]))
        count = mask.sum(-1, keepdim=True).clamp(min=1.0)
        m = (msg * mask[..., None]).sum(2) / count
        lin = torch.einsum("bts,bsh->bth", edge * mask, self.lin(h_src)) / count
        return self.norm(h_tgt + self.update(torch.cat([h_tgt, m, lin], -1)))


class BipartiteGNN(nn.Module):
    def __init__(self, hidden: int = 64, rounds: int = 3):
        super().__init__()
        self.embed_asset = nn.Sequential(_mlp(N_ASSET, hidden, hidden), nn.LayerNorm(hidden))
        self.embed_row = nn.Sequential(_mlp(N_ROW, hidden, hidden), nn.LayerNorm(hidden))
        self.to_rows = nn.ModuleList(_HalfConv(hidden) for _ in range(rounds))
        self.to_assets = nn.ModuleList(_HalfConv(hidden) for _ in range(rounds))
        self.head_z = _mlp(hidden * (rounds + 1), hidden, 1)
        self.head_w = _mlp(hidden * (rounds + 1), hidden, 1)

    def forward(self, batch: dict) -> dict:
        edge, mask = batch["edge"], batch["mask"]
        ha, hr = self.embed_asset(batch["asset"]), self.embed_row(batch["row"])
        skips = [ha]
        for to_rows, to_assets in zip(self.to_rows, self.to_assets):
            hr = to_rows(ha, hr, edge, mask)
            ha = to_assets(hr, ha, edge.transpose(1, 2), mask.transpose(1, 2))
            skips.append(ha)
        h = torch.cat(skips, -1)
        return {"logit": self.head_z(h).squeeze(-1), "w": self.head_w(h).squeeze(-1) / batch["K"][:, None]}


class MLPBaseline(nn.Module):
    def __init__(self, n_assets: int, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.n_assets = n_assets
        d_in = n_assets * N_ASSET + N_ROWS * n_assets + N_ROWS * N_ROW
        self.net = _mlp(d_in, hidden, 2 * n_assets, layers=depth + 1)

    def forward(self, batch: dict) -> dict:
        asset, edge = batch["asset"], batch["edge"] * batch["mask"]
        if asset.shape[1] != self.n_assets:
            raise ValueError(f"This MLP was built for {self.n_assets} assets, got {asset.shape[1]}.")
        order = torch.argsort(batch["b"], dim=1, descending=True)  # canonical asset order
        inverse = torch.argsort(order, dim=1)
        asset = torch.gather(asset, 1, order[..., None].expand_as(asset))
        edge = torch.gather(edge, 2, order[:, None].expand_as(edge))
        out = self.net(torch.cat([asset.flatten(1), edge.flatten(1), batch["row"].flatten(1)], 1))
        logit, w = out[:, : self.n_assets], out[:, self.n_assets :]
        return {
            "logit": torch.gather(logit, 1, inverse),
            "w": torch.gather(w, 1, inverse) / batch["K"][:, None],
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
