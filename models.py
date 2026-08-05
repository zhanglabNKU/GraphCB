from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_dense_adj(adj: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    b, n, _ = adj.shape
    eye = torch.eye(n, device=adj.device).unsqueeze(0).expand(b, -1, -1)
    valid = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
    a = (adj * valid) + eye * node_mask.unsqueeze(-1)
    deg = a.sum(-1, keepdim=True).clamp_min(1e-6)
    return a / deg


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, depth: int = 3, dropout: float = 0.0):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * max(0, depth - 1) + [out_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DenseGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        a = normalize_dense_adj(adj, node_mask)
        h = torch.bmm(a, x)
        h = F.relu(self.linear(h))
        h = self.dropout(h)
        return h * node_mask.unsqueeze(-1)


class EgoClassifier(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int, num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.layers = nn.ModuleList()
        in_dim = feat_dim
        for _ in range(num_layers):
            self.layers.append(DenseGCNLayer(in_dim, hidden_dim, dropout))
            in_dim = hidden_dim
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, adj, node_mask)
        return h[:, 0, :]

    def forward(self, x: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rep = self.encode(x, adj, node_mask)
        logits = self.head(rep).squeeze(-1)
        return rep, logits


class AffineCoupling(nn.Module):
    def __init__(self, dim: int, cond_dim: int, hidden_dim: int, mask: torch.Tensor):
        super().__init__()
        self.register_buffer("mask", mask)
        self.st = MLP(dim + cond_dim, hidden_dim, dim * 2, depth=3, dropout=0.0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        x_masked = x * self.mask
        st = self.st(torch.cat([x_masked, cond], dim=-1))
        log_s, t = st.chunk(2, dim=-1)
        log_s = torch.tanh(log_s) * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        y = x_masked + (1.0 - self.mask) * (x * torch.exp(log_s) + t)
        return y, log_s.sum(-1)

    def inverse(self, y: torch.Tensor, cond: torch.Tensor):
        y_masked = y * self.mask
        st = self.st(torch.cat([y_masked, cond], dim=-1))
        log_s, t = st.chunk(2, dim=-1)
        log_s = torch.tanh(log_s) * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        x = y_masked + (1.0 - self.mask) * ((y - t) * torch.exp(-log_s))
        return x, (-log_s).sum(-1)


class ConditionalRealNVP(nn.Module):
    def __init__(self, dim: int, cond_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        masks = []
        base = (torch.arange(dim).float() % 2)
        for i in range(num_layers):
            masks.append(base if i % 2 == 0 else 1.0 - base)
        self.layers = nn.ModuleList([AffineCoupling(dim, cond_dim, hidden_dim, masks[i]) for i in range(num_layers)])

    def forward(self, z: torch.Tensor, cond: torch.Tensor):
        x = z
        logdet = torch.zeros(z.shape[0], device=z.device)
        for layer in self.layers:
            x, d = layer(x, cond)
            logdet = logdet + d
        return x, logdet

    def inverse(self, u: torch.Tensor, cond: torch.Tensor):
        x = u
        logdet = torch.zeros(u.shape[0], device=u.device)
        for layer in reversed(self.layers):
            x, d = layer.inverse(x, cond)
            logdet = logdet + d
        return x, logdet

    def log_prob(self, z: torch.Tensor, cond: torch.Tensor):
        u, logdet = self.forward(z, cond)
        const = torch.log(torch.tensor(2.0 * torch.pi, device=z.device))
        log_base = -0.5 * (u ** 2 + const).sum(-1)
        return log_base + logdet
